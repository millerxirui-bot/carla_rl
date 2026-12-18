"""End-to-end driving model: front camera (+ speed) -> (steer, throttle, brake).

ONE model architecture used across all three sequential stages:

    stage 1 (CARLA):    trained with PPO (RL)            -> policy weights
    stage 2 (dashcam):  fine-tuned with imitation learning on real footage
    stage 3 (ml_sim):   evaluated closed-loop; optionally further IL on sim logs

The image encoder is a small EfficientNet-ish CNN (separable convs) feeding a
head that also ingests the 4-dim proprioceptive state (speed, heading_err,
lateral_offset, steer) — mirroring `carla_env`/`ml_sim` observation. The action
head outputs (steer, throttle, brake) in the same ranges as both envs.

Parameter scaling: `width_mult` grows channel counts roughly linearly.
At the default (1.0) this is ~3M params — trains in minutes on one GPU. Set
`width_mult=4` and `depth_mult=2` for ~50M, and swap the backbone for a
pretrained ImageNet encoder (e.g. efficientnet-b3) for the big run. The head
interface does not change, so a stage-1 checkpoint loads into a wider stage-2
model only via the head — full retraining is expected between scales.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM = 4
ACTION_DIM = 3


class SepConv(nn.Module):
    """Depthwise-separable conv (BN + Swish) — EfficientNet's building block."""

    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.bn(self.pw(self.dw(x))))


class DrivingNet(nn.Module):
    """Camera(+state) -> action. Frame-stacked input: (B, frame_stack*3, H, W)."""

    def __init__(self, frame_stack: int = 3, width_mult: float = 1.0,
                 state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM) -> None:
        super().__init__()
        c1 = int(24 * width_mult)
        c2 = int(48 * width_mult)
        c3 = int(64 * width_mult)
        c4 = int(96 * width_mult)
        # input channels = frame_stack * 3 (RGB per stacked frame)
        self.stem = SepConv(frame_stack * 3, c1, stride=2)   # /2
        self.block1 = SepConv(c1, c2, stride=1)              # /2 (pool)
        self.pool1 = nn.MaxPool2d(2)
        self.block2 = SepConv(c2, c3, stride=1)
        self.pool2 = nn.MaxPool2d(2)                          # /8
        self.block3 = SepConv(c3, c4, stride=1)
        self.pool3 = nn.AdaptiveAvgPool2d(1)                 # (B, c4, 1, 1)
        self.flat = nn.Flatten()

        self.state_mlp = nn.Sequential(nn.Linear(state_dim, 32), nn.SiLU(),
                                       nn.Linear(32, 32), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(c4 + 32, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
        )
        # steer head uses tanh ([-1,1]); throttle/brake use sigmoid ([0,1])
        self.steer_head = nn.Linear(64, 1)
        self.pedal_head = nn.Linear(64, 2)

    def forward(self, camera: torch.Tensor, state: torch.Tensor) -> dict[str, torch.Tensor]:
        """camera: (B, frame_stack*3, H, W) float in [0,1]; state: (B, 4)."""
        x = self.stem(camera)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))
        x = self.flat(x)
        s = self.state_mlp(state)
        h = self.head(torch.cat([x, s], dim=1))
        steer = torch.tanh(self.steer_head(h)).squeeze(-1)
        pedals = torch.sigmoid(self.pedal_head(h))          # (B,2) throttle,brake
        return {"steer": steer, "throttle": pedals[:, 0], "brake": pedals[:, 1]}

    @torch.no_grad()
    def predict(self, obs: dict, device: torch.device | str = "cpu",
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """SB3-style predict() so it can drop into env.rollout / logger.

        Accepts the env's single (unbatched) obs: camera (FS, H, W, 3) uint8,
        state (4,). Returns an (3,) action and None (SB3 convention).
        """
        cam = torch.as_tensor(obs["camera"], dtype=torch.float32, device=device)
        st = torch.as_tensor(obs["state"], dtype=torch.float32, device=device)
        if cam.ndim == 4:                      # (FS, H, W, 3) -> batch of 1
            cam = cam.unsqueeze(0)             # (1, FS, H, W, 3)
        # (B, FS, H, W, 3) -> (B, FS, 3, H, W) -> (B, FS*3, H, W)
        cam = cam.permute(0, 1, 4, 2, 3).reshape(cam.shape[0], -1, *cam.shape[2:4])
        cam = cam / 255.0
        if st.ndim == 1:
            st = st.unsqueeze(0)
        out = self.forward(cam, st)
        action = np.array([out["steer"][0].item(),
                           out["throttle"][0].item(),
                           out["brake"][0].item()], np.float32)
        return action, None
