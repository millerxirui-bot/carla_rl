"""Sequential sim-to-real training orchestrator.

Three stages, one shared model (model.DrivingNet):

    stage 1  CARLA    RL pretrain (PPO)            -> checkpoints/ppo_*.zip
              (use your existing train_sb3.py — this file does NOT retrain it;
               it just loads the resulting policy for transfer.)
    stage 2  dashcam  IL fine-tune on real footage -> checkpoints/stage2.pt
    stage 3  ml_sim   closed-loop eval (+optional IL on sim logs)
              -> metrics/ + ml_sim_logs/  (comma-format, feeds back to stage 2)

The point of "sequential": each stage's checkpoint seeds the next, so the model
moves CARLA-features -> real-driving-finetune -> sim-verified closed loop. The
ml_sim logs produced in stage 3 are comma-format and re-enter the stage-2
dataloader, closing the loop.

Subcommands:
    python train_sequential.py collect   --policy <ckpt>   # roll out in ml_sim
    python train_sequential.py stage2    [--init <ckpt>]    # IL on dashcam(+sim)
    python train_sequential.py stage3    --policy <ckpt>    # closed-loop eval
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.unified_dataset import CommaDataset, collate, FRAME_STACK
from ml_sim.env import MLEnv
from ml_sim.logger import collect_episode
from model import DrivingNet, ACTION_DIM

# Reuse the EXACT wrapper the SB3 policy was trained against so ml_sim obs
# matches what ppo_carla_best.zip / bc_init.zip expect to see.
from train_sb3 import _make_image_state_wrapper as _make_wrapper

CKPT_DIR = Path("checkpoints")
LOG_DIR = Path("ml_sim_logs")


def _wrapped_env(env: MLEnv):
    """Apply CameraStateToImage: {camera:(S,H,W,3), state} -> {image:(H,W,S*3), state}."""
    Wrapper = _make_wrapper()
    return Wrapper(env)


def load_sb3_policy(path: str, device=None):
    """Load an SB3 PPO checkpoint (ppo_carla_best.zip / bc_init.zip).

    This is the policy format your pipeline actually produces. Returns a model
    whose .predict() takes the wrapped obs {image, state}.
    """
    from stable_baselines3 import PPO
    device = device or _device()
    return PPO.load(path, device=device)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_policy(path: str, frame_stack: int = FRAME_STACK, device=None) -> DrivingNet:
    """Load a DrivingNet checkpoint (stage2/stage3 .pt)."""
    device = device or _device()
    net = DrivingNet(frame_stack=frame_stack).to(device)
    sd = torch.load(path, map_location=device)
    net.load_state_dict(sd.get("model", sd))
    net.eval()
    return net


def ppo_to_drivingnet(ppo_zip: str) -> DrivingNet | None:
    """Attempt to seed stage-2 from a stage-1 PPO policy.

    SB3's CnnPolicy has a different internal layout, so this is best-effort:
    we load whatever conv layers line up by shape and zero-init the rest. If it
    fails, stage-2 just trains from scratch — the image features re-learn.
    """
    try:
        from stable_baselines3 import PPO
        device = _device()
        net = DrivingNet(frame_stack=FRAME_STACK).to(device)
        ppo = PPO.load(ppo_zip, device=device)
        own = dict(net.named_parameters())
        src = dict(ppo.policy.named_parameters())
        copied = 0
        with torch.no_grad():
            for name, p in own.items():
                # very rough name match on trailing conv dims
                for sname, sp in src.items():
                    if sp.shape == p.shape:
                        p.copy_(sp)
                        copied += 1
                        break
        print(f"[stage1->stage2] copied {copied}/{len(own)} params from PPO "
              f"(best-effort; remainder trains from scratch)")
        return net
    except Exception as e:  # noqa: BLE001
        print(f"[stage1->stage2] could not seed from PPO ({e}); training from scratch")
        return None


# --------------------------------------------------------------------------- #
#  collect  — roll a policy out in ml_sim and log comma-format segments
# --------------------------------------------------------------------------- #
def cmd_collect(args: argparse.Namespace) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    # SB3 policy + the CameraStateToImage wrapper => same obs contract as carla_env
    policy = load_sb3_policy(args.policy) if args.policy else None
    env = _wrapped_env(MLEnv(eval_mode=False, seed=args.seed))
    for ep in range(args.episodes):
        out = LOG_DIR / f"seg{ep:04d}"
        collect_episode(env, str(out), policy=policy, max_steps=args.max_steps,
                        seed=args.seed + ep if args.seed else None)
        print(f"[collect] episode {ep} -> {out}")


# --------------------------------------------------------------------------- #
#  stage 2 — imitation learning on dashcam (+ optionally ml_sim logs)
# --------------------------------------------------------------------------- #
def il_train(net: DrivingNet, dataset: CommaDataset, epochs: int,
             lr: float, device: torch.device, tag: str) -> None:
    loader = DataLoader(dataset, batch_size=args_bs, shuffle=True,
                        collate_fn=collate, num_workers=2)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    steer_loss = nn.MSELoss()
    pedal_loss = nn.BCELoss()
    CKPT_DIR.mkdir(exist_ok=True)
    for ep in range(epochs):
        net.train()
        tot, n = 0.0, 0
        for batch in loader:
            # batch["camera"] is (B, FS, H, W, 3) uint8 -> merge FS*3 channels into NCHW
            B, FS, H, W, C = batch["camera"].shape
            cam = batch["camera"].to(device).float().div(255.0)
            cam = cam.reshape(B, FS * C, H, W)              # (B, FS*3, H, W)
            state = batch["state"].to(device).float()
            action = batch["action"].to(device).float()
            out = net(cam, state)
            loss = steer_loss(out["steer"], action[:, 0]) \
                 + pedal_loss(out["throttle"], action[:, 1]) \
                 + pedal_loss(out["brake"], action[:, 2])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * B
            n += B
        print(f"[{tag}] epoch {ep+1}/{epochs}  loss={tot/max(n,1):.4f}  lr={sched.get_last_lr()[0]:.2e}")
        torch.save({"model": net.state_dict()}, CKPT_DIR / f"{tag}.pt")


# module-level batch size (set in main) — kept simple for readability
args_bs = 32


def cmd_stage2(args: argparse.Namespace) -> None:
    device = _device()
    net = (ppo_to_drivingnet(args.init) if args.init
           else DrivingNet(frame_stack=FRAME_STACK).to(device))
    net = net.to(device)
    roots = [("dashcam", False)]
    if args.include_sim and LOG_DIR.exists():
        roots.append((str(LOG_DIR), True))
    dataset = CommaDataset(roots)
    print(f"[stage2] {len(dataset)} samples from {roots}")
    if len(dataset) == 0:
        print("[stage2] no data — put dashcam segments under dashcam/ and/or run "
              "`stage3 collect` first. Aborting.")
        return
    global args_bs
    args_bs = args.batch_size
    il_train(net, dataset, args.epochs, args.lr, device, tag="stage2")


# --------------------------------------------------------------------------- #
#  stage 3 — closed-loop eval of a checkpoint in ml_sim
# --------------------------------------------------------------------------- #
def cmd_stage3(args: argparse.Namespace) -> None:
    """Closed-loop eval of an SB3 PPO/BC checkpoint in ml_sim.

    Loads ppo_carla_best.zip / bc_init.zip, wraps MLEnv with the same
    CameraStateToImage the policy trained against, and rolls out. This is the
    sim→real transfer check: does a CARLA/BC-trained policy still drive in ml_sim?
    """
    device = _device()
    model = load_sb3_policy(args.policy, device=device)
    env = _wrapped_env(MLEnv(eval_mode=True, seed=args.seed))
    bridge = None
    if getattr(args, "bridge", None):
        from ml_sim.bridge import load_sim2real, apply_bridge_to_image_obs
        bridge = load_sim2real(args.bridge, device=device)
        print(f"[stage3] bridge ON (sim->real): {args.bridge}")
    rewards, lanes, off = [], 0, 0
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        if bridge is not None:
            obs["image"] = apply_bridge_to_image_obs(obs["image"], bridge, device)
        ep_r, steps = 0.0, 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            # BC throttle heads output ~0 (dead head) -> the car coasts to a
            # stop, which makes a lane-keep eval meaningless. Hold a constant
            # cruise speed and let the policy's STEER be the thing we measure.
            if args.cruise:
                v = env.env._ego.v
                v_err = args.cruise_speed - v
                if v_err > 0:
                    action[1] = float(np.clip(0.45 + 0.20 * v_err, 0.0, 1.0))
                    action[2] = 0.0
                else:
                    action[1] = 0.0
                    action[2] = float(np.clip(-0.35 * v_err, 0.0, 1.0))
            obs, r, term, trunc, _ = env.step(action)
            if bridge is not None:
                obs["image"] = apply_bridge_to_image_obs(obs["image"], bridge, device)
            ep_r += r
            steps += 1
            done = term or trunc
        rewards.append(ep_r)
        if term and abs(env.env._ego.y) > 1.5:   # offroad
            off += 1
        else:
            lanes += 1
    r = np.array(rewards)
    print(f"[stage3] episodes={args.episodes}  mean_reward={r.mean():.2f}  "
          f"lane_keep={lanes}/{args.episodes}  offroad={off}/{args.episodes}")
    try:
        from ml_sim.state import update_state
        update_state(last_eval={
            "policy": os.path.basename(args.policy),
            "episodes": args.episodes, "lane_keep": lanes,
            "offroad": off, "mean_reward": round(float(r.mean()), 2),
        })
    except Exception:
        pass


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Sequential sim-to-real orchestrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect", help="roll a policy in ml_sim, log comma segments")
    pc.add_argument("--policy", default=None)
    pc.add_argument("--episodes", type=int, default=10)
    pc.add_argument("--max-steps", type=int, default=2000)
    pc.add_argument("--seed", type=int, default=0)

    ps = sub.add_parser("stage2", help="IL fine-tune on dashcam (+sim logs)")
    ps.add_argument("--init", default=None, help="PPO .zip or stage1 ckpt to seed from")
    ps.add_argument("--epochs", type=int, default=20)
    ps.add_argument("--lr", type=float, default=1e-3)
    ps.add_argument("--batch-size", type=int, default=32)
    ps.add_argument("--include-sim", action="store_true",
                    help="also train on ml_sim_logs/ (closed loop back into stage 2)")

    pe = sub.add_parser("stage3", help="closed-loop eval of a checkpoint in ml_sim")
    pe.add_argument("--policy", required=True)
    pe.add_argument("--episodes", type=int, default=20)
    pe.add_argument("--seed", type=int, default=0)
    pe.add_argument("--bridge", default=None,
                    help="CycleGAN sim->real .pt checkpoint to translate ml_sim "
                         "frames through before the policy sees them")
    pe.add_argument("--cruise", action="store_true", default=True,
                    help="hold a constant cruise speed (policy supplies steer "
                         "only) — default ON so a dead throttle head doesn't "
                         "make the eval meaningless. Use --no-cruise to disable.")
    pe.add_argument("--no-cruise", dest="cruise", action="store_false",
                    help="use the policy's own throttle/brake instead of cruise")
    pe.add_argument("--cruise-speed", type=float, default=8.0,
                    help="cruise target speed (m/s, default 8 = 29 kmh — the PD "
                         "expert holds the lane at 8 m/s (20/20); at 12 m/s even "
                         "the expert goes 0/20, so 8 is the fair gate speed)")

    args = p.parse_args()
    if args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)
    elif args.cmd == "stage3":
        cmd_stage3(args)


if __name__ == "__main__":
    main()
