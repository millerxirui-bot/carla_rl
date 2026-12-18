"""Behavior-clone a VISION-ONLY driving student from PPO-expert shards.

Distillation target: the student takes ONLY camera (80x160x9 frame-stacked
RGB) + the 12-d state, and learns to reproduce the expert's (steer, throttle,
brake). The expert (collect_ppo_expert.py) computed those actions using the
lidar BEV as its main backbone -- a 3D advantage the student never sees. So
61M steps of lidar-guided driving transfer into a free camera-driving policy,
skipping slow/crash-prone vision RL.

This is a near-clone of dashcam/train_bc.py's machinery (build an SB3 PPO
policy from a DUMMY env so the net is byte-identical to the RL policy, train
policy.parameters() directly via MSE on the action mean, save -> PPO.load for
RL fine-tuning). Differences:
  * state dim 12 (not 4) -- matches the real LidarDominantExtractor's state.
  * NO lidar key in the student's obs -> the policy is genuinely vision-only.
  * loss over ALL 3 action dims (steer weighted higher; throttle/brake are
    noisier from the PPO but still carry real signal).
  * mirror-aug corrected for the 12-state layout: flip image L-R, negate
    action[0] (steer) + state[1] heading_err + state[2] lateral + state[3]
    last_steer; the traffic-light/sign one-hots state[4..11] are L-R-
    invariant (a red light is red either way) so they stay.

Shard schema (produced by collect_ppo_expert.py):
    image  (N,80,160,9) uint8, state (N,12) float32, action (N,3) float32.

CLI:
    .venv/bin/python train_ppo_distill.py --shards dashcam/ppo_shards --epochs 6
    # then RL fine-tune the vision-only student:
    .venv/bin/python train_sb3.py --timesteps 10000000 --resume dashcam/student_vis_best.zip
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import gymnasium as gym

import numpy as np
import torch
import torch.nn.functional as F

# Match the CARLA env exactly (after _make_image_state_wrapper).
FRAME_STACK = 3
IMG_H, IMG_W = 80, 160
STATE_DIM = 12


class _DummyStudentEnv(gym.Env):
    """Minimal env exposing ONLY the VISION-ONLY spaces (no lidar key).

    SB3 PPO needs an env at construction just to read observation_space /
    action_space and build the policy. We never step it -- the real CARLA env
    is supplied at RL-resume via PPO.load(..., env=real_env). Spaces mirror
    _make_image_state_wrapper's OUTPUT minus the "lidar" key (the student is
    vision-only). MUST stay in sync with carla_env.py's image/state shapes.
    """

    def __init__(self):
        super().__init__()
        from gymnasium import spaces
        self.observation_space = spaces.Dict({
            "image": spaces.Box(low=0, high=255,
                                shape=(IMG_H, IMG_W, FRAME_STACK * 3),
                                dtype=np.uint8),
            "state": spaces.Box(low=-np.inf, high=np.inf,
                                shape=(STATE_DIM,), dtype=np.float32),
        })
        self.action_space = spaces.Box(low=np.array([-1.0, 0.0, 0.0]),
                                       high=np.array([1.0, 1.0, 1.0]),
                                       dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return ({"image": np.zeros((IMG_H, IMG_W, FRAME_STACK * 3), np.uint8),
                 "state": np.zeros(STATE_DIM, np.float32)}, {})

    def step(self, action):
        raise RuntimeError("DummyStudentEnv.step() never called -- BC trains "
                           "policy.parameters() directly, no env rollout.")


def _build_model(env):
    """Construct an SB3 PPO MultiInputPolicy with CombinedExtractor (NatureCNN
    on the image + MLP on the 12-state), log_std_init=-1.0 -- the SAME
    policy_kwargs a fresh vision-only RL run would use, so student_vis_best.zip
    loads straight into PPO.load(..., env=real_env) for RL fine-tuning."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.torch_layers import CombinedExtractor
    policy_kwargs = dict(features_extractor_class=CombinedExtractor,
                         log_std_init=-1.0)
    model = PPO(
        "MultiInputPolicy", env, verbose=1,
        policy_kwargs=policy_kwargs,
        n_steps=2048, batch_size=64, n_epochs=10,
        learning_rate=1e-4, gamma=0.99, ent_coef=0.0, clip_range=0.2,
        seed=0,
    )
    return model


class _ShardStream:
    """Iterate ppo_shards/*.npz one at a time -> one shard in RAM at a time."""

    def __init__(self, shard_dir: str, min_steer_std: float = 0.0):
        all_paths = sorted(glob.glob(os.path.join(shard_dir, "*.npz")))
        if not all_paths:
            raise FileNotFoundError(f"no .npz shards in {shard_dir} "
                                    "(run collect_ppo_expert.py first)")
        # Optionally drop near-straight-only shards (steer-std < threshold) so
        # the curve signal isn't drowned -- mirrors train_bc.py's filter.
        if min_steer_std > 0.0:
            kept = [p for p in all_paths
                    if float(np.std(np.load(p)["action"][:, 0])) >= min_steer_std]
            if len(kept) < 8:
                kept = sorted(
                    all_paths,
                    key=lambda p: -float(np.std(np.load(p)["action"][:, 0])))[:8]
            print(f"== steer-variance filter: {len(all_paths)} -> {len(kept)} shards")
            all_paths = kept
        self.paths = all_paths

    def __iter__(self):
        for p in self.paths:
            d = np.load(p)
            yield (d["image"], d["state"], d["action"])


def _policy_mean(policy, obs_np: dict, device: str) -> torch.Tensor:
    """Run the policy's action head on a numpy obs batch -> action mean (B,3).

    Routes through policy.obs_to_tensor (the SAME path policy.predict uses):
    that does maybe_transpose (NHWC->NCHW to match the policy's channels-first
    image space, auto-applied by SB3's VecTransposeImage at PPO construction)
    AND the /255 image normalization. Feeding raw NHWC uint8 directly to
    get_distribution skips both -> conv channel-mismatch error. (Copied from
    train_bc.py so BC-trained weights transfer byte-for-byte to the RL policy.)
    """
    obs_t, _ = policy.obs_to_tensor(obs_np)
    obs_t = {k: v.to(device) for k, v in obs_t.items()}
    dist = policy.get_distribution(obs_t)
    return dist.distribution.mean            # (B, 3) Box-action Gaussian mean


def _batched(arrays, batch, turn_upweight=1.0, mirror_aug=False):
    """Yield (image_nhwc_uint8, state_f32, action_f32) numpy batches.

    turn_upweight>1: WITH-REPLACEMENT weighting by 1+(W-1)*|steer|/max|steer|
    so high-steer (curve) frames are seen ~Wx more often. Counters the straight-
    road bias of deterministic expert rollouts so the action head actually
    learns to steer.

    mirror_aug: per-sample 50% L-R image flip + negate steer + the sign-coupled
    state dims. A mirrored road is still a valid road -> doubles curve
    diversity for free. Corrected for the 12-state layout:
      negate -> action[0] (steer), state[1] heading_err, state[2] lateral,
      state[3] last_steer. state[0] speed + state[4..11] light/sign one-hots
      are L-R-invariant and stay. throttle/brake (action[1,2]) don't flip.
    """
    img, st, act = arrays
    n = len(img)
    if turn_upweight > 1.0:
        a = np.abs(act[:, 0]).astype(np.float64)
        mx = a.max()
        if mx <= 0:
            idx = np.random.permutation(n)
        else:
            w = 1.0 + (turn_upweight - 1.0) * (a / mx)
            p = w / w.sum()
            idx = np.random.choice(n, size=n, replace=True, p=p)
    else:
        idx = np.random.permutation(n)
    for s in range(0, n, batch):
        b = idx[s:s + batch]
        ib = img[b]
        sb = st[b].astype(np.float32)
        yb = act[b].astype(np.float32)
        if mirror_aug:
            flip = np.random.rand(len(b)) < 0.5
            if flip.any():
                ib = ib.copy()
                ib[flip] = np.ascontiguousarray(ib[flip][:, ::-1, :])
                sb = sb.copy(); yb = yb.copy()
                sb[flip, 1] = -sb[flip, 1]   # heading_err
                sb[flip, 2] = -sb[flip, 2]   # lateral
                sb[flip, 3] = -sb[flip, 3]   # last_steer
                yb[flip, 0] = -yb[flip, 0]   # steer (throttle/brake unchanged)
        yield (ib, sb, yb)


def _write_overlay(path, img, state, expert_act, student_act):
    """Dump one validation frame: the RGB image + a text bar comparing expert
    vs student steer. Lets the user SEE the student tracking the expert."""
    import cv2
    rgb = img[:, :, -3:].copy()  # most-recent frame, channels-last RGB
    h, w = rgb.shape[:2]
    bar = np.full((60, w, 3), 30, np.uint8)
    def bar_text(x, s, col):
        cv2.putText(bar, f"{s}: {x:+.3f}", (8, 22 + 26 * (0 if s == 'expert' else 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    bar_text(float(expert_act[0]), "expert", (0, 255, 0))
    bar_text(float(student_act[0]), "student", (0, 165, 255))
    cv2.putText(bar, f"spd {state[0]*1:.0f} red={state[4]:.0f} stop={state[8]:.0f}",
                (w - 320, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.imwrite(path, np.vstack([rgb[:, :, ::-1], bar]))  # BGR for imwrite


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="dashcam/ppo_shards")
    ap.add_argument("--out", default="dashcam/student_vis_best.zip",
                    help="output checkpoint (loads into PPO via --resume)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steer-weight", type=float, default=3.0,
                    help="weight on the steer MSE term (throttle/brake weight=1).")
    ap.add_argument("--turn-upweight", type=float, default=3.0,
                    help="oversample high-|steer| (curve) frames by this factor.")
    ap.add_argument("--min-steer-std", type=float, default=0.0)
    ap.add_argument("--mirror-aug", action="store_true", default=True)
    ap.add_argument("--no-mirror-aug", dest="mirror_aug", action="store_false")
    ap.add_argument("--validate", action="store_true",
                    help="after training, print steer corr on last shard")
    ap.add_argument("--overlay-dir", default="dashcam/student_viz",
                    help="dump validation overlay PNGs here (0 = none)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"== device: {device}")

    env = _DummyStudentEnv()
    model = _build_model(env)
    policy = model.policy
    policy.train()

    # Per-dim loss weights: steer is the hard, high-signal dim; throttle/brake
    # are noisier from the PPO but still carry real signal.
    w = torch.tensor([args.steer_weight, 1.0, 1.0], device=device)

    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    stream = _ShardStream(args.shards, args.min_steer_std)
    print(f"== {len(stream.paths)} shards in {args.shards} | "
          f"turn_upweight={args.turn_upweight} mirror_aug={args.mirror_aug}")

    step = 0
    best_corr = -1.0
    for ep in range(args.epochs):
        for shard_i, (img, st, act) in enumerate(stream):
            ep_loss = 0.0; nb = 0
            for img_b, st_b, y_b in _batched((img, st, act), args.batch,
                                             args.turn_upweight, args.mirror_aug):
                y_t = torch.from_numpy(y_b).to(device)
                mean = _policy_mean(policy,
                                    {"image": img_b, "state": st_b}, device)  # (B,3)
                loss = (w * F.mse_loss(mean, y_t, reduction="none")).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                ep_loss += float(loss.item()); nb += 1; step += 1
            print(f"  ep{ep} shard{shard_i}: {nb} batches, "
                  f"mean loss {ep_loss/max(1,nb):.5f}, step {step}", flush=True)

        # end of epoch: quick steer corr on the last shard + checkpoint.
        policy.eval()
        with torch.no_grad():
            img, st, act = next(iter(stream))
            pred = []
            for s in range(0, len(img), 256):
                b = slice(s, s + 256)
                mean = _policy_mean(policy,
                                    {"image": img[b], "state": st[b].astype(np.float32)},
                                    device)
                pred.append(mean[:, 0].cpu().numpy())
            pred = np.concatenate(pred)
            corr = float(np.corrcoef(pred, act[:, 0])[0, 1]) if pred.std() > 0 else 0.0
            print(f"  [ep{ep}] steer pred-vs-expert corr = {corr:.3f}  "
                  f"(best {max(best_corr, corr):.3f}, >0.5 = useful warmstart)", flush=True)
        if corr > best_corr:
            best_corr = corr
            model.save(args.out)
            print(f"  -> saved best -> {args.out}", flush=True)
        # also save a per-epoch checkpoint so progress is never lost
        model.save(args.out.replace(".zip", f"_ep{ep}.zip"))
        policy.train()

    if args.overlay_dir:
        os.makedirs(args.overlay_dir, exist_ok=True)
        policy.eval()
        with torch.no_grad():
            img, st, act = next(iter(stream))
            for i in range(min(8, len(img))):
                mean = _policy_mean(policy,
                                    {"image": img[i:i+1],
                                     "state": st[i:i+1].astype(np.float32)},
                                    device)
                _write_overlay(os.path.join(args.overlay_dir, f"ov_{i:02d}.png"),
                               img[i], st[i], act[i], mean[0].cpu().numpy())
        print(f"== wrote overlays -> {args.overlay_dir}")

    if args.validate:
        policy.eval()
        with torch.no_grad():
            img, st, act = next(iter(stream))
            pred = []
            for s in range(0, len(img), 256):
                b = slice(s, s + 256)
                mean = _policy_mean(policy,
                                    {"image": img[b],
                                     "state": st[b].astype(np.float32)}, device)
                pred.append(mean[:, 0].cpu().numpy())
            pred = np.concatenate(pred)
            corr = float(np.corrcoef(pred, act[:, 0])[0, 1])
            print(f"== validate: steer pred-vs-expert corr = {corr:.3f} "
                  f"(>0.5 = useful warm start, >0.3 = okay)")

    print(f"== best student -> {args.out}  (best corr {best_corr:.3f})")
    print(f"   resume RL (vision-only PPO fine-tune): "
          f"train_sb3.py --timesteps 10000000 --resume {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
