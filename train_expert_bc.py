"""Behavior-clone the 61M lidar-dominant PPO on IN-DOMAIN CARLA demos from
the rule-based ExpertDriver (see record_expert_demos.py + expert_driver.py).

This is the IMITATION path the user asked for ("MAKE IT LEARN HOW A ACTUAL
HUMAN DRIVES -- STOP AT RED LIGHT, DON'T DRIVE TOO FAST"). The expert is a
correct rule-based driver IN CARLA; the demos are (CARLA obs -> expert
action) pairs, so the obs distribution matches the 61M perception branch ->
FULL-BACKBONE BC is SAFE (no prior destruction, unlike the comma2k19 path
which has real-RGB domain shift + no lidar).

WHY FULL-BACKBONE + MSE HERE (vs cosine+freeze for comma):
  - The expert labels are DIVERSE (red-stops, junction creeps, lane-follow
    with real throttle/brake variation) -- NOT the low-variance highway-steer
    distribution that made MSE collapse the comma prior (MSE rewards the
    constant-mean predictor there). Here MSE is correct: we want to match the
    expert's exact (steer, throttle, brake), magnitude included.
  - In-domain (CARLA RGB + real CARLA lidar) -> the perception branches are
    already trained on this distribution; fine-tuning them toward the expert's
    correct behavior cannot flip their polarity (no domain shift). So we do
    NOT freeze anything -- the whole net (lidar cnn + rgb cnn + heads) learns
    to drive like the expert.
  - BC has NO reward -> nothing to game (kills the sit-to-survive /
    coast-to-survive exploit class the PPO kept finding).

Shard schema (from record_expert_demos.py):
    image  (N,80,160,9) uint8, lidar (N,96,96,3) uint8,
    state  (N,12) f32,   action (N,3) f32  # post-shield (steer,throttle,brake)

CLI (CPU so the GPU stays free for the PPO; BC is small):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python train_expert_bc.py \\
        --shards expert_shards --epochs 6 \\
        --out checkpoints_lidar_dominant/ppo_lidar_expertbc.zip
    # then RL fine-tune the BC-warmed agent in CARLA (repoint PIN_RESUME):
    #   echo ".../ppo_lidar_expertbc.zip" > checkpoints_lidar_dominant/PIN_RESUME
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

# Make train_sb3 (parent dir) importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IMG_H, IMG_W = 80, 160
IMG_C = 9
LIDAR_G = 96
LIDAR_S = 3
STATE_DIM = 12
ACTION_DIM = 3


class _DummyLidarEnv(gym.Env):
    """Obs spaces EXACTLY matching the 61M lidar-dominant agent (after
    _make_image_state_wrapper). SB3 PPO only needs this at load time to
    rebuild the policy; we never step it."""

    def __init__(self):
        super().__init__()
        from gymnasium import spaces
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, (IMG_H, IMG_W, IMG_C), np.uint8),
            "lidar": spaces.Box(0, 255, (LIDAR_G, LIDAR_G, LIDAR_S), np.uint8),
            "state": spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32),
        })
        self.action_space = spaces.Box(np.array([-1.0, 0.0, 0.0]),
                                       np.array([1.0, 1.0, 1.0]),
                                       dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return ({"image": np.zeros((IMG_H, IMG_W, IMG_C), np.uint8),
                 "lidar": np.zeros((LIDAR_G, LIDAR_G, LIDAR_S), np.uint8),
                 "state": np.zeros(STATE_DIM, np.float32)}, {})

    def step(self, action):
        raise RuntimeError("DummyLidarEnv.step never called -- BC trains "
                           "policy.parameters() directly.")


def _load_agent(ckpt: str, device: str):
    """Load the 61M lidar-dominant PPO into a dummy env -> model.policy IS the
    61M agent (LidarDominantExtractor, 12-state)."""
    from stable_baselines3 import PPO
    from train_sb3 import LidarDominantExtractor
    env = _DummyLidarEnv()
    model = PPO.load(
        ckpt, env=env, device=device,
        custom_objects=dict(
            policy_kwargs=dict(
                features_extractor_class=LidarDominantExtractor,
                log_std_init=-1.0,
            )
        ),
    )
    return model


def _policy_mean(policy, obs_np: dict, device: str) -> torch.Tensor:
    """Run the agent's action head on a numpy obs batch -> action mean (B,3).
    Routes through policy.obs_to_tensor (the SAME path predict uses) so
    NHWC->NCHW transpose + uint8 /255 normalization both match."""
    obs_t, _ = policy.obs_to_tensor(obs_np)
    obs_t = {k: v.to(device) for k, v in obs_t.items()}
    dist = policy.get_distribution(obs_t)
    return dist.distribution.mean  # (B, 3)


class _ExpertShardStream:
    """Stream expert_shards/*.npz (image/lidar/state/action) one at a time."""

    def __init__(self, shard_dir: str):
        self.paths = sorted(glob.glob(os.path.join(shard_dir, "*.npz")))
        if not self.paths:
            raise FileNotFoundError(
                f"no .npz shards in {shard_dir} "
                "(run record_expert_demos.py first)")

    def __iter__(self):
        for p in self.paths:
            d = np.load(p)
            yield d["image"], d["lidar"], d["state"], d["action"]


def _batched(img, lid, state, action, batch, mirror_aug=False, turn_upweight=1.0):
    """Yield (image, lidar, state, action_label) numpy batches. mirror_aug:
    50% L-R image flip + negate steer (action[0]) + steer_prev (state[3]) +
    the signed state dims (1=heading_err, 2=lateral). Doubles effective data
    and balances L/R turns.

    turn_upweight>1: sample WITH REPLACEMENT weighted by 1+(W-1)*|steer|/max|steer|
    so high-steer (curve/correction) frames are seen ~Wx more often. CRITICAL:
    the expert steer is ~90% near-zero (good lane-follow = tiny corrections), so a
    uniform draw shows the policy almost no real steering -> cosine gets no
    directional gradient and corr collapses (observed +0.478 -> ~0). Oversampling
    the rare steer frames is what lets the head actually learn to steer (mirrors
    dashcam/train_bc.py's proven turn_upweight=3)."""
    n = len(img)
    if turn_upweight > 1.0:
        a = np.abs(action[:, 0]).astype(np.float64)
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
        lb = lid[b]
        sb = state[b].copy()
        yb = action[b].astype(np.float32).copy()
        if mirror_aug:
            flip = np.random.rand(len(b)) < 0.5
            if flip.any():
                ib = ib.copy(); lb = lb.copy(); sb = sb.copy(); yb = yb.copy()
                ib[flip] = np.ascontiguousarray(ib[flip][:, ::-1, :])
                lb[flip] = np.ascontiguousarray(lb[flip][:, ::-1, :])
                sb[flip, 1] = -sb[flip, 1]   # heading_err
                sb[flip, 2] = -sb[flip, 2]   # lateral
                sb[flip, 3] = -sb[flip, 3]   # steer_prev
                yb[flip, 0] = -yb[flip, 0]    # steer label (mirror)
        yield ib, lb, sb, yb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="expert_shards")
    ap.add_argument("--out", default="checkpoints_lidar_dominant/ppo_lidar_expertbc.zip")
    ap.add_argument("--ckpt", default="checkpoints_lidar_dominant/ppo_lidar_61000000_steps.zip",
                    help="61M lidar PPO to warmstart from (the clean +0.5-prior "
                         "source). DO NOT point this at the flipped 62.87M / "
                         "68.675M lineage.")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--turn-upweight", type=float, default=3.0,
                    help="oversample high-|steer| (curve) frames by this factor. "
                         "CRITICAL: expert steer is ~90% near-zero, so uniform "
                         "sampling starves cosine of directional gradient (observed "
                         "collapse +0.478 -> ~0). 3x is the comma-BC-proven value.")
    ap.add_argument("--head-only", action="store_true", default=True,
                    help="FREEZE the perception extractor (lidar_cnn+rgb_cnn+"
                         "heads) and train ONLY mlp_extractor+action_net+"
                         "value_net+log_std. DEFAULT ON: full-backbone let the "
                         "throttle/brake MSE (huge, unbounded-Gaussian-mean) "
                         "distort the SHARED conv features the steer head rides "
                         "on -> steer corr collapsed. Freezing perception (already "
                         "good on CARLA at 61M) keeps the head learning the "
                         "expert behaviour WITHOUT feature distortion. Mirrors "
                         "dashcam/train_bc_lidar.py's proven head-only approach.")
    ap.add_argument("--full-backbone", dest="head_only", action="store_false",
                    help="opt BACK INTO full-backbone training (the prior-"
                         "distorting path; not recommended for low-variance "
                         "expert steer).")
    ap.add_argument("--tb-only", action="store_true", default=False,
                    help="THROTTLE/BRAKE-ONLY BC: freeze perception AND "
                         "mlp_extractor, train ONLY action_net (rows 1,2) via "
                         "MSE -- STEER IS NEVER TOUCHED. Use this when the 61M "
                         "already steers acceptably (+0.478) and the goal is just "
                         "to teach red-stop / speed-control. Fixes the "
                         "turn_upweight side-effect: upweighting high-|steer| "
                         "(junction/curve) frames biased the SHARED action_net "
                         "toward zero throttle (car wouldn't move), and the steer "
                         "cosine gradient dominated the shared head. tb-only fully "
                         "isolates steer (frozen) so it stays at the 61M's working "
                         "level while throttle/brake learn a clean linear readout "
                         "of the frozen 61M latent. Steer loss + turn_upweight are "
                         "skipped in this mode.")
    ap.add_argument("--no-mirror-aug", dest="mirror_aug", action="store_false")
    ap.add_argument("--device", default=None,
                    help="auto/cpu/cuda; default auto (CPU-safe if "
                         "CUDA_VISIBLE_DEVICES is unset/empty)")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"== device: {device}  (CUDA_VISIBLE_DEVICES="
          f"'{os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')}')")

    print(f"== warmstarting lidar agent from ckpt: {args.ckpt}")
    model = _load_agent(args.ckpt, device)
    policy = model.policy
    if args.head_only:
        # Freeze the perception extractor (lidar_cnn+rgb_cnn+lidar_head+rgb_head):
        # it's already trained on CARLA at 61M; full-backbone training let the
        # huge throttle/brake MSE distort these SHARED features and collapse the
        # steer head (corr +0.478 -> ~0 across both MSE and cosine runs). Frozen
        # perception -> the head learns the expert mapping on STABLE features.
        for n, p in policy.named_parameters():
            if n.startswith("features_extractor."):
                p.requires_grad = False
    if args.tb_only:
        # Go further: freeze mlp_extractor too, so ONLY action_net (+log_std,
        # +value_net which gets no grad) is trainable. The throttle/brake MSE
        # then cannot shift the latent the steer head reads -> STEER IS FULLY
        # ISOLATED and stays at the 61M's working +0.478. (head_only alone left
        # mlp_extractor shared, so the upweighted steer cosine still zeroed
        # throttle through the shared latent.) action_net is a Linear(latent,3);
        # MSE on dims 1,2 only backprops to its throttle/brake rows, so steer
        # row 0 is untouched too.
        for n, p in policy.named_parameters():
            if n.startswith("features_extractor.") or n.startswith("mlp_extractor."):
                p.requires_grad = False
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in policy.parameters())
    if args.tb_only:
        mode = "TB-ONLY (perception+mlp_extractor frozen; steer untouched)"
    elif args.head_only:
        mode = "HEAD-ONLY (perception frozen)"
    else:
        mode = "FULL-BACKBONE"
    print(f"== {mode}: trainable {n_train:,} / {n_tot:,}")
    policy.train()

    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=args.lr)
    stream = _ExpertShardStream(args.shards)
    print(f"== {len(stream.paths)} expert shards in {args.shards} | "
          f"epochs {args.epochs} batch {args.batch} lr {args.lr} "
          f"mirror {args.mirror_aug} turn_up {args.turn_upweight}")

    # PRE-TRAINING PRIOR PROBE (in-domain: expect +, must STAY + after BC).
    policy.eval()
    with torch.no_grad():
        d0 = np.load(stream.paths[0])
        a0 = d0["action"][:, 0].astype(np.float32)  # expert steer (post-shield)
        _p0 = []
        for _s in range(0, len(d0["image"]), 256):
            _b = slice(_s, _s + 256)
            _m = _policy_mean(policy,
                {"image": d0["image"][_b], "lidar": d0["lidar"][_b],
                 "state": d0["state"][_b]}, device)
            _p0.append(_m[:, 0].cpu().numpy())
        p0 = np.concatenate(_p0)
        prior = float(np.corrcoef(p0, a0)[0, 1]) if (p0.std() > 0 and a0.std() > 0) else 0.0
        print(f"== PRE-TRAINING PRIOR: corr(pred, expert_steer) = {prior:+.3f}  "
              f"(in-domain: expect + and it must STAY + after BC; a flip would "
              f"signal a bug, not domain shift)", flush=True)
    policy.train()

    step = 0
    best_corr = -1.0   # select best checkpoint by STEER CORR (not mse -- lowest
                       # mse picks the collapsed constant-mean predictor, the
                       # exact failure that dropped prior +0.478 -> +0.083)
    best_tb_mse = float("inf")  # --tb-only mode: best = lowest throttle/brake mse
    # tb-only: skip turn_upweight (it biased throttle toward 0 via junction frames)
    # and the steer loss (steer is frozen -> must not be touched at all).
    tuw = 1.0 if args.tb_only else args.turn_upweight
    for ep in range(args.epochs):
        for shard_i, (img, lid, state, action) in enumerate(stream):
            ep_loss = 0.0; nb = 0
            for ib, lb, sb, yb in _batched(img, lid, state, action, args.batch,
                                           args.mirror_aug, tuw):
                y_t = torch.from_numpy(yb).to(device).float()
                mean = _policy_mean(policy,
                    {"image": ib, "lidar": lb, "state": sb}, device)
                if args.tb_only:
                    # THROTTLE/BRAKE ONLY. Steer (dim 0) is NEVER in the loss, so
                    # no gradient reaches the steer row of action_net -> the 61M's
                    # working steer (+0.478) is preserved untouched. The latent is
                    # frozen too (mlp_extractor frozen), so the steer output is
                    # fully isolated.
                    # NO clamp on the pred: clamp(x,0,1) has ZERO GRADIENT for x<0
                    # or x>1 (saturation), so states where the 61M throttle mean
                    # was <=0 (e.g. stopped at a junction) got clamp=0 with zero
                    # gradient -> could never be pushed positive -> applied
                    # throttle stayed 0 -> car wouldn't move (OBSERVED). Plain MSE
                    # explodes on the 61M's LARGE unbounded means (loss 222). HUBER
                    # (smooth_l1) is the fix: bounded gradient (<=1) on large means
                    # (no explosion) AND nonzero gradient on negative means (pushes
                    # them UP toward the label -> car moves). Inference clips the
                    # mean to [0,1] (Box space); we just need the mean to LAND in
                    # range, which Huber achieves.
                    loss = F.smooth_l1_loss(mean[:, 1:], y_t[:, 1:])
                else:
                    # STEER (dim 0): cosine + 0.1*L1 (low-variance expert steer ->
                    # MSE collapses to constant-mean; cosine matches direction,
                    # needs turn_upweight so rare real-steer frames feed it).
                    # THROTTLE/BRAKE (dims 1,2): clamped MSE (bounds the unbounded
                    # Gaussian mean; exact magnitude = speed / red-stop control).
                    cos_s = F.cosine_similarity(mean[:, 0:1], y_t[:, 0:1], dim=1, eps=1e-4)
                    l1_s = (mean[:, 0] - y_t[:, 0]).abs()
                    mse_tb = F.mse_loss(mean[:, 1:].clamp(0.0, 1.0), y_t[:, 1:])
                    loss = (1.0 - cos_s).mean() + 0.1 * l1_s.mean() + mse_tb
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                opt.step()
                ep_loss += float(loss.item()); nb += 1; step += 1
            print(f"  ep{ep} shard{shard_i}: {nb} batches, "
                  f"mean loss {ep_loss/max(1,nb):.5f}, step {step}", flush=True)

        # end-of-epoch steer corr + checkpoint (save best + per-epoch).
        policy.eval()
        with torch.no_grad():
            img, lid, state, action = next(iter(stream))
            pred = []
            for s in range(0, len(img), 256):
                b = slice(s, s + 256)
                mean = _policy_mean(policy,
                    {"image": img[b], "lidar": lid[b], "state": state[b]}, device)
                pred.append(mean[:, 0].cpu().numpy())
            pred = np.concatenate(pred)
            corr = float(np.corrcoef(pred, action[:, 0])[0, 1]) \
                if (pred.std() > 0 and action[:, 0].std() > 0) else 0.0
            mse = float(np.mean((pred - action[:, 0]) ** 2))
            # throttle/brake MSE (the metric that matters in --tb-only): re-run
            # the head on the same shard, clamp pred to [0,1], compare to labels.
            tb_pred = []
            for s in range(0, len(img), 256):
                b = slice(s, s + 256)
                _m = _policy_mean(policy,
                    {"image": img[b], "lidar": lid[b], "state": state[b]}, device)
                tb_pred.append(_m[:, 1:].clamp(0.0, 1.0).cpu().numpy())
            tb_pred = np.concatenate(tb_pred, axis=0)
            tb_mse = float(np.mean((tb_pred - action[:, 1:]) ** 2))
            print(f"  [ep{ep}] steer corr {corr:+.3f} (mse {mse:.5f}) | "
                  f"throttle/brake mse {tb_mse:.5f}  "
                  f"(prior {prior:+.3f}; steer must stay +)",
                  flush=True)
        # mode-aware best selection: tb-only -> lowest throttle/brake mse;
        # else -> highest steer corr (lowest-mse picks the collapsed predictor).
        is_best = (tb_mse < best_tb_mse) if args.tb_only else (corr > best_corr)
        if is_best:
            if args.tb_only:
                best_tb_mse = tb_mse
            else:
                best_corr = corr
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            model.save(args.out)
            tag = f"tb_mse {tb_mse:.5f}" if args.tb_only else f"corr {corr:+.3f}"
            print(f"  -> saved best ({tag}) -> {args.out}", flush=True)
        model.save(args.out.replace(".zip", f"_ep{ep}.zip"))
        policy.train()

    # POST-BC prior re-probe (must still be + -- confirms in-domain safety).
    policy.eval()
    with torch.no_grad():
        d0 = np.load(stream.paths[0])
        a0 = d0["action"][:, 0].astype(np.float32)
        _p0 = []
        for _s in range(0, len(d0["image"]), 256):
            _b = slice(_s, _s + 256)
            _m = _policy_mean(policy,
                {"image": d0["image"][_b], "lidar": d0["lidar"][_b],
                 "state": d0["state"][_b]}, device)
            _p0.append(_m[:, 0].cpu().numpy())
        p0 = np.concatenate(_p0)
        post = float(np.corrcoef(p0, a0)[0, 1]) if (p0.std() > 0 and a0.std() > 0) else 0.0
        status = "OK" if post > 0 else "WARNING: flipped (should not happen in-domain)"
        print(f"== POST-BC PRIOR: corr(pred, expert_steer) = {post:+.3f}  "
              f"(was {prior:+.3f}; {status})", flush=True)

    if args.tb_only:
        print(f"== expert-BC agent -> {args.out}  (best throttle/brake mse "
              f"{best_tb_mse:.5f}; steer frozen at prior {prior:+.3f}, "
              f"post {post:+.3f})")
    else:
        print(f"== expert-BC agent -> {args.out}  (best steer corr {best_corr:+.3f}; "
              f"prior {prior:+.3f} -> post {post:+.3f})")
    print(f"   resume RL in CARLA: repoint PIN_RESUME -> {args.out}, "
          f"then restart the supervisor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
