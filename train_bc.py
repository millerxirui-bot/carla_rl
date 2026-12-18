"""Behavior-clone the lidar-dominant PPO on IN-DOMAIN rule-expert demos.

This is the IMITATION pipeline the user asked for ("MAKE IT LEARN HOW A ACTUAL
HUMAN DRIVES -- STOP AT RED LIGHT, DON'T DRIVE TOO FAST"). The expert is the
rule-based ExpertDriver (expert_driver.py) driving correctly IN CARLA: stops at
reds, stops at stop-signs, cruises below the speed cap, creeps at junctions,
holds its lane, brakes for obstacles. Demos are recorded by
record_expert_demos.py as (obs, post-shield-applied-action) pairs.

WHY IN-DOMAIN IS SAFE (the key difference from the comma2k19 path). The demos'
RGB+lidar are CARLA-rendered -- the SAME distribution the 61M PPO's perception
branch was trained on. So full-backbone BC does NOT destroy the prior (the
comma2k19 path destroyed it because real dashcam RGB is out-of-distribution for
a CARLA-trained perception branch + it zeroed the lidar). Here there is no
domain shift and no zeroed lidar -> we train ALL of (rgb_cnn, lidar_cnn,
mlp_extractor, action_net, value_net) toward the expert's applied action. No
freeze, no zero, no negate.

LABEL = the POST-SHIELD applied action (steer/throttle/brake the car ACTUALLY
received after lane-keep + traffic-control + e-brake shields + rate-limit),
stashed by carla_env.step as base._last_applied_action. Cloning the shielded
action means the policy INTERNALISES the shield behaviour (hold lane, stop at
red, don't crash) instead of depending on the shields at inference.

LOSS = cosine-of-centered + 0.1*L1 per action dim, steer weighted 2× (the
ANTI-COLLAPSE loss proven on the comma2k19 path). MSE was tried first and
FAILED on this data: the expert's steer/brake are still mostly near-zero
(steer std 0.124, brake 50% zeros), so MSE collapses to predict-the-mean ->
variance->0, MSE->tiny, but corr cratered +0.440 -> +0.046 in 2 epochs (the
prior destroyed). Cosine forces DIRECTIONAL co-variation (a constant prediction
is the worst cosine score), so it cannot collapse; the L1 keeps amplitude
honest. Per-dim so brake learns to SPIKE at reds/stops. grad-clip 0.5, Adam
lr 5e-5, batch 256, ~8 epochs, device CPU default (GPU may be busy).

PRIOR PROBE: measure corr(pred_steer, expert_steer) before + after BC. The 61M
source has a correct-sign RGB prior (+0.5); in-domain BC must keep it POSITIVE
(stays positive = no prior destruction = in-domain safety confirmed). If it
goes negative, the source checkpoint was RL-flipped -- do NOT ship it.

CLI:
    CUDA_VISIBLE_DEVICES="" .venv/bin/python train_bc.py \\
        --shards expert_shards --epochs 8 \\
        --out checkpoints_lidar_dominant/ppo_lidar_expertbc.zip
    # then resume RL from the BC'd policy (supervisor honors PIN_RESUME):
    #   echo "$PWD/checkpoints_lidar_dominant/ppo_lidar_expertbc.zip" \
    #     > checkpoints_lidar_dominant/PIN_RESUME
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

# train_sb3 (this dir) provides LidarDominantExtractor + _make_image_state_wrapper.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IMG_H, IMG_W = 80, 160
IMG_C = 9            # 3 frame-stacked RGB
LIDAR_G = 96         # BEV grid (G,G,S)
LIDAR_S = 3
SOURCE_STATE_DIM = 12   # the 61M/BC-source checkpoint state dim (no route command)
ROUTE_STATE_DIM  = 13   # +1: the route-command scalar (L4 mission input; carla_env
                        # appends env._route_command as the 13th state slot)
ACTION_DIM = 3       # steer, throttle, brake


# --- obs-space + load machinery: byte-identical to train_bc_lidar.py so the ---
# --- rebuilt policy net matches the 61M checkpoint EXACTLY. -------------------
class _DummyLidarEnv(gym.Env):
    """Obs spaces EXACTLY matching the lidar-dominant agent (after
    _make_image_state_wrapper). SB3 PPO only needs this at load time to rebuild
    the policy; we never step it (BC trains policy.parameters() directly).

    Parameterized on state_dim: SOURCE_STATE_DIM (12) to load a 652-source
    checkpoint, ROUTE_STATE_DIM (13) to build the 653 route-command target."""

    def __init__(self, state_dim=SOURCE_STATE_DIM):
        super().__init__()
        from gymnasium import spaces
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, (IMG_H, IMG_W, IMG_C), np.uint8),
            "lidar": spaces.Box(0, 255, (LIDAR_G, LIDAR_G, LIDAR_S), np.uint8),
            "state": spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
        })
        self.action_space = spaces.Box(np.array([-1.0, 0.0, 0.0]),
                                       np.array([1.0, 1.0, 1.0]),
                                       dtype=np.float32)
        self._state_dim = state_dim

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return ({"image": np.zeros((IMG_H, IMG_W, IMG_C), np.uint8),
                 "lidar": np.zeros((LIDAR_G, LIDAR_G, LIDAR_S), np.uint8),
                 "state": np.zeros(self._state_dim, np.float32)}, {})

    def step(self, action):
        raise RuntimeError("DummyLidarEnv.step never called -- BC trains "
                           "policy.parameters() directly.")


def _load_agent(ckpt: str, device: str):
    """Load the lidar-dominant PPO into a dummy env -> model.policy IS the agent
    (LidarDominantExtractor, 12-state). NO freeze -- full-backbone BC (in-domain
    safe: the demos' RGB+lidar match the agent's training distribution, so training
    all backbones cannot destroy the prior the way OOD comma2k19 RGB does)."""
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


def _build_route_policy(model_old, device):
    """Build a fresh 13-state (features_dim 653) PPO and SURGICALLY copy the
    12-state (652) source's weights into it.

    The state branch of LidarDominantExtractor is param-less (nn.Flatten), so
    adding the route-command dim changes ONLY the post-extractor actor/critic
    head Linears (input 652 -> 653). We grow those by 1 column and ZERO-INIT the
    new (command) column -> the route policy behaves IDENTICALLY to the source
    at step 0 (command has zero influence until BC trains it). All CNN weights
    (lidar_cnn/head, rgb_cnn/head) load 1:1 (no shape change) -> the perception
    prior is fully preserved, and the swerve-fix std (ppo_lidar_expertbc.zip
    ~0.082) carries over unchanged.

    num_timesteps is copied from the source so the supervisor's latest_ckpt +
    train_sb3 --resume land at 61M (the surgical copy is weight-only)."""
    from stable_baselines3 import PPO
    from train_sb3 import LidarDominantExtractor
    env = _DummyLidarEnv(ROUTE_STATE_DIM)
    model_new = PPO(
        "MultiInputPolicy", env, verbose=0, device=device,
        policy_kwargs=dict(features_extractor_class=LidarDominantExtractor,
                           log_std_init=-1.0),
        n_steps=4096, batch_size=64, n_epochs=15,
        learning_rate=5e-5, gamma=0.99, ent_coef=0.001, clip_range=0.2,
        seed=0,
    )
    old_sd = model_old.policy.state_dict()
    new_sd = model_new.policy.state_dict()
    copied = expanded = skipped = 0
    for k, v in new_sd.items():
        if k not in old_sd:
            skipped += 1                       # new param (none expected)
            continue
        ov = old_sd[k]
        if ov.shape == v.shape:
            new_sd[k] = ov.clone()             # exact: CNNs, biases, action_net, log_std, ...
            copied += 1
        elif (v.dim() == 2 and ov.dim() == 2
              and ov.shape[0] == v.shape[0]
              and ov.shape[1] + 1 == v.shape[1]):
            # the head Linear grew by 1 in input dim (652->653): copy old
            # columns, ZERO the new command column -> zero influence at init.
            grown = v.clone()
            grown[:, :ov.shape[1]] = ov
            grown[:, ov.shape[1]:] = 0.0
            new_sd[k] = grown
            expanded += 1
        else:
            print(f"  [surgery] WARN unmatched {k}: old {tuple(ov.shape)} "
                  f"vs new {tuple(v.shape)} -- left fresh init")
            skipped += 1
    model_new.policy.load_state_dict(new_sd, strict=True)
    model_new.num_timesteps = getattr(model_old, "num_timesteps", 0)
    print(f"== surgery 652->653: copied {copied} tensors, expanded {expanded} "
          f"head Linear(s) (command col zero-init), skipped {skipped} "
          f"(num_timesteps={model_new.num_timesteps})", flush=True)
    return model_new


def _policy_mean(policy, obs_np: dict, device: str) -> torch.Tensor:
    """Run the agent's action head on a numpy obs batch -> action mean (B,3).
    Routes through policy.obs_to_tensor (the SAME path predict uses) so
    NHWC->NCHW transpose + uint8 /255 normalization both match."""
    obs_t, _ = policy.obs_to_tensor(obs_np)
    obs_t = {k: v.to(device) for k, v in obs_t.items()}
    dist = policy.get_distribution(obs_t)
    return dist.distribution.mean            # (B, 3)


def _cos_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cosine-of-centered + 0.1*L1 -- the ANTI-COLLAPSE loss proven on the
    comma2k19 BC path (train_bc_lidar.py).

    MSE on low-variance action dims (steer mostly ~0, brake mostly 0) is
    minimised by predicting the constant MEAN -> variance -> 0, MSE -> tiny,
    but corr collapses to ~0 (verified this run: prior +0.440 -> ep2 +0.086 ->
    plateau +0.046 under MSE -- the model learned to emit a constant steer and
    destroyed its good prior). Cosine-of-centered is the fix: a constant
    prediction scores cos=0 -> loss=1 (the WORST score), so the model is FORCED
    to co-vary in direction with the label. The +0.1*L1 is an amplitude term so
    the predicted MAGNITUDE tracks the label (cosine alone is scale-free -> the
    degenerate "correct direction, zero/explosive amplitude" solutions)."""
    pc = pred - pred.mean()
    tc = target - target.mean()
    cos = (pc * tc).sum() / (pc.norm() * tc.norm() + 1e-6)
    return (1.0 - cos) + 0.10 * F.l1_loss(pred, target)


class ExpertShardStream:
    """Stream expert_shards/*.npz (in-domain CARLA demos from
    record_expert_demos.py) one shard at a time -> one shard in RAM at a time.

    Shard schema (consumed here):
        image  (N,80,160,9) uint8   # 3-frame-stacked RGB (channels-last)
        lidar  (N,96,96,3)  uint8   # 3-frame-stacked lidar BEV (channels-last)
        state  (N,12)       float32  # [speed,heading_err,lateral,steer_prev,
                                     #  red,yellow,green,tl_dist,
                                     #  stop,yield,speedlim,sign_dist]
        action (N,3)        float32 # post-shield (steer,throttle,brake)

    No negate (in-domain -- the expert's steer is already in CARLA convention,
    +steer=right). No lidar-zero (real CARLA lidar BEV). No state-expand (already
    12-dim). This is the contrast with the comma2k19 _ShardStream."""

    def __init__(self, shard_dir: str):
        self.paths = sorted(glob.glob(os.path.join(shard_dir, "*.npz")))
        if not self.paths:
            raise FileNotFoundError(
                f"no .npz shards in {shard_dir} "
                "(run record_expert_demos.py first)")

    def __iter__(self):
        for p in self.paths:
            d = np.load(p)
            # state/action are float32 already; coerce to be safe.
            state = d["state"].astype(np.float32)
            sd = state.shape[-1]
            if sd < ROUTE_STATE_DIM:
                # stale pre-route shard (12-state): pad a zero command column
                # so the 653 route policy doesn't crash. LOUD warning -- real
                # route-following BC needs 13-state shards with actual turn
                # commands (re-record with route command ON).
                if not getattr(self, "_warned_pad", False):
                    print(f"!! WARNING: shard {os.path.basename(p)} state dim "
                          f"{sd} < {ROUTE_STATE_DIM} -- padding command=0 "
                          f"(straight). Re-record demos with route command ON "
                          f"for real route-following BC.", flush=True)
                    self._warned_pad = True
                pad = np.zeros(state.shape[:-1] + (ROUTE_STATE_DIM - sd,),
                               dtype=np.float32)
                state = np.concatenate([state, pad], axis=-1)
            yield (d["image"], d["lidar"], state, d["action"].astype(np.float32))


def _batched(img, lid, state, action, batch, mirror_aug=False):
    """Yield (image, lidar, state12, action3) numpy batches, shuffled per shard.

    mirror_aug: 50% L-R image flip + negate steer + the mirror-flipped state
    dims (heading_err, lateral, steer_prev). Driving is left-right symmetric, so
    this doubles the data with correct labels. Throttle/brake unchanged.
    """
    n = len(img)
    idx = np.random.permutation(n)
    for s in range(0, n, batch):
        b = idx[s:s + batch]
        ib = img[b]
        lb = lid[b]
        sb = state[b].copy()
        yb = action[b].copy()
        if mirror_aug:
            flip = np.random.rand(len(b)) < 0.5
            if flip.any():
                ib = ib.copy()
                ib[flip] = np.ascontiguousarray(ib[flip][:, ::-1, :])
                sb[flip, 1] = -sb[flip, 1]   # heading_err
                sb[flip, 2] = -sb[flip, 2]   # lateral
                sb[flip, 3] = -sb[flip, 3]   # steer_prev
                yb[flip, 0] = -yb[flip, 0]   # steer label
        yield (ib, lb, sb, yb)


def _steer_corr(policy, stream, device, n_shards=2):
    """corr(pred_steer, expert_steer) probe. The expert is a CORRECT in-domain
    driver, so a correct-sign warmstart should already correlate POSITIVELY with
    it; BC should RAISE the corr. Going NEGATIVE = the source's RGB polarity is
    flipped (RL-flipped lineage) -> do NOT ship. This is the in-domain analog of
    train_bc_lidar's prior probe."""
    policy.eval()
    preds, labels = [], []
    seen = 0
    with torch.no_grad():
        for img, lid, state, action in stream:
            for s in range(0, len(img), 256):
                b = slice(s, s + 256)
                mean = _policy_mean(policy,
                                    {"image": img[b], "lidar": lid[b],
                                     "state": state[b]}, device)
                preds.append(mean[:, 0].cpu().numpy())
                labels.append(action[b, 0])
            seen += 1
            if seen >= n_shards:
                break
    policy.train()
    p = np.concatenate(preds); y = np.concatenate(labels)
    if p.std() <= 0 or y.std() <= 0:
        return 0.0
    return float(np.corrcoef(p, y)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="expert_shards")
    ap.add_argument("--out",
                    default="checkpoints_lidar_dominant/ppo_lidar_routecbc.zip",
                    help="output ROUTE-BC checkpoint (13-state/653; loads into "
                         "train_sb3 --resume; repoint PIN_RESUME here to resume "
                         "RL from the route-following BC'd policy).")
    ap.add_argument("--ckpt", default="checkpoints_lidar_dominant/"
                                      "ppo_lidar_expertbc.zip",
                    help="652/12-state PPO to surgically grow into the 653/13-"
                         "state route policy. DEFAULT = ppo_lidar_expertbc.zip "
                         "(the lane-follow BC init, +0.748 steer corr, non-"
                         "hacking). The surgery copies its weights 652->653 and "
                         "zero-inits the new command column.")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5,
                    help="Adam lr. LOWERED 1e-4->5e-5 (matches the proven comma "
                         "BC hyperparams): the cosine gradient is large near the "
                         "zero-crossing, so a lower lr + grad-clip keeps the conv "
                         "weights from diverging.")
    ap.add_argument("--grad-clip", type=float, default=0.5,
                    help="max grad-norm on the manual opt step (tightened 1.0->"
                         "0.5 for cosine stability near the zero-crossing).")
    ap.add_argument("--steer-weight", type=float, default=2.0,
                    help="MSE weight on the steer dim (vs 1.0 on throttle/brake).")
    ap.add_argument("--mirror-aug", action="store_true", default=False,
                    help="50%% L-R image flip + negate steer/state mirror dims "
                         "(doubles data; off by default -- the expert already "
                         "has perturbation coverage).")
    ap.add_argument("--device", default=None,
                    help="auto/cpu/cuda; default auto (CPU-safe so the GPU lidar "
                         "PPO can keep running).")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"== device: {device}  (CUDA_VISIBLE_DEVICES="
          f"'{os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')}')")

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(
            f"--ckpt not found: {args.ckpt}. The clean 61M source is the default; "
            f"if it was quarantined, point --ckpt at a known correct-sign ckpt.")
    print(f"== warmstarting from (652/12-state source): {args.ckpt}")
    model_old = _load_agent(args.ckpt, device)
    # SURGICAL 652->653: grow the 12-state source into the 13-state route
    # policy (command column zero-init -> identical behavior at step 0; the
    # perception prior + the swerve-fix std carry over unchanged).
    model = _build_route_policy(model_old, device)
    del model_old
    policy = model.policy
    # NO freeze: full-backbone BC (in-domain safe -- no OOD RGB, no zeroed lidar).
    policy.train()
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in policy.parameters())
    print(f"== trainable params: {n_train:,} / {n_tot:,} (full-backbone, "
          f"nothing frozen -- in-domain BC)")

    opt = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad],
                           lr=args.lr)
    stream = ExpertShardStream(args.shards)
    print(f"== {len(stream.paths)} expert shards in {args.shards} | "
          f"epochs {args.epochs} batch {args.batch} lr {args.lr} "
          f"steer_weight {args.steer_weight} mirror_aug {args.mirror_aug}")

    # PRE-TRAINING PRIOR PROBE: must be POSITIVE (correct-sign 61M source).
    prior = _steer_corr(policy, stream, device)
    print(f"== PRE-TRAINING PRIOR: corr(pred_steer, expert_steer) = {prior:+.3f}  "
          f"(>0 = correct-sign source, in-domain BC will raise it; "
          f"<0 = source RGB is flipped -> ABORT, do not ship)", flush=True)
    if prior < 0.0:
        print("!! WARNING: negative prior -- the source checkpoint's RGB polarity "
              "is flipped. BC would amplify a wrong-sign prior. Refusing to train "
              "from this source. Use ppo_lidar_61000000_steps.zip (clean +0.5).")
        return 2

    best_corr = prior
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    step = 0
    for ep in range(args.epochs):
        for shard_i, (img, lid, state, action) in enumerate(stream):
            ep_loss = 0.0; nb = 0
            for ib, lb, sb, yb in _batched(img, lid, state, action,
                                           args.batch, args.mirror_aug):
                y_t = torch.from_numpy(yb).to(device).float()
                mean = _policy_mean(policy,
                                    {"image": ib, "lidar": lb, "state": sb}, device)
                # Cosine-of-centered + L1 on ALL 3 dims (steer weighted 2x).
                # MSE collapsed the prior this run (prior +0.440 -> +0.046 plateau
                # in 2 epochs -- the predict-the-mean failure). Cosine forces
                # co-variation in DIRECTION (a constant prediction is the WORST
                # cosine score), so it cannot collapse to predict-the-mean. The
                # L1 keeps amplitude honest. Applied per-dim so brake learns to
                # SPIKE at reds/stops (cosine resists the all-zero collapse too).
                loss_steer = _cos_l1(mean[:, 0], y_t[:, 0])
                loss_thr = _cos_l1(mean[:, 1], y_t[:, 1])
                loss_brk = _cos_l1(mean[:, 2], y_t[:, 2])
                loss = (args.steer_weight * loss_steer + loss_thr + loss_brk) \
                       / (args.steer_weight + 2.0)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in policy.parameters() if p.requires_grad],
                    args.grad_clip)
                opt.step()
                ep_loss += float(loss.item()); nb += 1; step += 1
            print(f"  ep{ep} shard{shard_i}: {nb} batches, "
                  f"mean loss(MSE) {ep_loss/max(1,nb):.5f}, step {step}",
                  flush=True)

        # end-of-epoch prior probe + checkpoint.
        corr = _steer_corr(policy, stream, device)
        print(f"  [ep{ep}] corr(pred_steer, expert_steer) = {corr:+.3f}  "
              f"(best {max(best_corr, corr):+.3f}; MUST stay >0 -- negative = "
              f"prior destroyed, ABORT)", flush=True)
        if corr < 0.0:
            print("!! ABORT: corr went negative -- full-backbone BC flipped the "
                  "RGB prior (the documented prior-destruction failure). This "
                  "should NOT happen in-domain; if it does, the source was "
                  "poisoned or the lr is too high. Stopping before saving.")
            return 3
        if corr >= best_corr:
            best_corr = corr
            model.save(args.out)
            print(f"  -> saved best -> {args.out}", flush=True)
        model.save(args.out.replace(".zip", f"_ep{ep}.zip"))
    print(f"== best in-domain BC policy -> {args.out}  "
          f"(steer corr {best_corr:+.3f}, prior {prior:+.3f}->{best_corr:+.3f})")
    print(f"   resume RL in CARLA: repoint PIN_RESUME -> {args.out}, then the "
          f"supervisor's next recycle resumes PPO from the BC'd policy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
