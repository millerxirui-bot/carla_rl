"""Harvest deterministic driving demonstrations from the 61M lidar-dominant
PPO expert, for distillation into a vision-only student (see train_ppo_distill.py).

WHY. The expert's actions are computed by a policy whose MAIN backbone is the
lidar BEV (it perceives the world in 3D) + an RGB corroborator. We record
(image, 12-state, expert_action) per step but DROP the lidar from the saved
shards. A student trained on those shards takes ONLY camera + state and must
learn to reproduce the expert's actions from pixels -- so 61M steps of
lidar-guided driving transfer into a free camera-driving policy, skipping the
slow, crash-prone vision-RL phase. That's the asymmetry that makes this work:
the expert SAW more than the student ever sees, yet the student imitates it.

Expert = the PPO run DETERMINISTICALLY (mean action, std=0) in real CARLA
Town03. Labels are ALWAYS the clean expert action at the CURRENT obs; to get
recovery / off-center state coverage (not just perfect-tracking frames), we
execute a PERTURBED action (expert + small noise + occasional kick) so the env
visits off-distribution states, then re-query the expert at the next
(perturbed) obs. This mirrors ml_sim/collect_expert.py's kick logic but with a
PPO expert instead of a PD lane-keeper and the real CarlaRLEnv instead of the
synthetic Town01 env.

Shard schema (consumed by train_ppo_distill.py --shards):
    image  (N, 80, 160, 9) uint8    # 3 frame-stacked RGB (channels-last)
    state  (N, 12)         float32  # [speed,heading_err,lateral,steer_prev,
                                    #  red,yellow,green,tl_dist,
                                    #  stop,yield,speedlim,sign_dist]
    action (N, 3)           float32  # expert (steer, throttle, brake) in [-1,1]

CLI:
    .venv/bin/python collect_ppo_expert.py \\
        --ckpt checkpoints_lidar_dominant/ppo_lidar_<latest>_steps.zip \\
        --n-shards 400 --out dashcam/ppo_shards

GATE: only run this once the PPO has recovered (std ~< 0.5, smooth committed
driving on the live feed). Harvesting a flailing expert gives noisy labels.
The running PPO owns the one sync `carla-server`; pause the supervisor first
(it frees the sim), harvest, then resume -- see the plan file.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from carla_env import CarlaRLEnv
from train_sb3 import _make_image_state_wrapper

SHARD_SIZE = 300  # steps per .npz; matches collect_expert.py


def _latest_ckpt(ckpt_dir: str, prefix: str) -> str:
    import glob
    pats = [os.path.join(ckpt_dir, f"{prefix}_*_steps.zip"),
            os.path.join(ckpt_dir, f"{prefix}*.zip")]
    best = None
    for pat in pats:
        for p in glob.glob(pat):
            if best is None or p > best:
                best = p
    if not best:
        raise FileNotFoundError(f"no checkpoint matching {pats}")
    return best


def collect(
    ckpt: str,
    n_shards: int,
    out_dir: str,
    map_name: str = "Town03",
    num_vehicles: int = 8,
    num_walkers: int = 5,
    seed: int = 0,
    action_noise: float = 0.06,   # N(0, action_noise) added to EXECUTED action
    kick_prob: float = 0.03,       # chance of a larger recovery kick per step
    kick_mag: float = 0.25,
    action_noise_on: bool = True,
) -> int:
    os.makedirs(out_dir, exist_ok=True)
    from stable_baselines3 import PPO

    Wrap = _make_image_state_wrapper()
    # CarlaRLEnv needs a live carla-server (sync). The supervisor must be
    # STOPPED first so its world.tick() loop doesn't fight ours.
    base = CarlaRLEnv(map_name=map_name, num_vehicles=num_vehicles,
                      num_walkers=num_walkers, frame_skip=4)
    env = Wrap(base)
    model = PPO.load(ckpt, env=env, device="auto")
    print(f"== expert loaded: {ckpt}  (num_timesteps={model.num_timesteps})")

    rng = np.random.default_rng(seed)
    shard_idx = 0
    step = 0
    buf_img: list = []
    buf_state: list = []
    buf_action: list = []

    def flush() -> None:
        nonlocal shard_idx, buf_img, buf_state, buf_action
        if len(buf_img) < 2:
            return
        path = os.path.join(out_dir, f"ppo_{shard_idx:05d}.npz")
        np.savez_compressed(
            path,
            image=np.stack(buf_img).astype(np.uint8),
            state=np.stack(buf_state).astype(np.float32),
            action=np.stack(buf_action).astype(np.float32),
        )
        print(f"  wrote {path}  ({len(buf_img)} samples, total {step})", flush=True)
        shard_idx += 1
        buf_img, buf_state, buf_action = [], [], []

    ep = 0
    obs, info = env.reset(seed=seed)
    while shard_idx < n_shards:
        # CLEAN expert action = the label (deterministic mean, std=0).
        clean_action, _ = model.predict(obs, deterministic=True)
        clean_action = np.asarray(clean_action, dtype=np.float32).reshape(-1)

        # RECORD the (obs, expert_action) pair. Drop lidar -- the student is
        # vision-only; it must not see the expert's 3D advantage.
        buf_img.append(np.asarray(obs["image"]).astype(np.uint8))      # (80,160,9)
        buf_state.append(np.asarray(obs["state"]).astype(np.float32))  # (12,)
        buf_action.append(clean_action)                                  # (3,)

        # EXECUTE a (optionally perturbed) action so the env visits recovery /
        # off-center states -> the NEXT obs is diverse, and we re-query the
        # expert there. The label above stays the clean action at THIS obs.
        exec_action = clean_action.copy()
        if action_noise_on:
            exec_action = exec_action + rng.normal(0, action_noise, size=3)
            if rng.random() < kick_prob:
                # kick the STEER mostly (recovery states are lateral/heading)
                exec_action[0] += float(rng.uniform(-kick_mag, kick_mag))
        exec_action = np.clip(exec_action, -1.0, 1.0).astype(np.float32)

        obs, reward, term, trunc, info = env.step(exec_action)
        step += 1
        if step % SHARD_SIZE == 0:
            flush()
        if term or trunc:
            ep += 1
            obs, info = env.reset(seed=seed + ep)

    flush()  # final partial shard
    env.close() if hasattr(env, "close") else None
    print(f"== DONE: {step} steps, {shard_idx} shards -> {out_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="expert PPO checkpoint .zip (default: latest in "
                         "checkpoints_lidar_dominant/ matching ppo_lidar_*)")
    ap.add_argument("--ckpt-dir", default="checkpoints_lidar_dominant")
    ap.add_argument("--ckpt-prefix", default="ppo_lidar")
    ap.add_argument("--n-shards", type=int, default=400,
                    help="stop after writing this many shards "
                         "(400 shards * 300 steps = 120k (obs,action) pairs)")
    ap.add_argument("--out", default="dashcam/ppo_shards")
    ap.add_argument("--map", default="Town03")
    ap.add_argument("--num-vehicles", type=int, default=8)
    ap.add_argument("--num-walkers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--action-noise", type=float, default=0.06)
    ap.add_argument("--kick-prob", type=float, default=0.03)
    ap.add_argument("--kick-mag", type=float, default=0.25)
    ap.add_argument("--no-perturb", action="store_true",
                    help="execute the clean expert action verbatim (pure "
                         "deterministic rollouts; less state diversity but "
                         "cleanest).")
    args = ap.parse_args()

    ckpt = args.ckpt or _latest_ckpt(args.ckpt_dir, args.ckpt_prefix)
    return collect(
        ckpt=ckpt, n_shards=args.n_shards, out_dir=args.out,
        map_name=args.map, num_vehicles=args.num_vehicles,
        num_walkers=args.num_walkers, seed=args.seed,
        action_noise=args.action_noise, kick_prob=args.kick_prob,
        kick_mag=args.kick_mag, action_noise_on=not args.no_perturb,
    )


if __name__ == "__main__":
    sys.exit(main())
