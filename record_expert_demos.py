"""Record in-domain behavior-cloning demos from the rule-based ExpertDriver.

This is the IMITATION data source the user asked for ("MAKE IT LEARN HOW A
ACTUAL HUMAN DRIVES -- STOP AT RED LIGHT, DON'T DRIVE TOO FAST"). The expert
is a deterministic rule-based driver (expert_driver.py) that drives correctly
IN CARLA: stops at reds, stops at stop-signs, cruises below the speed cap,
creeps at junctions, holds its lane, brakes for obstacles. Because it drives
in CARLA, the recorded (obs, action) pairs are IN-DOMAIN -- the RGB+lidar
match the 61M PPO perception branch, so full-backbone BC will NOT destroy the
prior (unlike the comma2k19 path, which has real-RGB domain shift + no lidar).

KEY CHOICE -- the label is the POST-SHIELD APPLIED action
(`base._last_applied_action`, stashed in carla_env.step after the
rate-limit), not the expert's raw intent. The env's narrow shields
(lane-keep / traffic-control red+stop / emergency-brake) correct the expert's
base action each step; recording the corrected action means the policy
INTERNALISES the shield behaviour (hold lane, stop at red, don't crash)
rather than depending on the shields at inference. Shields stay ON during
recording (no reward -> no training trap; the "supervisor-trap" only applies
to PPO training, not to collecting demos).

Optional light perturbation (±perturb on steer/throttle) drives the car into
off-centre / recovery states so the demos include correction frames; the
shielded label absorbs it. Default small (0.05).

Shard schema (consumed by train_bc.py):
    image  (N, 80, 160, 9) uint8     # 3 frame-stacked RGB (channels-last)
    lidar  (N, 96, 96, 3) uint8     # 3 frame-stacked lidar BEV (channels-last)
    state  (N, 12)        float32   # [speed_kmh,heading_err,lateral,steer_prev,
                                   #  red,yellow,green,tl_dist,
                                   #  stop,yield,speedlim,sign_dist]
    action (N, 3)          float32  # post-shield (steer, throttle, brake) applied

CLI:
    .venv/bin/python record_expert_demos.py --episodes 200 --out expert_shards

OPERATIONAL: CarlaRLEnv needs the carla-server in sync mode EXCLUSIVELY. The
running PPO (supervise_lidar.sh) owns :2000 -- a second sync client double-
ticks the world and corrupts both. Kill the PPO first (it restarts from the
pinned 61M each recycle anyway, so nothing durable is lost), then run this.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from carla_env import CarlaRLEnv
from expert_driver import ExpertDriver
from train_sb3 import _make_image_state_wrapper

SHARD_SIZE = 2000  # (obs,action) pairs per .npz shard


def _save_premade_route(base, path: str) -> None:
    """Serialize the env's current planned route (base._route, a list of
    (carla.Waypoint, RoadOption) tuples from GlobalRoutePlanner.trace_route) to
    a JSON file of {x,y,z,cmd} waypoint dicts. Used to save a few deterministic
    'premade' routes for eval/replay (the env's reset accepts
    options={"route_file": <path>} to replay one verbatim)."""
    import json
    route = getattr(base, "_route", []) or []
    wps = []
    for wp, ro in route:
        try:
            t = wp.transform.location
            wps.append({
                "x": float(t.x), "y": float(t.y), "z": float(t.z),
                "cmd": getattr(ro, "name", str(ro)),
            })
        except Exception:
            continue
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(wps, f)
    print(f"  saved premade route -> {path} ({len(wps)} waypoints)", flush=True)


def collect(
    episodes: int,
    out_dir: str,
    map_name: str = "Town03",
    num_vehicles: int = 20,
    num_walkers: int = 10,
    num_obstacles: int = 8,
    seed: int = 0,
    perturb: float = 0.05,
    max_steps_per_ep: int = 4000,
    use_route: bool = False,
    save_premade: int = 0,
    premade_dir: str = "premade_routes",
) -> int:
    os.makedirs(out_dir, exist_ok=True)

    Wrap = _make_image_state_wrapper()
    # safety_supervisor ON + e-brake/tc/lane-keep shields ON: the post-shield
    # applied action is the BC label, so demos internalise the safety.
    base = CarlaRLEnv(
        map_name=map_name,
        num_vehicles=num_vehicles,
        num_walkers=num_walkers,
        num_obstacles=num_obstacles,
        frame_skip=4,
        obs_width=160,
        obs_height=80,
        safety_supervisor=True,
        sign_reader_yolo=False,
        use_lidar=True,
        use_route=use_route,
    )
    env = Wrap(base)
    expert = ExpertDriver()
    print(f"== expert: rule-based ExpertDriver (in-domain CARLA demos)")
    print(f"== shields: safety_supervisor+ON e-brake+ON tc+ON lane-keep+ON "
          f"(label = post-shield applied action)")

    rng = np.random.default_rng(seed)
    shard_idx = 0
    total_steps = 0
    buf_img: list = []
    buf_lid: list = []
    buf_state: list = []
    buf_action: list = []

    def flush() -> None:
        nonlocal shard_idx, buf_img, buf_lid, buf_state, buf_action
        if len(buf_img) < 2:
            return
        path = os.path.join(out_dir, f"expert_{shard_idx:05d}.npz")
        np.savez_compressed(
            path,
            image=np.stack(buf_img).astype(np.uint8),
            lidar=np.stack(buf_lid).astype(np.uint8),
            state=np.stack(buf_state).astype(np.float32),
            action=np.stack(buf_action).astype(np.float32),
        )
        print(f"  wrote {path}  ({len(buf_img)} samples, total {total_steps})",
              flush=True)
        shard_idx += 1
        buf_img, buf_lid, buf_state, buf_action = [], [], [], []

    ep = 0
    obs, info = env.reset(seed=seed)
    while ep < episodes:
        # Expert intent at the CURRENT obs (reads base's stashed perception:
        # _lateral/_heading_err/_near_junction/_forward_obstacle_distance()/
        # _tl_focus_*/_near_stop_dist/_tc_stop_served/_active_speedlim).
        base_action = np.asarray(expert.act(base), dtype=np.float32)

        # optional light perturbation for state coverage (steer/throttle); the
        # shields absorb it and the recorded label is the shielded result.
        if perturb > 0.0:
            base_action = base_action + rng.normal(0.0, perturb, size=3)
            # never perturb brake upward into a phantom e-stop; keep it sane.
            base_action[1] = max(0.0, base_action[1])
            base_action[2] = max(0.0, base_action[2])
        base_action = np.clip(base_action, [-1.0, 0.0, 0.0], [1.0, 1.0, 1.0]).astype(np.float32)

        # capture the obs BEFORE stepping (it pairs with the action applied
        # DURING this step).
        cur_img = np.asarray(obs["image"]).astype(np.uint8)
        cur_lid = np.asarray(obs["lidar"]).astype(np.uint8)
        cur_state = np.asarray(obs["state"]).astype(np.float32)

        obs, reward, term, trunc, info = env.step(base_action)
        total_steps += 1

        # label = the action ACTUALLY applied after shields + rate-limit
        # (stashed by carla_env.step). This is what the policy must reproduce.
        applied = np.asarray(base._last_applied_action, dtype=np.float32)
        buf_img.append(cur_img)
        buf_lid.append(cur_lid)
        buf_state.append(cur_state)
        buf_action.append(applied)

        if len(buf_img) >= SHARD_SIZE:
            flush()

        if term or trunc or (total_steps % max_steps_per_ep == 0):
            ep += 1
            print(f"  [ep{ep}] end (term={term} trunc={trunc}) "
                  f"total_steps={total_steps}", flush=True)
            obs, info = env.reset(seed=seed + ep)

    flush()  # final partial shard
    try:
        env.close()
    except Exception:
        pass
    print(f"== DONE: {total_steps} steps, {shard_idx} shards, {ep} episodes "
          f"-> {out_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200,
                   help="number of episodes to drive under the expert "
                        "(200 eps * up to 4000 steps ~= lots of demos)")
    ap.add_argument("--out", default="expert_shards")
    ap.add_argument("--map", default="Town03")
    ap.add_argument("--num-vehicles", type=int, default=20)
    ap.add_argument("--num-walkers", type=int, default=10)
    ap.add_argument("--num-obstacles", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturb", type=float, default=0.05,
                   help="N(0, perturb) added to the expert's base action for "
                        "state coverage (absorbed by shields; 0 = clean)")
    ap.add_argument("--max-steps-per-ep", type=int, default=4000)
    ap.add_argument("--use-route", action="store_true",
                   help="record 13-d route-following demos (ExpertDriver turns at "
                        "junctions per the route command) -- REQUIRED to train the "
                        "command column so the policy can follow A->B routes.")
    args = ap.parse_args()
    return collect(
        episodes=args.episodes, out_dir=args.out, map_name=args.map,
        num_vehicles=args.num_vehicles, num_walkers=args.num_walkers,
        num_obstacles=args.num_obstacles, seed=args.seed, perturb=args.perturb,
        max_steps_per_ep=args.max_steps_per_ep, use_route=args.use_route,
    )


if __name__ == "__main__":
    sys.exit(main())
