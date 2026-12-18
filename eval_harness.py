#!/usr/bin/env python3
"""Phase-1 KPI/eval harness (item 5 of the L4 roadmap).

Runs a FROZEN PPO checkpoint through a small scenario set in CARLA and reports
measurable driving-competence KPIs -- turning "is it driving well?" from a gut
read into numbers:

  - route_completion_rate : fraction of episodes that reached the goal / completed the route
  - collision_rate        : fraction of episodes that crashed (collision / off-road)
  - disengagement_per_mile: (non-completed episodes) / total miles driven -- the L4-readiness
                            seed metric (a non-completion = the policy would need a human takeover)
  - mean_speed_mph        : distance / sim-time, averaged across episodes
  - mean_ep_len           : steps per episode

EXCLUSIVE CARLA: sync mode = one ticking client. This MUST run with the
training PPO STOPPED. The user fires the PPO kill, then launches this:
    .venv/bin/python eval_harness.py --model ppo_lidar_routecbc.zip --map Town01
    .venv/bin/python eval_harness.py --model ppo_lidar_routecbc.zip --episodes 3 --max-steps 800

Reuses view_policy.py's frozen-policy + env-ctor pattern (CarlaRLEnv +
_make_image_state_wrapper + PPO.load). safety_supervisor ON (eval-realistic).
Harvests the env's per-step info dict (distance, step, crash, success, sim_dt)
-- no deep coupling to env internals, so reward changes don't break it.

Honest scope (Phase 1, [[carla-l4-production-pivot]]): measures SIM driving
competence ONLY. NOT real-world validation, NOT a cert artifact, and the
numbers do NOT by themselves move toward L4 (L4 is gated by real-world
validation + cert + HW). This is the measurable substrate + the seed of the
Phase-4 validation harness (scenario library + KPIs + falsification grow there).
"""
import argparse
import json
import os
import sys
import time

import numpy as np  # noqa: F401  (env imports expect it in scope)
from stable_baselines3 import PPO

from carla_env import CarlaRLEnv
from train_sb3 import _make_image_state_wrapper

HERE = os.path.dirname(os.path.abspath(__file__))
CKDIR = os.path.join(HERE, "checkpoints_lidar_dominant")
M_PER_MILE = 1609.344

# Built-in v1 scenario set: vary traffic density + a route-follow scenario.
# Each scenario rebuilds the env (CARLA actor respawn) -- acceptable for an
# offline eval (PPO stopped). Expand via --scenarios <file.json> for Phase 4.
DEFAULT_SCENARIOS = [
    {"name": "light_traffic", "num_vehicles": 5,  "num_walkers": 2, "num_obstacles": 2, "use_route": False},
    {"name": "dense_traffic", "num_vehicles": 20, "num_walkers": 10, "num_obstacles": 8, "use_route": False},
    {"name": "route_follow",  "num_vehicles": 10, "num_walkers": 5, "num_obstacles": 4, "use_route": True},
]


def resolve_model(path: str) -> str:
    if os.path.exists(path):
        return path
    p = os.path.join(CKDIR, path)
    if os.path.exists(p):
        return p
    # default: the pinned BC active head if the user gives no --model
    rp = os.path.join(CKDIR, "ppo_lidar_routecbc.zip")
    if os.path.exists(rp) and path == "routecbc":
        return rp
    raise FileNotFoundError(f"model not found: {path} (also tried {p})")


def classify_outcome(info: dict, terminated: bool, truncated: bool) -> str:
    """One outcome label per episode, from info flags only (no internals)."""
    if info.get("success"):
        return "completed"
    if info.get("crash"):
        return "crashed"
    if truncated:
        return "timeout"
    if terminated:          # idle-TERM / red-run-terminate / off-road-term -> "needed takeover"
        return "stall_other"
    return "unknown"


def build_env(scenario: dict, map_name: str, coco: bool, frame_skip: int) -> "CarlaRLEnv":
    """Construct the eval env for one scenario (mirrors view_policy.run_env)."""
    base = CarlaRLEnv(
        map_name=map_name,
        num_vehicles=scenario["num_vehicles"],
        num_walkers=scenario["num_walkers"],
        num_obstacles=scenario["num_obstacles"],
        frame_skip=frame_skip,
        obs_width=160, obs_height=80,
        use_route=scenario.get("use_route", False),
        safety_supervisor=True,     # eval-realistic: the fail-safe is ON
        coco_perception=coco,
        sign_reader_yolo=False,
    )
    env = _make_image_state_wrapper()(base)
    return env


def run_episode(env, model, deterministic: bool, max_steps: int, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    sim_dt = float(info.get("sim_dt", 0.05))
    total_reward = 0.0
    steps = 0
    terminated = truncated = False
    last_info = info
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        last_info = info
        steps += 1
        if terminated or truncated or steps >= max_steps:
            break
    distance_m = float(last_info.get("distance", 0.0))
    sim_time_s = steps * sim_dt
    mean_speed_ms = (distance_m / sim_time_s) if sim_time_s > 0 else 0.0
    outcome = classify_outcome(last_info, terminated, truncated)
    return {
        "outcome": outcome,
        "distance_m": distance_m,
        "distance_mi": distance_m / M_PER_MILE,
        "steps": steps,
        "mean_speed_ms": mean_speed_ms,
        "mean_speed_mph": mean_speed_ms * 2.23694,
        "reward": total_reward,
        "success": bool(last_info.get("success", False)),
        "crash": bool(last_info.get("crash", False)),
        "truncated": bool(truncated),
    }


def aggregate(records: list) -> dict:
    n = len(records)
    if n == 0:
        return {}
    completed = sum(1 for r in records if r["outcome"] == "completed")
    crashed = sum(1 for r in records if r["outcome"] == "crashed")
    # disengagement = any non-completion (the policy would need a human takeover)
    disengagements = sum(1 for r in records if r["outcome"] != "completed")
    total_mi = sum(r["distance_mi"] for r in records)
    return {
        "n_episodes": n,
        "route_completion_rate": completed / n,
        "collision_rate": crashed / n,
        "disengagement_per_mile": (disengagements / total_mi) if total_mi > 0 else float("inf"),
        "disengagements": disengagements,
        "total_miles": total_mi,
        "mean_speed_mph": sum(r["mean_speed_mph"] for r in records) / n,
        "mean_ep_len": sum(r["steps"] for r in records) / n,
        "outcome_counts": {o: sum(1 for r in records if r["outcome"] == o)
                           for o in sorted({r["outcome"] for r in records})},
    }


def main():
    ap = argparse.ArgumentParser(description="Phase-1 KPI/eval harness (frozen PPO, CARLA offline)")
    ap.add_argument("--model", default="routecbc", help="checkpoint name/path (default routecbc)")
    ap.add_argument("--map", default="Town01", help="CARLA map (default Town01)")
    ap.add_argument("--episodes", type=int, default=3, help="episodes per scenario")
    ap.add_argument("--max-steps", type=int, default=800,
                    help="cap on env-steps per episode (frame_skip ticks each)")
    ap.add_argument("--frame-skip", type=int, default=4,
                    help="frame_skip (4 = training-matched + faster; 1 = view_policy demo timing)")
    ap.add_argument("--coco", action="store_true", default=False,
                    help="enable COCO vision perception (default off: faster, GT-honest)")
    ap.add_argument("--scenarios", default=None,
                    help="JSON scenario list (overrides built-in DEFAULT_SCENARIOS)")
    ap.add_argument("--deterministic", action="store_true", default=True)
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    ap.add_argument("--out", default=None, help="write JSON report to this path")
    args = ap.parse_args()

    model_path = resolve_model(args.model)
    scenarios = json.load(open(args.scenarios)) if args.scenarios else DEFAULT_SCENARIOS

    print(f"== eval_harness: model={model_path}  map={args.map}  "
          f"episodes/scenario={args.episodes}  max_steps={args.max_steps}  "
          f"frame_skip={args.frame_skip}  coco={args.coco}  deterministic={args.deterministic}")
    print(f"== {len(scenarios)} scenario(s): {[s['name'] for s in scenarios]}")
    print("== NOTE: requires CARLA free (training PPO STOPPED). Exclusive sync mode.")

    all_records = []
    per_scenario = []
    for si, sc in enumerate(scenarios):
        print(f"\n--- scenario {si+1}/{len(scenarios)}: {sc['name']} "
              f"(veh={sc['num_vehicles']} walk={sc['num_walkers']} obs={sc['num_obstacles']} route={sc.get('use_route', False)}) ---")
        env = build_env(sc, args.map, args.coco, args.frame_skip)
        model = PPO.load(model_path, env=env, device="auto")
        s_records = []
        for ep in range(args.episodes):
            t0 = time.time()
            seed = si * 1000 + ep
            rec = run_episode(env, model, args.deterministic, args.max_steps, seed)
            rec["scenario"] = sc["name"]
            rec["episode"] = ep
            s_records.append(rec)
            print(f"  ep{ep}: {rec['outcome']:12s} dist={rec['distance_m']:6.1f}m  "
                  f"speed={rec['mean_speed_mph']:4.1f}mph  steps={rec['steps']:4d}  "
                  f"reward={rec['reward']:+7.1f}  ({time.time()-t0:.0f}s)")
        agg = aggregate(s_records)
        per_scenario.append({"scenario": sc["name"], "config": sc, "aggregate": agg, "episodes": s_records})
        all_records.extend(s_records)
        print(f"  -> completion={agg['route_completion_rate']:.0%}  "
              f"collision={agg['collision_rate']:.0%}  "
              f"diseng/mi={agg['disengagement_per_mile']:.2f}  "
              f"mean_speed={agg['mean_speed_mph']:.1f}mph  "
              f"mean_ep_len={agg['mean_ep_len']:.0f}")
        try:
            env.close()
        except Exception as e:
            print(f"  (env.close warn: {e})")

    overall = aggregate(all_records)
    report = {
        "model": model_path, "map": args.map, "episodes_per_scenario": args.episodes,
        "max_steps": args.max_steps, "frame_skip": args.frame_skip, "coco": args.coco,
        "deterministic": args.deterministic, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "per_scenario": per_scenario,
        "overall": overall,
        "honest_scope": "SIM driving-competence measure only; NOT real-world validation, "
                        "NOT a cert artifact; no SAE level implied. See [[carla-l4-production-pivot]] Phase 1.",
    }

    print("\n================= OVERALL =================")
    print(f"episodes            : {overall['n_episodes']}")
    print(f"route_completion    : {overall['route_completion_rate']:.0%}")
    print(f"collision_rate      : {overall['collision_rate']:.0%}")
    print(f"disengagement/mile  : {overall['disengagement_per_mile']:.2f}  "
          f"({overall['disengagements']} diseng / {overall['total_miles']:.2f} mi)")
    print(f"mean_speed          : {overall['mean_speed_mph']:.1f} mph")
    print(f"mean_ep_len         : {overall['mean_ep_len']:.0f} steps")
    print(f"outcomes            : {overall['outcome_counts']}")
    print("(SIM measure only; no SAE level implied.)")

    out_path = args.out or os.path.join(HERE, f"eval_report_{int(time.time())}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nreport written: {out_path}")


if __name__ == "__main__":
    main()
