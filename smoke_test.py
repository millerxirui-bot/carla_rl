"""End-to-end smoke test for the CARLA RL environment.

Verifies the full stack: server reachable, env builds in sync mode at the
configured timesteps, sensors fire, reward computes, and a frame renders to disk.

Run after starting the server:
    bash run_server.sh          # in another terminal
    uv run --python .venv/bin/python python smoke_test.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

from carla_env import FIXED_DELTA_SECONDS, DEFAULT_FRAME_SKIP, CarlaRLEnv


def main() -> int:
    env = CarlaRLEnv(map_name="Town01", num_vehicles=15, num_walkers=5, frame_skip=4)
    print(f"== action_space:   {env.action_space}")
    print(f"== observation keys: {list(env.observation_space.spaces)}")
    print(f"== timesteps: fixed_delta={FIXED_DELTA_SECONDS}s (20Hz physics), "
          f"frame_skip={DEFAULT_FRAME_SKIP} -> 5Hz control")

    obs, info = env.reset(seed=0)
    print(f"== reset ok. obs camera shape={obs['camera'].shape}, state={obs['state']}")

    rng = np.random.default_rng(0)
    total_reward = 0.0
    saved_frame = False
    episodes = 1

    for step in range(1, 201):
        action = rng.uniform(-1, 1, size=3).astype(np.float32)
        # mostly drive forward with light random steering
        action[1] = float(rng.uniform(0.3, 0.8))  # throttle
        action[2] = 0.0  # no brake
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if not saved_frame:
            frame_path = "frame_0.png"
            _save_png(obs["camera"][-1], frame_path)
            print(f"== saved {frame_path} ({obs['camera'].shape[-2]}x{obs['camera'].shape[-1]})")
            saved_frame = True

        if step % 20 == 0:
            print(f"  step {step:3d}  reward={reward:+.2f}  total={total_reward:+.1f}  "
                  f"speed_kmh={obs['state'][0]:.1f}  dist={info.get('distance', 0):.1f}m  "
                  f"sim_dt={info.get('sim_dt')}s")

        if terminated or truncated:
            print(f"== episode {episodes} ended at step {step}: "
                  f"terminated={terminated} truncated={truncated} success={info.get('success', False)}")
            if step >= 200:
                break
            # auto-reset so the run reaches the full 200-step budget even when
            # a random policy crashes early (normal RL behaviour).
            episodes += 1
            obs, info = env.reset(seed=episodes)
            print(f"== reset (episode {episodes}) -> continuing to step 200")

    print(f"== done. {step} steps across {episodes} episode(s). "
          f"cumulative reward={total_reward:+.2f}")
    env.close()
    return 0


def _save_png(arr: np.ndarray, path: str) -> None:
    """Save an HxWx3 RGB uint8 array to PNG via OpenCV (a hard dependency)."""
    import cv2  # opencv-python-headless
    bgr = arr[:, :, [2, 1, 0]]  # RGB -> BGR for OpenCV
    ok = cv2.imwrite(path, bgr)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed for {path}")


if __name__ == "__main__":
    sys.exit(main())
