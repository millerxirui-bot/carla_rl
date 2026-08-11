"""CarlaRLEnv — a Gymnasium RL environment wrapping CARLA 0.9.16.

Timestep contract (the point of this file):
    * Synchronous mode  -> the client drives every tick (deterministic, reproducible).
    * fixed_delta_seconds = 0.05  -> 20 Hz physics (CARLA's recommended fixed step).
    * step() repeats the action over `frame_skip` ticks (default 4) -> 5 Hz control
      rate at 20 Hz physics. This action-repeat is the standard CARLA-RL setup and is
      what makes the timesteps "appropriate": high-rate stable physics, low-rate
      decisions, fully deterministic.

Observation: Dict {
    "camera": Box(frame_stack, H, W, 3) uint8     # front RGB, frame-stacked
    "state":  Box(4) float32                      # [speed_kmh, heading_err, lateral_offset, steer]
}
Action:      Box([-1, 0, 0], [1, 1, 1])           # (steer, throttle, brake)
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    import carla  # type: ignore
except ImportError:
    carla = None  # type: ignore

from spawn_utils import (
    SensorManager,
    destroy_actors,
    load_map,
    spawn_ego,
    spawn_vehicles,
    spawn_walkers,
)

# --- physics / control defaults (see module docstring) --------------------
FIXED_DELTA_SECONDS = 0.05   # 20 Hz physics
DEFAULT_FRAME_SKIP = 4        # -> 5 Hz control
DEFAULT_FRAME_STACK = 3

DEFAULTS = dict(
    host="localhost",
    port=2000,
    tm_port=8000,
    map_name="Town01",
    num_vehicles=20,
    num_walkers=10,
    obs_width=160,
    obs_height=80,
    fov=90.0,
    frame_skip=DEFAULT_FRAME_SKIP,
    frame_stack=DEFAULT_FRAME_STACK,
    no_rendering_mode=False,
    quality_level="Low",
    goal_distance=200.0,        # metres of forward progress == success
    max_steps=3000,             # step budget -> truncated (was 1000, saturated)
    seed=0,
    # reward weights — EXPLOIT-PROOFED against the known reward-hacking
    # patterns: parked-car, creep-then-crash, speed-crash, and circling/
    # sideways path-farming. The previous "faster is always better" linear
    # progress term + a FIXED crash penalty made "drive fast into a wall"
    # net-positive (progress farmed per step outpaced the one-time crash
    # cost) — exactly the degeneration seen at ~40k steps (ep_len 184->19,
    # ep_rew climbing toward zero). Design goal now: the per-step optimum is
    # "cruise at ~6-8 m/s, centered, no crash"; going faster than speed_cap
    # is penalized, and a crash costs MORE the faster it happens.
    k_progress=0.6,             # +0.6 per (m/s) of lane-forward speed, CAPPED at
                                # speed_cap. Capping kills the speed-crash runaway.
    k_centering=1.0,            # +1.0 max, ONLY when moving (>3 m/s) — gated so a
                                # parked/creeping car can't farm it. Raised from 0.5
                                # for stricter lane-centering; still never dominant
                                # over progress (4.8 at cruise vs 1.0 centering max).
    k_steer_jitter=0.05,
    k_time=0.01,
    k_idle=1.0,                 # smooth slow-penalty: -k_idle*(target_speed -
                                # speed) per step. DOUBLED from 0.5 for a stricter
                                # speed floor — 0 m/s = -6/step, so the car MUST
                                # move (~6+ m/s). Proportional, no cliff to dodge
                                # by creeping (creep-then-crash exploit).
    target_speed=6.0,           # m/s — both the slow-penalty threshold AND (with
                                # speed_cap) the cruise optimum: below 6 the slow-
                                # penalty applies, above 6 the fast-penalty applies,
                                # so the car is pushed to ~6 m/s (~22 km/h, a safe
                                # town speed), NOT to drive recklessly fast.
    speed_cap=6.0,              # m/s cruise ceiling = target_speed. Progress is
                                # capped here and exceeding it is penalized steeply
                                # (k_fast). Lowered from 8 per "too fast / reckless"
                                # feedback — the per-step reward now peaks at 6 m/s.
    k_fast=1.0,                 # -1.0 per (m/s) above speed_cap. Raised from 0.4 so
                                # speeding is actively COSTLY, not just "no extra
                                # reward": 8 m/s nets +2.6, 10 m/s +0.6, 12 m/s
                                # -1.4 -> reckless speed is punished, hard.
    collision_penalty=200.0,    # base crash cost, SCALED by impact speed below
                                # (k_crash_speed) so a fast crash costs more than a
                                # slow one -> the speed-crash loophole is closed
                                # even on a long clear stretch.
    k_crash_speed=25.0,         # +25 per (m/s) of speed at crash. At 8 m/s a crash
                                # costs 400; at 15 m/s, 575 — more than any progress
                                # farmable in a short episode.
    k_lane_dev=1.0,             # PROGRESSIVE lane-departure penalty: -1.0 per metre
                                # of lat_offset beyond lane_dev_free from centre. A
                                # continuous "stay between the lanes" push that turns
                                # on BEFORE the offroad cliff — minus points the
                                # moment the car drifts out of its lane, growing
                                # the further out it gets.
    lane_dev_free=0.4,          # metres from centre within which no departure
                                # penalty (tight "between the lanes" band; beyond
                                # 0.4 m it starts costing reward).
    offroad_penalty=100.0,      # DOUBLED from 50 — going off-track is costlier, per
                                # the stricter lane-keeping requirement.
    goal_reward=20.0,
)


class CarlaRLEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, **overrides: Any) -> None:
        if carla is None:
            raise ImportError(
                "carla not found — run `bash setup.sh` then activate the venv."
            )
        super().__init__()
        self.cfg = {**DEFAULTS, **overrides}
        self._rng = random.Random(self.cfg["seed"])

        # --- spaces --------------------------------------------------------
        H, W = self.cfg["obs_height"], self.cfg["obs_width"]
        self.observation_space = spaces.Dict({
            "camera": spaces.Box(
                low=0, high=255, shape=(self.cfg["frame_stack"], H, W, 3), dtype=np.uint8
            ),
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32),
        })
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # --- connection (lazy until first reset) ---------------------------
        self._client = None
        self._world = None
        self._tm = None
        self._ego = None
        self._traffic: list = []
        self._walkers: list = []
        self._sensors: SensorManager | None = None
        self._cam_buf: deque = deque(maxlen=self.cfg["frame_stack"])
        self._last_steer = 0.0
        self._step_count = 0
        self._distance = 0.0
        self._prev_loc = None

    # ------------------------------------------------------------------ #
    # connection + world config
    # ------------------------------------------------------------------ #
    def _connect(self) -> None:
        self._client = carla.Client(self.cfg["host"], self.cfg["port"])  # type: ignore[attr-defined]
        # Map loading (load_world) streams an entire town on first call and is
        # much slower than a tick — give it a generous timeout and retry, since
        # the very first load after server boot can exceed a short timeout.
        self._client.set_timeout(60.0)
        self._world = self._load_world_retries(self.cfg["map_name"], tries=4)
        # Tighten back up for per-tick calls.
        self._client.set_timeout(30.0)
        self._tm = self._client.get_trafficmanager(self.cfg["tm_port"])

    def _load_world_retries(self, name: str, tries: int = 4) -> Any:
        import time
        last_err: Exception | None = None
        for i in range(1, tries + 1):
            try:
                return load_map(self._client, name)
            except RuntimeError as e:
                last_err = e
                print(f"  [carla_env] load_world('{name}') attempt {i}/{tries} failed: {e}; retrying in 5s")
                time.sleep(5.0)
        raise RuntimeError(f"Could not load map '{name}' after {tries} tries: {last_err}")

    def _configure_world(self) -> None:
        """Apply sync mode + fixed timestep. This is the timestep configuration."""
        settings = self._world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
        settings.no_rendering_mode = self.cfg["no_rendering_mode"]
        if self.cfg["quality_level"]:
            # quality is a server launch flag; ignore here if unsupported.
            pass
        self._world.apply_settings(settings)
        self._tm.set_synchronous_mode(True)
        self._tm.set_global_distance_to_leading_vehicle(2.5)
        # 0.9.16 renames global_percentage_speed_mode -> global_percentage_speed_difference
        # (0.0 = NPCs drive at the speed limit; the old 100.0 meant "100% of limit").
        self._tm.global_percentage_speed_difference(0.0)

    def _restore_async(self) -> None:
        """Set world back to async so a crashed client doesn't hang the server.

        Must run BEFORE actors are destroyed: calling apply_settings on a world
        whose actors are mid-teardown can throw a C++ 'destroyed actor'
        runtime_error that escapes Boost.Python -> std::terminate (uncatchable).
        Catch broadly as defence-in-depth.
        """
        if self._world is None:
            return
        try:
            settings = self._world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            self._world.apply_settings(settings)
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = random.Random(seed)
            self.cfg["seed"] = seed

        if self._client is None:
            self._connect()
        self._configure_world()

        # tear down any previous episode actors
        self._cleanup_actors()

        # Spawn ego -> traffic -> walkers -> sensors. If any step fails, clean up
        # everything created so far before re-raising, so a mid-reset exception
        # can never strand live actors/sensors in the simulation (which would
        # later surface as "operate on a destroyed actor" aborts).
        try:
            # ego. A spawn point can be momentarily occupied by an NPC -> CARLA
            # raises "Spawn failed because of collision at spawn position", which
            # used to kill the whole training run (-> watchdog restart -> the
            # StopOnCrashRate false-stop). Retry a few different spawn points
            # instead of dying on the first occupied one.
            spawn_points = self._world.get_map().get_spawn_points()
            self._ego = None
            for _ in range(8):
                sp = self._rng.randint(0, len(spawn_points) - 1)
                try:
                    self._ego = spawn_ego(self._world, sp)
                    break
                except RuntimeError as e:
                    if "collision" not in str(e).lower():
                        raise  # different problem — don't mask it
                    self._ego = None
            if self._ego is None:
                raise RuntimeError(
                    "ego spawn failed: 8 random spawn points were all occupied"
                )

            # traffic
            self._traffic = spawn_vehicles(
                self._world, self._tm, self.cfg["num_vehicles"], self.cfg["tm_port"], self._rng
            )
            self._walkers = spawn_walkers(self._world, self.cfg["num_walkers"], self._rng)

            # sensors
            self._sensors = SensorManager()
            self._sensors.add_rgb_camera(
                self._world, self._ego, self.cfg["obs_width"], self.cfg["obs_height"], self.cfg["fov"]
            )
            self._sensors.add_collision(self._world, self._ego)
            self._sensors.add_lane_invasion(self._world, self._ego)
            self._sensors.add_gnss(self._world, self._ego)
            self._sensors.add_imu(self._world, self._ego)
        except Exception:
            self._cleanup_actors()
            raise

        # settle physics for a couple ticks before reading sensors
        for _ in range(2):
            self._world.tick()
        self._sensors.reset()

        # prime the camera stack with the first frame
        first = self._latest_camera_frame()
        for _ in range(self.cfg["frame_stack"]):
            self._cam_buf.append(first)

        self._last_steer = 0.0
        self._step_count = 0
        self._distance = 0.0
        self._prev_loc = self._ego.get_location()

        return self._get_obs(), self._get_info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32),
                         self.action_space.low, self.action_space.high)
        ctrl = carla.VehicleControl(  # type: ignore[attr-defined]
            steer=float(action[0]),
            throttle=float(action[1]),
            brake=float(action[2]),
        )
        self._ego.apply_control(ctrl)

        # --- the timestep engine: action-repeat across frame_skip ticks --- #
        for _ in range(self.cfg["frame_skip"]):
            self._world.tick()

        self._step_count += 1
        self._last_steer = float(action[0])

        obs = self._get_obs()
        reward, terminated, crashed = self._evaluate(action)
        truncated = self._step_count >= self.cfg["max_steps"]
        info = self._get_info()
        if crashed:
            info["crash"] = True
        if self._distance >= self.cfg["goal_distance"]:
            reward += self.cfg["goal_reward"]
            terminated = True
            info["success"] = True
        info["sim_dt"] = FIXED_DELTA_SECONDS * self.cfg["frame_skip"]
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------ #
    # observation / info
    # ------------------------------------------------------------------ #
    def _latest_camera_frame(self) -> np.ndarray:
        img = self._sensors.drain("camera")
        if img is None:
            H, W = self.cfg["obs_height"], self.cfg["obs_width"]
            return np.zeros((H, W, 3), dtype=np.uint8)
        # carla.Image raw is BGRA -> RGB
        arr = np.frombuffer(img.raw_data, dtype=np.uint8)
        arr = arr.reshape((img.height, img.width, 4))
        arr = arr[:, :, [2, 1, 0]]  # BGRA -> RGB
        return arr.astype(np.uint8, copy=True)

    def _get_obs(self) -> dict:
        frame = self._latest_camera_frame()
        self._cam_buf.append(frame)
        stacked = np.stack(list(self._cam_buf), axis=0)  # (frame_stack, H, W, 3)

        tf = self._ego.get_transform()
        vel = self._ego.get_velocity()
        forward = tf.get_forward_vector()
        speed_ms = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
        forward_speed_ms = vel.x * forward.x + vel.y * forward.y + vel.z * forward.z

        wp = self._world.get_map().get_waypoint(
            tf.location, project_to_road=True, lane_type=carla.LaneType.Driving  # type: ignore[attr-defined]
        )
        lane_tf = wp.transform
        lane_forward = lane_tf.get_forward_vector()
        # heading error between ego forward and lane forward (radians, signed)
        heading_err = math.atan2(
            forward.x * lane_forward.y - forward.y * lane_forward.x,
            forward.x * lane_forward.x + forward.y * lane_forward.y,
        )
        # signed lateral offset (metres, + = right of lane centre)
        right = carla.Vector3D(  # type: ignore[attr-defined]
            x=-forward.y, y=forward.x
        )
        delta = carla.Vector3D(  # type: ignore[attr-defined]
            x=tf.location.x - lane_tf.location.x,
            y=tf.location.y - lane_tf.location.y,
            z=0.0,
        )
        lateral = delta.x * right.x + delta.y * right.y

        state = np.array(
            [speed_ms * 3.6, heading_err, lateral, self._last_steer], dtype=np.float32
        )
        return {"camera": stacked, "state": state}

    def _get_info(self) -> dict:
        return {
            "step": self._step_count,
            "distance": self._distance,
            "fixed_delta_seconds": FIXED_DELTA_SECONDS,
            "frame_skip": self.cfg["frame_skip"],
        }

    # ------------------------------------------------------------------ #
    # reward + termination
    # ------------------------------------------------------------------ #
    def _evaluate(self, action) -> tuple[float, bool, bool]:
        """Return (reward, terminated, crashed).

        ``crashed`` is True ONLY for collision / genuine off-road termination —
        NOT for reaching the goal (which also sets terminated=True in step()).
        This lets the StopOnCrashRate callback count real crashes without
        miscounting successes.
        """
        cfg = self.cfg
        tf = self._ego.get_transform()
        vel = self._ego.get_velocity()
        cur = tf.location

        # Lane-relative geometry (used for centering AND progress). Computing
        # progress along the LANE forward (not the ego forward) is what kills
        # the circling / sideways path-farming exploit: a car driving in a
        # tight loop has ~0 net lane-forward displacement, so it cannot farm
        # distance or speed reward. A car going the wrong way is likewise
        # punished (lane-forward speed goes negative -> clamped to 0).
        wp = self._world.get_map().get_waypoint(
            cur, project_to_road=True, lane_type=carla.LaneType.Driving  # type: ignore[attr-defined]
        )
        lane_loc = wp.transform.location
        lane_forward = wp.transform.get_forward_vector()

        # distance travelled this step projected onto the lane forward (signed,
        # metres). max(>=0) so reversing / looping cannot accumulate distance.
        if self._prev_loc is not None:
            d = cur.x - self._prev_loc.x, cur.y - self._prev_loc.y
            step_dist = lane_forward.x * d[0] + lane_forward.y * d[1]
            self._distance += max(0.0, step_dist)
        self._prev_loc = carla.Location(x=cur.x, y=cur.y, z=cur.z)  # type: ignore[attr-defined]

        # centering: closer to lane centre is better
        lat_offset = math.hypot(cur.x - lane_loc.x, cur.y - lane_loc.y)
        half_lane = 2.0  # approx half-width for normalization
        centering = max(0.0, 1.0 - lat_offset / half_lane)

        steer_jitter = abs(float(action[0]) - self._last_steer)

        # speed ALONG the lane (clamped >=0). Reversing, drifting sideways, or
        # spinning all have ~0 lane-forward speed -> no progress reward AND the
        # slow-penalty applies. This is the per-step quantity every term below
        # uses, so none of them can be gamed by non-forward motion.
        lane_speed = vel.x * lane_forward.x + vel.y * lane_forward.y
        speed_ms = max(0.0, lane_speed)

        # centering only counts above 3 m/s so a stationary/creeping car can't
        # farm it (the parked-car exploit). The slow-penalty below is smooth
        # and proportional, so there's no threshold for the policy to sit just
        # above (the creep-then-crash exploit).
        moving = speed_ms > 3.0
        centering_term = cfg["k_centering"] * centering * (1.0 if moving else 0.0)
        slow_penalty = cfg["k_idle"] * max(0.0, cfg["target_speed"] - speed_ms)

        # PROGRESSIVE lane-departure penalty: once the car drifts beyond
        # lane_dev_free metres from centre, it loses reward per metre — a
        # continuous "stay between the lanes" push that turns on BEFORE the
        # offroad cliff, not just a crash at the edge.
        lane_dev_penalty = cfg["k_lane_dev"] * max(
            0.0, lat_offset - cfg["lane_dev_free"]
        )

        # CAP progress at speed_cap and penalize exceeding it. The old linear,
        # unbounded progress term + a fixed crash penalty made "drive fast into
        # a wall" net-positive (the speed-crash exploit seen at ~40k steps,
        # ep_len 184->19 while ep_rew climbed). Now the per-step reward peaks
        # at speed_cap and falls off above it: 8 m/s is optimal, not infinity.
        capped_speed = min(speed_ms, cfg["speed_cap"])
        fast_penalty = cfg["k_fast"] * max(0.0, speed_ms - cfg["speed_cap"])

        reward = (
            cfg["k_progress"] * capped_speed           # capped: motion up to cruise
            + centering_term
            - cfg["k_steer_jitter"] * steer_jitter
            - cfg["k_time"]
            - slow_penalty
            - fast_penalty
            - lane_dev_penalty
        )

        terminated = False
        crashed = False   # True ONLY for collision / genuine off-road — NOT goal

        # collision -> hard terminate. The penalty SCALES with impact speed: a
        # fast crash costs more than a slow one, so the policy can never farm
        # high-speed progress and then accept a cheap fixed crash (closes the
        # speed-crash loophole alongside the capped progress term above).
        if self._sensors.drain("collision") is not None:
            reward -= cfg["collision_penalty"] + cfg["k_crash_speed"] * speed_ms
            terminated = True
            crashed = True

        # lane invasion: only penalize/terminate when genuinely off the
        # drivable lane (centering <= 0). Crossing a lane marking while still
        # on-road (a normal lane change) is NOT a crash and incurs no penalty.
        li = self._sensors.drain("lane_invasion")
        if li is not None and centering <= 0.0:
            reward -= cfg["offroad_penalty"]
            terminated = True
            crashed = True

        return reward, terminated, crashed

    # ------------------------------------------------------------------ #
    # cleanup
    # ------------------------------------------------------------------ #
    def _cleanup_actors(self) -> None:
        if self._sensors is not None:
            self._sensors.destroy()
            self._sensors = None
        destroy_actors(self._traffic)
        destroy_actors(self._walkers)
        self._traffic.clear()
        self._walkers.clear()
        if self._ego is not None:
            try:
                self._ego.destroy()
            except RuntimeError:
                pass
            self._ego = None

    def close(self) -> None:
        # Order matters: restore async mode WHILE the world + actors are still
        # healthy, THEN destroy actors. Doing it the other way around triggers a
        # C++ "trying to operate on a destroyed actor" runtime_error inside
        # apply_settings that escapes Boost.Python -> std::terminate (uncatchable
        # from Python). Restoring first also stops the server from hanging on
        # ticks once our tick-driving client is gone.
        self._restore_async()
        self._cleanup_actors()
        self._world = None
        self._client = None
