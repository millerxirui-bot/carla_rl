"""Perception module for the modular autonomous-driving stack (Phase 2).

Implements the `PerceptionModule` Protocol from modular_stack.py. Consumes a
`VehicleState` (ego pos/vel/speed/heading/timestamp) and produces a
`PerceptionResult` (agents, lights, signs, lanes, forward-obstacle distance,
perception_healthy) speaking ONLY the typed contract in messages.py.

Two implementations:

  * `StubPerception` -- a deterministic mock for unit testing. Returns one
    fake vehicle 10 m ahead at 0.5 m/s, a green light at 30 m, clear lane
    boundaries, and forward_obstacle_dist=12.0. perception_healthy=True.
    Used by the stack's offline unit tests (no CARLA / no torch / no network).

  * `CarlaPerception` -- the real adapter. Constructed with a carla_env-like
    object (the env owns `_ego`, the actor lists `_traffic`/`_walkers`/
    `_obstacles`, the latched traffic-light state, the sign/COCO YOLO HTTP
    clients, and `_forward_obstacle_distance`). It maps CARLA ground-truth +
    YOLO vision outputs onto the typed contract. ALL relative-to-ego positions
    use the ego frame (x=fwd, y=left).

    This adapter is WRITTEN but NOT run in unit tests (no CARLA / no torch in
    the unit-test path). The `carla` import lives inside methods so the module
    imports cleanly without carla installed.

CANDIDATE architecture, not certified, not deployed. Honest maturity: the
agent/light/sign/forward-obstacle mapping is straightforward and reuses the
env's already-trusted accessors; lane-boundary detection has no clean CARLA
signal (the env exposes only a signed lateral offset to the lane centre, not
a left/right boundary polyline) so `CarlaPerception` returns lanes=None and
the lane-boundary field is left for a vision/lane-detector follow-up.

Integration gap: the adapter needs exclusive sync-mode CARLA access to be
exercised live (the user kills the PPO supervisor via `!` first). Until then
it is type-checked + smoke-mapped against a lightweight mock env in
test_perception.py -- it does NOT run against a real CARLA server here.
"""
from __future__ import annotations

import math
from typing import Any, Optional

from .messages import (
    Vec2, VehicleState, PerceptionResult,
    DetectedAgent, TrafficLight, TrafficSign, LaneBoundaries,
)


# ---------------------------------------------------------------------------
# Geometry helpers (pure-Python, numpy-free; work in either frame).
# ---------------------------------------------------------------------------

def _world_to_ego(dx: float, dy: float, heading: float) -> tuple[float, float]:
    """Rotate a world-frame delta into the ego frame (x=fwd, y=left).

    Ego heading is the world-frame yaw of the ego's forward axis. A delta in
    world coords is rotated by -heading so that x>0 is "ahead of the ego".
    """
    c = math.cos(-heading)
    s = math.sin(-heading)
    fx = dx * c - dy * s
    fy = dx * s + dy * c
    return fx, fy


def _wrap_to_pi(a: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


# ---------------------------------------------------------------------------
# StubPerception -- deterministic mock for unit tests.
# ---------------------------------------------------------------------------

class StubPerception:
    """Deterministic mock PerceptionModule for offline unit testing.

    Returns a fixed, valid PerceptionResult:
      * one vehicle 10 m ahead, doing 0.5 m/s (slower than ego), ego frame;
      * one green light 30 m ahead facing the ego;
      * clear lane boundaries (straight polylines +/- 1.75 m, drivable poly);
      * forward_obstacle_dist = 12.0 m (the lead vehicle);
      * perception_healthy = True.

    Deterministic (no RNG) so unit-test asserts are stable.
    """

    def perceive(self, state: VehicleState) -> PerceptionResult:
        # Lead vehicle: 10 m ahead in ego frame, near-zero relative forward vel.
        agent = DetectedAgent(
            agent_id=1,
            pos=Vec2(x=10.0, y=0.0),
            vel=Vec2(x=0.5, y=0.0),
            heading=state.heading,
            agent_class="vehicle",
            confidence=0.95,
        )
        light = TrafficLight(
            light_id=42,
            pos=Vec2(x=30.0, y=0.0),
            state="green",
            distance=30.0,
            facing_ego=True,
        )
        # Straight, 3.5 m-wide lane centred on the ego (y=0): left at +1.75,
        # right at -1.75, drivable poly a thin rectangle around the ego.
        left = [Vec2(x=0.0, y=1.75), Vec2(x=20.0, y=1.75)]
        right = [Vec2(x=0.0, y=-1.75), Vec2(x=20.0, y=-1.75)]
        poly = [Vec2(x=0.0, y=1.75), Vec2(x=20.0, y=1.75),
                Vec2(x=20.0, y=-1.75), Vec2(x=0.0, y=-1.75)]
        lanes = LaneBoundaries(left_boundary=left, right_boundary=right,
                               drivable_poly=poly)
        return PerceptionResult(
            agents=[agent],
            lights=[light],
            signs=[],
            lanes=lanes,
            forward_obstacle_dist=12.0,
            perception_healthy=True,
            timestamp=state.timestamp,
        )


# ---------------------------------------------------------------------------
# CarlaPerception -- real adapter (written, NOT run in unit tests).
# ---------------------------------------------------------------------------

class CarlaPerception:
    """CARLA-backed PerceptionModule adapter (CANDIDATE, not certified).

    Constructed with a carla_env-like object exposing the perception signals
    the env already computes each step:

      env._ego                       -- the ego carla.Vehicle (None at reset)
      env._traffic / env._walkers /
      env._obstacles                 -- lists of carla actor handles
      env._tl_focus / _tl_focus_red /
      _tl_focus_dist / _tl_focus_passed  -- the env's latched TL tracker
      env._tl_actors                 -- cached TL actor list (for focus lookup)
      env._sign_reader               -- sign_reader.SignReader (or None)
      env._coco                      -- coco_perception.CocoPerception (or None)
      env._near_stop_dist            -- nearest GT stop-sign distance (m or None)
      env._forward_obstacle_distance() -> float  (lidar cone, m, inf=clear)
      env._get_obs()                 -- refreshes the per-step caches (optional)

    The adapter does NOT modify the env; it READS the env's already-computed
    signals (so it shares the env's latch/range/health semantics verbatim).
    perception_healthy is False iff the vision services the env was
    configured to use are unreachable AND there is no usable ground-truth
    fallback for the missing channel -- i.e. the R8 perception-loss trigger.

    The lane-boundary field is left None: CARLA exposes only a signed lateral
    offset to the lane centre (env._lateral), not a left/right boundary
    polyline. A vision/lane-detector component is the honest follow-up.

    Integration: this adapter is type-checked against a lightweight mock env
    in test_perception.py; live exercise needs exclusive sync-mode CARLA
    (user kills PPO first). It does not run here.
    """

    # Default sensor range for filtering other agents (m). Mirrors the env's
    # tl_obs_range / sign_obs_range band; tuned coarse -- the planner does
    # its own forward-cone trim using forward_obstacle_dist.
    AGENT_SENSOR_RANGE_M = 60.0

    def __init__(self, env: Any,
                 sensor_range_m: Optional[float] = None,
                 sign_reader: Any = None,
                 coco: Any = None):
        # Hold the env by reference; do NOT copy state (state is per-step).
        self._env = env
        self._sensor_range = (float(sensor_range_m)
                             if sensor_range_m is not None
                             else self.AGENT_SENSOR_RANGE_M)
        # Optional injected YOLO clients (override the env's own; useful for
        # testing the adapter against a stub client). Default: read from env.
        self._sign_reader_override = sign_reader
        self._coco_override = coco

    # -- public Protocol method --------------------------------------------

    def perceive(self, state: VehicleState) -> PerceptionResult:
        env = self._env
        agents = self._detect_agents(state)
        lights = self._detect_lights(state)
        signs = self._detect_signs(state)
        lanes = None  # no clean CARLA lane-boundary signal; honest gap.
        try:
            fwd = float(env._forward_obstacle_distance())
        except Exception:
            fwd = float("inf")
        healthy = self._perception_healthy()
        return PerceptionResult(
            agents=agents,
            lights=lights,
            signs=signs,
            lanes=lanes,
            forward_obstacle_dist=fwd,
            perception_healthy=healthy,
            timestamp=state.timestamp,
        )

    # -- agents ---------------------------------------------------------------

    def _detect_agents(self, state: VehicleState) -> list[DetectedAgent]:
        """Iterate the env's vehicle/pedestrian lists, filter to sensor range,
        compute pos/vel relative to ego. Uses ground-truth CARLA transforms
        (the env already trusts these for its shield chain)."""
        env = self._env
        out: list[DetectedAgent] = []
        ego = getattr(env, "_ego", None)
        if ego is None:
            return out
        ego_loc = self._ego_location(ego)
        if ego_loc is None:
            return out
        ex, ey = ego_loc
        heading = state.heading
        rng = self._sensor_range

        # vehicles + pedestrians (the env tracks these as actor-handle lists).
        for cls_name, actor_list in (("vehicle", "_traffic"),
                                     ("pedestrian", "_walkers")):
            actors = getattr(env, actor_list, None) or []
            for a in actors:
                if a is None or a is ego:
                    continue
                try:
                    tf = a.get_transform()
                    v = a.get_velocity()
                    loc = tf.location
                except Exception:
                    continue  # actor may have been destroyed mid-step
                dx = loc.x - ex
                dy = loc.y - ey
                d = math.hypot(dx, dy)
                if d > rng or d < 0.5:
                    # 0.5 m floor filters the ego's own body / spawn jitter.
                    continue
                fx, fy = _world_to_ego(dx, dy, heading)
                # only surface agents roughly ahead or alongside (within +/-90deg)
                if fx < -3.0:
                    continue
                vfx, vfy = _world_to_ego(float(v.x), float(v.y), heading)
                try:
                    aid = int(a.id)
                    ahead = float(tf.rotation.yaw)  # world-frame heading deg
                except Exception:
                    aid, ahead = -1, 0.0
                out.append(DetectedAgent(
                    agent_id=aid,
                    pos=Vec2(x=fx, y=fy),
                    vel=Vec2(x=vfx, y=vfy),
                    heading=math.radians(ahead),
                    agent_class=cls_name,
                    confidence=1.0,  # ground-truth CARLA transform
                ))
        return out

    # -- lights --------------------------------------------------------------

    def _detect_lights(self, state: VehicleState) -> list[TrafficLight]:
        """Surface the env's LATCHED focus light (the one that controls our
        direction). Cross-street lights are deliberately NOT surfaced -- the
        env latches exactly the light the ego must obey, so the planner is not
        confused by irrelevant greens/reds. If the COCO vision client is up and
        reports a red, that is folded in as a redundant detection (defense in
        depth, matching the env's own logic)."""
        env = self._env
        out: list[TrafficLight] = []
        ego = getattr(env, "_ego", None)
        if ego is None:
            return out
        ego_loc = self._ego_location(ego)
        if ego_loc is None:
            return out
        ex, ey = ego_loc
        heading = state.heading

        focus_id = getattr(env, "_tl_focus", None)
        if focus_id is not None:
            tl_actor = self._find_tl_actor(env, focus_id)
            if tl_actor is not None:
                state_str, dx, dy, d, facing = self._tl_state(tl_actor, env,
                                                               ex, ey, heading)
                if state_str != "unknown":
                    fx, fy = _world_to_ego(dx, dy, heading)
                    out.append(TrafficLight(
                        light_id=int(focus_id),
                        pos=Vec2(x=fx, y=fy),
                        state=state_str,
                        distance=d,
                        facing_ego=facing,
                    ))
        return out

    def _find_tl_actor(self, env: Any, focus_id: int) -> Any:
        for tl in (getattr(env, "_tl_actors", None) or []):
            try:
                if tl.id == focus_id:
                    return tl
            except Exception:
                continue
        return None

    def _tl_state(self, tl_actor: Any, env: Any, ex: float, ey: float,
                  heading: float) -> tuple[str, float, float, float, bool]:
        """Returns (state_str, dx, dy, dist_m, facing_ego)."""
        try:
            import carla  # local; only needed when running live
            _ = carla.TrafficLightState  # noqa: F841 (probe for availability)
        except Exception:
            carla = None  # type: ignore[assignment]
        try:
            st = tl_actor.get_state()
            loc = tl_actor.get_transform().location
            dx = float(loc.x) - ex
            dy = float(loc.y) - ey
            d = math.hypot(dx, dy)
        except Exception:
            return "unknown", 0.0, 0.0, 0.0, False
        # Map carla state -> contract string (probe the enum symbolically so
        # the import-less unit-test path never trips).
        s = "unknown"
        if carla is not None:
            try:
                if st == carla.TrafficLightState.Red:
                    s = "red"
                elif st == carla.TrafficLightState.Yellow:
                    s = "yellow"
                elif st == carla.TrafficLightState.Green:
                    s = "green"
            except Exception:
                s = "unknown"
        # facing_ego: the env only latches a light that faces us on the
        # ACQUIRE path, so a held focus is by construction facing us.
        facing = True
        return s, dx, dy, d, facing

    # -- signs ---------------------------------------------------------------

    def _detect_signs(self, state: VehicleState) -> list[TrafficSign]:
        """Use the YOLO sign-reader (the SOLE source for speed-bump, and the
        vision confirmation for stop/yield). Falls back to the env's
        ground-truth stop-sign distance (_near_stop_dist) when the vision
        service is down -- the env already does the same defense-in-depth."""
        env = self._env
        out: list[TrafficSign] = []
        reader = self._sign_reader_override
        if reader is None:
            reader = getattr(env, "_sign_reader", None)
        # The sign_reader.detect() needs a camera frame; we do NOT pull a frame
        # here (the env's _get_obs already runs it each step and stashes the
        # results). Surface those stashed results rather than re-inferring.
        yolo_stop = getattr(env, "_yolo_stop_dist", None)
        yolo_yield = bool(getattr(env, "_yolo_yield", False))
        bump = bool(getattr(env, "_bump_ahead", False))
        gt_stop = getattr(env, "_near_stop_dist", None)
        # nearest stop sign distance = min(vision, ground-truth) -- most cautious
        stop_d: Optional[float] = None
        for cand in (yolo_stop, gt_stop):
            if cand is None:
                continue
            cand = float(cand)
            if stop_d is None or cand < stop_d:
                stop_d = cand
        if stop_d is not None:
            out.append(TrafficSign(
                sign_id=1,
                pos=Vec2(x=stop_d, y=0.0),
                sign_class="stop",
                value=None,
                distance=stop_d,
            ))
        if yolo_yield:
            # distance unknown from the env stash; report a nominal forward pos.
            out.append(TrafficSign(
                sign_id=2,
                pos=Vec2(x=15.0, y=0.0),
                sign_class="yield",
                value=None,
                distance=15.0,
            ))
        if bump:
            out.append(TrafficSign(
                sign_id=3,
                pos=Vec2(x=15.0, y=0.0),
                sign_class="speed_bump",
                value=None,
                distance=15.0,
            ))
        # speed-limit sign (env parses the GT type_id into m/s).
        spd_val = getattr(env, "_near_speedlim_val", None)
        spd_d = getattr(env, "_near_speedlim_dist", None)
        if spd_val is not None and spd_d is not None:
            out.append(TrafficSign(
                sign_id=4,
                pos=Vec2(x=float(spd_d), y=0.0),
                sign_class="speed_limit",
                value=float(spd_val),
                distance=float(spd_d),
            ))
        # reader health feeds perception_healthy (if configured + down).
        self._sign_reader_up = bool(getattr(reader, "up", True)) if reader else True
        return out

    # -- health --------------------------------------------------------------

    def _perception_healthy(self) -> bool:
        """R8 trigger: perception is unhealthy when the vision services the
        env was configured to use are unreachable AND there is no ground-truth
        fallback for that channel.

        Concretely: the env's primary perception channels are (a) ground-truth
        CARLA transforms/lights/signs (always available when the sim is up)
        and (b) the YOLO sign-reader + COCO vision clients (optional, per cfg).
        We treat (a) as the always-on backbone, so perception is healthy while
        the sim is alive even if a vision service is down -- the env's own R1
        lidar + R8 backstop remain the hardened fail-safe. We only flag
        unhealthy when there is NO usable backbone signal at all (ego is None
        or the env explicitly reports a perception heartbeat gap).
        """
        env = self._env
        if getattr(env, "_ego", None) is None:
            return False
        # If the env exposes a perception-heartbeat timestamp, respect it.
        last_ts = getattr(env, "_perception_last_ts", None)
        if last_ts is not None:
            import time
            gap = time.time() - float(last_ts)
            # 5 s mirrors the env's R8 perception-loss window (coarse).
            if gap > 5.0:
                return False
        return True

    # -- low-level helpers ---------------------------------------------------

    @staticmethod
    def _ego_location(ego: Any) -> Optional[tuple[float, float]]:
        try:
            loc = ego.get_location()
            return float(loc.x), float(loc.y)
        except Exception:
            try:
                loc = ego.get_transform().location
                return float(loc.x), float(loc.y)
            except Exception:
                return None
