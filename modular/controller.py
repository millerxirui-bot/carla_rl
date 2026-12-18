"""Controller module of the modular autonomous-driving stack (Phase 2).

Consumes ``VehicleState`` (ego pos/vel/speed/heading) + ``PlannedTrajectory``
(world-frame waypoints with per-point target speed) and produces a
``ControlCommand`` (steer -1..1, throttle 0..1, brake 0..1, source, timestamp).

This is the CANDIDATE controller baseline:
  - ``PurePursuitController`` -- geometric pure-pursuit steering + PID speed
    control. Pure Python + numpy; no carla/torch deps -> unit-testable in
    isolation. Mirrors the in-env pure-pursuit seed (carla_env.py
    ``_route_follow_shield`` ~line 2457) and the expert_driver.py reference
    (np+math, no carla). NOT tuned on real vehicle dynamics -- the gains are
    sane defaults that hold the car on a planned path; per-vehicle tuning is a
    Phase 5 task.
  - ``MPCController`` -- STUB. Raises ``NotImplementedError`` on ``control()``.
    Slots the interface so a future model-predictive controller over a bicycle
    model can drop in without touching the orchestrator. See the TODO docstring.
  - ``StubController`` -- deterministic (straight steer, 0.4 throttle) for
    orchestrator-level wiring tests.

Frame convention (matches messages.py): world frame X-forward / Y-left,
right-handed Z-up. The ego frame is the same orientation rotated by
``state.heading``. A target to the LEFT of the nose (positive y in ego frame)
produces a LEFT (positive) steer; a target to the RIGHT (negative y) produces a
RIGHT (negative) steer -- matching the ``ControlCommand.steer`` contract
(-1..1 left..right).

Run the tests: ``.venv/bin/python -m modular.test_controller``
"""
from __future__ import annotations
import math
from typing import List

import numpy as np

from .messages import (
    Vec2, VehicleState, PlannedTrajectory, TrajectoryPoint, ControlCommand,
)


def _clamp(v: float, lo: float, hi: float) -> float:
    """Clamp v to [lo, hi]."""
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _world_to_ego(p_world: Vec2, state: VehicleState) -> tuple[float, float]:
    """Transform a world-frame point into the ego frame (x=fwd, y=left).

    The ego frame is the world frame rotated by ``-state.heading`` and translated
    by ``-state.pos``. With X-forward / Y-left world convention and heading
    measured CCW from +X, the standard 2D rotation into the ego frame is:

        dx = p.x - ego.x ; dy = p.y - ego.y
        x_e =  cos(h)*dx + sin(h)*dy    # forward
        y_e = -sin(h)*dx + cos(h)*dy    # left

    so a target ahead-and-left of the nose has y_e > 0 -> steer left (+),
    matching ControlCommand.steer (-1..1 left..right).
    """
    dx = p_world.x - state.pos.x
    dy = p_world.y - state.pos.y
    h = state.heading
    c, s = math.cos(h), math.sin(h)
    x_e = c * dx + s * dy
    y_e = -s * dx + c * dy
    return x_e, y_e


class PurePursuitController:
    """Geometric pure-pursuit steering + PID speed control.

    CANDIDATE baseline -- not tuned on real vehicle dynamics.

    STEER (pure pursuit): pick the first trajectory point beyond a lookahead
    distance ``L_d`` from the ego origin. ``L_d`` scales with ego speed so we
    look further ahead when fast (``L_d = L_base + k_la * speed``). Transform the
    chosen point into the ego frame; the pure-pursuit curvature is

        kappa = 2 * y_target / (L_d^2 + x_target^2)      # degenerate-safe form

    (``L_d^2`` alone is the textbook form when the target sits at distance
    ``L_d``; using ``L_d^2 + x_target^2`` keeps kappa finite when the chosen
    point is closer than ``L_d``.) Steer is ``clamp(kappa * k_steer, -1, 1)``.

    SPEED (PID): error = trajectory target speed - ego speed. Positive error
    -> throttle ``kp * error`` (capped 0..1) + a small ``throttle_floor`` so the
    car creeps (CARLA needs throttle to roll from standstill). Negative error
    -> brake ``kb * |error|`` (capped 0..1). Throttle and brake are mutually
    exclusive: brake > 0 forces throttle = 0.

    Args (all tunable, sane defaults -- Phase 5 tunes on real vehicle dyn):
        k_steer:        steer gain on curvature (default 1.0).
        L_base:         base lookahead distance, m (default 2.0).
        k_la:           speed-scaling of lookahead, s (default 0.5 -> +0.5 m
                        per 1 m/s of speed).
        L_min:          minimum lookahead distance, m (default 1.0).
        L_max:          maximum lookahead distance, m (default 12.0).
        kp:             proportional throttle gain (default 0.5).
        kb:             proportional brake gain (default 0.5).
        throttle_floor: minimum throttle when accelerating, so the car creeps
                        (default 0.08).
        brake_deadband: |error| below this -> no brake, no throttle creep
                        (default 0.05 m/s), avoids jitter at matched speed.
    """

    def __init__(
        self,
        k_steer: float = 1.0,
        L_base: float = 2.0,
        k_la: float = 0.5,
        L_min: float = 1.0,
        L_max: float = 12.0,
        kp: float = 0.5,
        kb: float = 0.5,
        throttle_floor: float = 0.08,
        brake_deadband: float = 0.05,
    ) -> None:
        self.k_steer = k_steer
        self.L_base = L_base
        self.k_la = k_la
        self.L_min = L_min
        self.L_max = L_max
        self.kp = kp
        self.kb = kb
        self.throttle_floor = throttle_floor
        self.brake_deadband = brake_deadband

    def _lookahead(self, speed: float) -> float:
        """Speed-scaled lookahead distance, clamped to [L_min, L_max]."""
        return _clamp(self.L_base + self.k_la * max(0.0, speed), self.L_min, self.L_max)

    def _pick_target(
        self, trajectory: List[TrajectoryPoint], state: VehicleState,
    ) -> tuple[TrajectoryPoint, float, float]:
        """Pick the pure-pursuit target point.

        Returns (target_point, x_e, y_e) -- the first trajectory point whose ego-
        frame forward distance ``x_e`` is >= ``L_d``. If no point reaches ``L_d``
        (short/ended trajectory), fall back to the FURTHEST point so the car still
        tracks the last commanded heading instead of going limp. If the trajectory
        is empty, returns (None, 0.0, 0.0) and the caller parks the car.
        """
        if not trajectory:
            return None, 0.0, 0.0
        L_d = self._lookahead(state.speed)
        # Search from the front; the trajectory is assumed ordered along the path
        # (planner contract). The first point whose forward distance >= L_d is
        # the pure-pursuit target.
        target = None
        tx = ty = 0.0
        for pt in trajectory:
            x_e, y_e = _world_to_ego(pt.pos, state)
            if x_e >= L_d:
                target, tx, ty = pt, x_e, y_e
                break
        if target is None:
            # Fall back to the furthest point (ego-frame forward max). Still
            # pure-pursuits the end-of-path heading instead of going dead.
            best = trajectory[0]
            bx = by = 0.0
            best_x = -math.inf
            for pt in trajectory:
                x_e, y_e = _world_to_ego(pt.pos, state)
                if x_e > best_x:
                    best_x, best, bx, by = x_e, pt, x_e, y_e
            target, tx, ty = best, bx, by
        return target, tx, ty

    def control(self, state: VehicleState, trajectory: PlannedTrajectory) -> ControlCommand:
        ts = state.timestamp
        pts = trajectory.points
        target, x_e, y_e = self._pick_target(pts, state)

        # --- STEER: pure-pursuit curvature -> steer ---------------------------
        if target is None:
            # No trajectory: hold straight + park (brake). This is the planner-
            # gave-nothing path; the safety_monitor may also veto if perception
            # is unhealthy, but here we at least don't drive blind.
            steer = 0.0
            return ControlCommand(
                steer=0.0, throttle=0.0, brake=1.0, source="modular", timestamp=ts,
            )
        L_d = self._lookahead(state.speed)
        # Degenerate-safe denominator: L_d^2 alone blows up kappa when the
        # target is closer than L_d (short look-ahead at low speed); include
        # x_e^2 so kappa -> 0 as the target comes abeam the nose. Guard against
        # a zero denominator (target exactly at the ego origin).
        denom = L_d * L_d + x_e * x_e
        if denom < 1e-6:
            kappa = 0.0
        else:
            kappa = 2.0 * y_e / denom
        steer = _clamp(kappa * self.k_steer, -1.0, 1.0)

        # --- SPEED: PID on (target_speed - ego_speed) -------------------------
        target_speed = float(target.speed)
        err = target_speed - state.speed
        throttle = 0.0
        brake = 0.0
        if err > self.brake_deadband:
            # accelerate: proportional throttle + a small floor so CARLA rolls
            throttle = _clamp(self.kp * err + self.throttle_floor, 0.0, 1.0)
            brake = 0.0
        elif err < -self.brake_deadband:
            # decelerate: proportional brake, throttle off
            brake = _clamp(self.kb * (-err), 0.0, 1.0)
            throttle = 0.0
        else:
            # matched speed: creep (CARLA needs throttle to hold speed against
            # drag) -- a small floor keeps rolling but doesn't accelerate.
            throttle = self.throttle_floor
            brake = 0.0

        return ControlCommand(
            steer=steer, throttle=throttle, brake=brake,
            source="modular", timestamp=ts,
        )


class MPCController:
    """STUB -- model-predictive controller over a bicycle model.

    TODO (Phase 5+): implement MPC that solves a finite-horizon optimal-control
    problem over a bicycle (kinematic) vehicle model, minimising a cost combining
    trajectory-tracking error (lateral + heading + speed) and actuation effort
    (steer/throttle/brane rates), subject to vehicle-dynamics + actuator-limit
    constraints. The solver should output a sequence of (steer, throttle, brake)
    and apply the first. A warm-start across cycles cuts solver cost. This slots
    into the orchestrator unchanged because the interface is the same
    ``control(state, trajectory) -> ControlCommand``.

    Until implemented, ``control()`` raises ``NotImplementedError`` so it can
    never be silently selected by the orchestrator. CANDIDATE architecture -- not
    certified, not tuned on real vehicle dynamics.
    """

    def control(self, state: VehicleState, trajectory: PlannedTrajectory) -> ControlCommand:
        raise NotImplementedError(
            "MPCController is a STUB -- not implemented. Use PurePursuitController "
            "for the candidate baseline; MPC is a Phase 5+ task (bicycle-model "
            "finite-horizon optimal control)."
        )


class StubController:
    """Deterministic stub for orchestrator-level wiring tests.

    Always returns straight steer, 0.4 throttle, 0 brake -- enough to confirm
    the orchestrator wires the controller in and forwards its output. NOT a
    driving controller; use ``PurePursuitController`` for any real tracking.
    """

    def control(self, state: VehicleState, trajectory: PlannedTrajectory) -> ControlCommand:
        return ControlCommand(
            steer=0.0, throttle=0.4, brake=0.0,
            source="modular", timestamp=state.timestamp,
        )
