"""Planner module of the modular autonomous-driving stack (Phase 2).

Implements the `PlannerModule` Protocol from modular_stack.py.

This is a LATTICE BASELINE planner, not Autoware-grade and not certified.
It generates a small set of fixed lateral-shift candidate trajectories over a
short time/arc horizon, scores each with a transparent heuristic (collision
with predicted agents, lane-boundary violation, forward progress, smoothness),
and picks the lowest-cost one. The intent is a verifiable, auditable planning
stage whose behaviour can be explained -- the opposite of an end-to-end RL
black box. A production stack would replace this with an MPPI / Autoware
planner that also consumes a route waypoint feed (see TODO at file end).

Conventions (from messages.py):
  - Ego frame: x = forward, y = left (right-handed, Z-up).
  - World frame: ego pose = (state.pos, state.heading); ego->world = rotate by
    state.heading then translate by state.pos.
  - PredictionResult.trajectory points are RELATIVE to ego, in ego frame, and
    are assumed here to be sampled at the planner dt (0.5 s) starting ~now.
    That timing assumption is documented per-call; a mismatched prediction cadence
    would need re-sampling upstream (the prediction module owns that).

NO carla/torch imports. Pure Python.
"""
from __future__ import annotations
import math
from typing import List, Sequence

from .messages import (
    Vec2, VehicleState, PerceptionResult, PredictionResult,
    PlannedTrajectory, TrajectoryPoint,
)


# --------------------------------------------------------------------------- #
# Geometry helpers.
# --------------------------------------------------------------------------- #

def _ego_to_world(p_ego: Vec2, state: VehicleState) -> Vec2:
    """Transform an ego-frame point to world frame using ego pose.

    ego->world = R(state.heading) * p_ego + state.pos, with R the standard 2D
    rotation matrix for the x-forward/y-left right-handed frame.
    """
    c, s = math.cos(state.heading), math.sin(state.heading)
    return Vec2(
        x=state.pos.x + p_ego.x * c - p_ego.y * s,
        y=state.pos.y + p_ego.x * s + p_ego.y * c,
    )


def _point_in_poly(px: float, py: float, poly: Sequence[Vec2]) -> bool:
    """Ray-casting point-in-polygon test. <3 vertices -> False (no constraint)."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i].x, poly[i].y
        xj, yj = poly[j].x, poly[j].y
        # does edge (j->i) straddle the horizontal ray from (px, py)?
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _shape(u: float) -> float:
    """Smoothstep lateral profile f(u) = 3u^2 - 2u^3, u in [0,1].

    f(0)=0, f(1)=1, f'(0)=f'(1)=0 -> zero lateral velocity at both ends of the
    candidate, so heading is continuous with ego at start and the candidate
    blends into a parallel path at the end. This makes candidate headings (and
    the smoothness score) well-defined.
    """
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return 3.0 * u * u - 2.0 * u * u * u


def _shape_deriv(u: float) -> float:
    """d/du of _shape: 6u - 6u^2."""
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return 6.0 * u - 6.0 * u * u


# --------------------------------------------------------------------------- #
# LatticePlanner
# --------------------------------------------------------------------------- #

class LatticePlanner:
    """Lattice baseline motion planner (candidate, not Autoware-grade).

    Generates N candidate trajectories as smooth lateral shifts over a fixed
    arc/time horizon, scores each by a transparent weighted heuristic, and
    returns the lowest-cost one. The output is a world-frame PlannedTrajectory
    suitable for the downstream controller + safety_monitor.

    Scoring terms (lower = better):
      (a) collision   : +COLLISION_W per candidate point that is within
                        COLLISION_RADIUS m of a predicted agent point at the
                        same time index. Heavy -- dominates when blocked.
      (b) lane exit   : +LANE_W per candidate point (world frame) that falls
                        outside perception.lanes.drivable_poly (if present).
      (c) progress    : -PROGRESS_W * max forward x reached (ego frame, m).
      (d) smoothness  : +SMOOTH_W * sum of |d(heading)| between consecutive
                        points.

    Speed is set globally from perception.forward_obstacle_dist:
        v = clip(dist - SAFE_DIST, 0, MAX_SPEED); floor 0 when dist < SAFE_DIST.
    All candidates share this speed (the obstacle distance is a single scalar
    from perception); per-candidate speed variation is a future refinement.
    """

    # Horizon / timing.
    HORIZON_S: float = 4.0
    DT: float = 0.5
    MAX_ARC_M: float = 20.0

    # Speed model.
    MAX_SPEED: float = 6.0       # m/s cap
    SAFE_DIST: float = 3.0       # obstacle closer than this -> v=0 (stop)

    # Collision / lane geometry.
    COLLISION_RADIUS: float = 1.5   # m, point-to-point clearance
    COLLISION_W: float = 200.0
    LANE_W: float = 150.0

    # Progress / smoothness.
    PROGRESS_W: float = 2.0
    SMOOTH_W: float = 5.0

    def __init__(self, lateral_offsets: Sequence[float] | None = None):
        """lateral_offsets: ego-frame lateral shift (m, + = left, - = right) at
        the end of the candidate arc. Default = [4, 2, 0, -2, -4] (5 candidates,
        hard-left .. hard-right). route_command = -offset/max|offset|, giving
        -1 (left) .. +1 (right) per the PlannedTrajectory contract."""
        if lateral_offsets is None:
            lateral_offsets = [4.0, 2.0, 0.0, -2.0, -4.0]
        self.lateral_offsets = tuple(float(o) for o in lateral_offsets)
        # Normaliser for route_command; >=0; straight-only -> 1 (avoid /0).
        self._lat_norm = max(abs(o) for o in self.lateral_offsets) or 1.0
        # Number of time points in the horizon (t = DT, 2*DT, ..., HORIZON_S).
        self._n_pts = max(1, int(round(self.HORIZON_S / self.DT)))

    # ----------------------- public API (Protocol) ----------------------- #

    def plan(self, state: VehicleState, perception: PerceptionResult,
             prediction: PredictionResult) -> PlannedTrajectory:
        """Plan a trajectory. Pure (no CARLA). Never raises on blocked roads --
        returns the lowest-cost candidate (which may be heavily penalised)."""
        v = self._speed_from_obstacle(perception.forward_obstacle_dist)
        times = [self.DT * (i + 1) for i in range(self._n_pts)]

        lanes = perception.lanes
        drivable_poly = lanes.drivable_poly if lanes else []

        best = None  # (cost, route_command, cand_world)
        for offset in self.lateral_offsets:
            cand_ego, cand_world, headings_ego = self._build_candidate(
                offset, v, times, state
            )
            cost = self._score(cand_ego, headings_ego, prediction)
            cost += self._lane_penalty(cand_world, drivable_poly)
            route_command = -offset / self._lat_norm  # +left -> -1 (left)
            if best is None or cost < best[0]:
                best = (cost, route_command, cand_world)

        assert best is not None  # >=1 candidate guaranteed by construction
        _, route_command, cand_world = best
        return PlannedTrajectory(
            points=cand_world,
            route_command=max(-1.0, min(1.0, route_command)),
            timestamp=state.timestamp,
        )

    # ----------------------- internals ----------------------------------- #

    def _speed_from_obstacle(self, dist: float) -> float:
        """v = clip(dist - SAFE_DIST, 0, MAX_SPEED). inf/nan -> MAX_SPEED."""
        if math.isinf(dist) or math.isnan(dist):
            return self.MAX_SPEED
        if dist < self.SAFE_DIST:
            return 0.0
        return min(self.MAX_SPEED, dist - self.SAFE_DIST)

    def _build_candidate(self, offset: float, v: float,
                         times: List[float], state: VehicleState):
        """Build one candidate trajectory in BOTH ego and world frames.

        Arc length s_i = min(v * t_i, MAX_ARC_M); u = s_i / MAX_ARC_M (clipped
        to 1). x_ego = s_i, y_ego = offset * shape(u). heading_ego =
        atan2(dy/dx, 1) where dy/dx = offset * shape'(u) / MAX_ARC_M.
        World pose via _ego_to_world.

        When v == 0 (stop), all points sit at the ego pose with speed 0 -- a
        valid 'standstill' candidate.
        """
        cand_ego: List[Vec2] = []
        cand_world: List[TrajectoryPoint] = []
        headings_ego: List[float] = []

        for t in times:
            s = min(v * t, self.MAX_ARC_M)
            u = s / self.MAX_ARC_M if self.MAX_ARC_M > 0 else 0.0
            x_ego = s
            y_ego = offset * _shape(u)
            dydx = (offset * _shape_deriv(u)) / self.MAX_ARC_M \
                if self.MAX_ARC_M > 0 else 0.0
            h_ego = math.atan2(dydx, 1.0)
            headings_ego.append(h_ego)

            p_world = _ego_to_world(Vec2(x_ego, y_ego), state)
            cand_ego.append(Vec2(x_ego, y_ego))
            cand_world.append(TrajectoryPoint(
                pos=p_world, speed=v, heading=state.heading + h_ego, time=t,
            ))
        return cand_ego, cand_world, headings_ego

    def _score(self, cand_ego: List[Vec2], headings_ego: List[float],
               prediction: PredictionResult) -> float:
        """Collision + progress + smoothness cost (lane term added separately
        in plan() because it needs world-frame candidate points)."""
        cost = 0.0

        # (a) collision vs predicted agents (ego frame, index-aligned time).
        for ap in prediction.predictions:
            traj = ap.trajectory
            if not traj:
                continue
            last = len(traj) - 1
            for i, p_ego in enumerate(cand_ego):
                ti = i if i < last else last  # clamp to last known prediction
                q = traj[ti]
                dx = p_ego.x - q.x
                dy = p_ego.y - q.y
                if dx * dx + dy * dy < self.COLLISION_RADIUS ** 2:
                    cost += self.COLLISION_W

        # (c) progress: further max forward x (ego) = lower cost.
        if cand_ego:
            max_x = max(p.x for p in cand_ego)
            cost -= self.PROGRESS_W * max_x

        # (d) smoothness: sum of |d(heading)| between consecutive points.
        for i in range(1, len(headings_ego)):
            cost += self.SMOOTH_W * abs(headings_ego[i] - headings_ego[i - 1])

        return cost

    def _lane_penalty(self, cand_world: List[TrajectoryPoint],
                      drivable_poly: List[Vec2]) -> float:
        """(b) lane-boundary violation: per point outside the drivable poly.
        drivable_poly is WORLD frame; cand_world points are world frame."""
        if not drivable_poly or len(drivable_poly) < 3:
            return 0.0
        pen = 0.0
        for tp in cand_world:
            if not _point_in_poly(tp.pos.x, tp.pos.y, drivable_poly):
                pen += self.LANE_W
        return pen


# --------------------------------------------------------------------------- #
# StubPlanner
# --------------------------------------------------------------------------- #

class StubPlanner:
    """Deterministic straight-ahead planner at a fixed 3 m/s.

    For orchestrator-level wiring tests only -- NOT a real planner. Emits a
    straight world-frame trajectory with no perception/prediction awareness."""
    SPEED: float = 3.0
    HORIZON_S: float = 4.0
    DT: float = 0.5

    def plan(self, state: VehicleState, perception: PerceptionResult,
             prediction: PredictionResult) -> PlannedTrajectory:
        n = max(1, int(round(self.HORIZON_S / self.DT)))
        pts: List[TrajectoryPoint] = []
        for i in range(n):
            t = self.DT * (i + 1)
            s = self.SPEED * t
            p_world = _ego_to_world(Vec2(s, 0.0), state)
            pts.append(TrajectoryPoint(
                pos=p_world, speed=self.SPEED,
                heading=state.heading, time=t,
            ))
        return PlannedTrajectory(
            points=pts, route_command=0.0, timestamp=state.timestamp,
        )


# --------------------------------------------------------------------------- #
# TODO (future, out of scope for this baseline):
#   * Replace the fixed-lattice + weighted-heuristic scorer with an MPPI or
#     Autoware planner that optimises a trajectory cost over a continuous
#     control space (this lattice only explores 5 lateral offsets).
#   * Wire a route waypoint feed: the contract has no route input to the
#     planner, so the lattice always drives "forward" -- it cannot follow a
#     global route or navigate junctions. route_command is traceability-only;
#     real route following needs a route waypoint list in VehicleState or a
#     new field on PerceptionResult.
#   * Per-candidate speed: forward_obstacle_dist is a single scalar; per-lane
#     or per-candidate obstacle distance would let a shift candidate keep speed
#     while the straight candidate slows.
# --------------------------------------------------------------------------- #
