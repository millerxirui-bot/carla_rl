"""Unit tests for the modular planner (Phase 2).

Pure-Python, no CARLA/torch/pytest deps -> runs offline.
Builds PerceptionResult + PredictionResult manually and asserts on the
PlannedTrajectory returned by LatticePlanner.plan().

Run:  .venv/bin/python -m modular.test_planner
"""
import sys

from .messages import (
    Vec2, VehicleState, PerceptionResult, PredictionResult,
    AgentPrediction, PlannedTrajectory,
)
from .planner import LatticePlanner, StubPlanner


def _assert(cond, msg):
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def _ego_state() -> VehicleState:
    """Ego at world origin, heading along +x (identity ego<->world rotation)."""
    return VehicleState(pos=Vec2(0.0, 0.0), vel=Vec2(0.0, 0.0),
                        speed=0.0, heading=0.0, timestamp=1.0)


def _stationary_agent_prediction(agent_id: int, x: float, y: float,
                                 n: int = 8) -> AgentPrediction:
    """A predicted agent that stays at ego-frame (x, y) for n time steps
    (sampled at the planner dt=0.5s). Models a parked or slow obstacle."""
    return AgentPrediction(
        agent_id=agent_id,
        trajectory=[Vec2(x, y) for _ in range(n)],
        confidence=1.0,
    )


# --------------------------------------------------------------------------- #

def test_clearroad_picks_straight_maxspeed():
    """(1) Clear road, no agents, no lanes -> straight candidate, route_command
    ~= 0, speed = MAX_SPEED (obstacle dist = inf)."""
    plan = LatticePlanner()
    state = _ego_state()
    perc = PerceptionResult(forward_obstacle_dist=float("inf"),
                            perception_healthy=True, timestamp=1.0)
    pred = PredictionResult(timestamp=1.0)

    traj = plan.plan(state, perc, pred)

    _assert(isinstance(traj, PlannedTrajectory), "did not return PlannedTrajectory")
    _assert(len(traj.points) == 8, f"expected 8 points over 4s/dt=0.5, got {len(traj.points)}")
    # straight candidate has route_command exactly 0.
    _assert(abs(traj.route_command) < 1e-9,
            f"clear road should pick straight (rc=0), got {traj.route_command}")
    # speed capped at MAX_SPEED = 6 m/s on every point.
    for tp in traj.points:
        _assert(abs(tp.speed - 6.0) < 1e-9,
                f"clear road -> max speed 6 m/s, got {tp.speed}")
    # straight candidate stays on y=0 in world (heading=0 -> ego==world).
    for tp in traj.points:
        _assert(abs(tp.pos.y) < 1e-9,
                f"straight candidate should stay y=0, got {tp.pos.y}")
    print("PASS test_clearroad_picks_straight_maxspeed")


def test_blocked_straight_picks_shift():
    """(2) An agent predicted stationary straight ahead at 10 m -> planner must
    pick a left OR right shift candidate (route_command != 0), since the
    straight candidate collides and the gentle shifts don't clear 1.5 m, while
    the hard-left/right (offset 4 m) do clear it."""
    plan = LatticePlanner()
    state = _ego_state()
    perc = PerceptionResult(
        agents=[],  # agents list not used by planner; prediction carries them
        forward_obstacle_dist=10.0,  # agent in path at 10 m
        perception_healthy=True, timestamp=1.0,
    )
    pred = PredictionResult(
        predictions=[_stationary_agent_prediction(1, x=10.0, y=0.0)],
        timestamp=1.0,
    )

    traj = plan.plan(state, perc, pred)

    _assert(len(traj.points) == 8, f"expected 8 points, got {len(traj.points)}")
    _assert(abs(traj.route_command) > 1e-6,
            f"blocked straight should pick a lateral shift (rc != 0), got {traj.route_command}")
    # route_command must be in [-1, 1].
    _assert(-1.0 - 1e-9 <= traj.route_command <= 1.0 + 1e-9,
            f"route_command out of [-1,1]: {traj.route_command}")
    # The chosen trajectory must NOT come within COLLISION_RADIUS of (10, 0) at
    # any time index (it picked the clearing candidate). Check in world frame
    # (ego==world here since heading=0).
    for tp in traj.points:
        d2 = (tp.pos.x - 10.0) ** 2 + tp.pos.y ** 2
        # the hard-shift candidates clear >=1.5 m; verify the winner does too.
        _assert(d2 >= 1.5 ** 2 - 1e-6,
                f"chosen trajectory collides with agent: pt {tp.pos} dist {d2**0.5:.3f}")
    print(f"PASS test_blocked_straight_picks_shift (route_command={traj.route_command:.2f})")


def test_all_candidates_blocked_still_returns_trajectory():
    """(3) All candidate lateral offsets blocked by predicted agents -> planner
    still returns a valid trajectory (lowest-cost), does not crash or return
    empty. The winner is heavily penalised but that's fine -- the safety_monitor
    / controller downstream handle a slow/stopped plan."""
    plan = LatticePlanner()
    state = _ego_state()
    perc = PerceptionResult(
        forward_obstacle_dist=10.0,
        perception_healthy=True, timestamp=1.0,
    )
    # Block each candidate's mid-arc lateral position. With offset L and
    # MAX_ARC=20, the mid-arc (x=10) lateral is L * shape(0.5) = L*0.5. Place a
    # stationary predicted agent at (10, L*0.5) for each of the 5 offsets
    # [4, 2, 0, -2, -4] -> y in [2, 1, 0, -1, -2]. Each agent sits exactly on
    # its matching candidate's midpoint -> collision on every candidate.
    offsets = [4.0, 2.0, 0.0, -2.0, -4.0]
    preds = [
        _stationary_agent_prediction(i, x=10.0, y=0.5 * L)
        for i, L in enumerate(offsets)
    ]
    pred = PredictionResult(predictions=preds, timestamp=1.0)

    traj = plan.plan(state, perc, pred)

    _assert(isinstance(traj, PlannedTrajectory), "did not return PlannedTrajectory")
    _assert(len(traj.points) == 8,
            f"blocked-all should still return 8 points, got {len(traj.points)}")
    _assert(-1.0 - 1e-9 <= traj.route_command <= 1.0 + 1e-9,
            f"route_command out of range: {traj.route_command}")
    # every point must carry a finite speed (the planner never crashes; speed
    # is the obstacle-derived scalar, here min(6, 10-3)=6).
    for tp in traj.points:
        _assert(tp.speed == tp.speed and tp.speed >= 0.0,  # NaN check + non-negative
                f"bad speed on blocked-all winner: {tp.speed}")
    print(f"PASS test_all_candidates_blocked_still_returns_trajectory "
          f"(rc={traj.route_command:.2f}, n={len(traj.points)})")


def test_stubplanner_straight_ahead():
    """Bonus: StubPlanner emits a deterministic straight-ahead trajectory at
    3 m/s, route_command=0, used by orchestrator wiring tests."""
    sp = StubPlanner()
    state = _ego_state()
    traj = sp.plan(state, PerceptionResult(), PredictionResult())

    _assert(len(traj.points) == 8, f"stub expected 8 points, got {len(traj.points)}")
    _assert(abs(traj.route_command) < 1e-9, "stub route_command should be 0")
    for i, tp in enumerate(traj.points):
        _assert(abs(tp.speed - 3.0) < 1e-9, f"stub speed should be 3 m/s, got {tp.speed}")
        _assert(abs(tp.pos.y) < 1e-9, f"stub should stay y=0, got {tp.pos.y}")
        _assert(abs(tp.time - 0.5 * (i + 1)) < 1e-9, "stub time grid wrong")
    print("PASS test_stubplanner_straight_ahead")


def main():
    test_clearroad_picks_straight_maxspeed()
    test_blocked_straight_picks_shift()
    test_all_candidates_blocked_still_returns_trajectory()
    test_stubplanner_straight_ahead()
    print("ALL PLANNER TESTS PASSED")


if __name__ == "__main__":
    main()
