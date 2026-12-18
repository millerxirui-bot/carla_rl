"""Unit tests for the prediction module (Phase 2).

Pure-Python, no CARLA/torch/pytest deps -> runs offline. Builds a
PerceptionResult + DetectedAgent objects by hand and asserts:

  1. constant-velocity math: an agent at pos=(10,0) vel=(1,0) yields
     trajectory[0] ~= (10.5, 0) and trajectory[1] ~= (11, 0) for the default
     horizon=3.0s, dt=0.5s (so times = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]).
  2. drop-behind: an agent at pos.x = -5 (< -2 m) is dropped from the result.
  3. pedestrian lower confidence: a pedestrian agent gets 0.7 vs a vehicle's
     1.0.
  4. boundary: an agent exactly at the drop threshold (pos.x = -2) is kept.
  5. LearnedPredictionStub raises NotImplementedError (cannot be used yet).
  6. empty perception -> empty predictions (no crash).

Run:  .venv/bin/python -m modular.test_prediction
"""
import sys

from .messages import (
    Vec2, VehicleState, PerceptionResult, DetectedAgent, AgentPrediction,
)
from .prediction import (
    KinematicPrediction, LearnedPredictionStub,
    _DROP_BEHIND_X,
)


def _assert(cond, msg):
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def _approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


def _ego_state(ts=0.0):
    # Ego state itself is not used by KinematicPrediction (agents are already
    # relative to ego), but it is part of the Protocol signature.
    return VehicleState(pos=Vec2(0, 0), vel=Vec2(3, 0), speed=3.0,
                        heading=0.0, timestamp=ts)


def test_constant_velocity_extrapolation():
    pred = KinematicPrediction()  # horizon=3.0, dt=0.5 -> 6 points
    agent = DetectedAgent(agent_id=42, pos=Vec2(10, 0), vel=Vec2(1, 0),
                          agent_class="vehicle", confidence=1.0)
    per = PerceptionResult(agents=[agent], timestamp=1.0)
    res = pred.predict(_ego_state(ts=1.0), per)

    _assert(len(res.predictions) == 1, "expected exactly 1 prediction")
    p = res.predictions[0]
    _assert(isinstance(p, AgentPrediction), "prediction wrong type")
    _assert(p.agent_id == 42, f"agent_id mismatch: {p.agent_id}")
    _assert(len(p.trajectory) == 6, f"expected 6 future pts, got {len(p.trajectory)}")
    # times are [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] -> x = 10 + 1*t
    _assert(_approx(p.trajectory[0].x, 10.5), f"traj[0].x should be 10.5, got {p.trajectory[0].x}")
    _assert(_approx(p.trajectory[0].y, 0.0), f"traj[0].y should be 0.0, got {p.trajectory[0].y}")
    _assert(_approx(p.trajectory[1].x, 11.0), f"traj[1].x should be 11.0, got {p.trajectory[1].x}")
    # last point at t=3.0 -> x = 13.0
    _assert(_approx(p.trajectory[-1].x, 13.0), f"traj[-1].x should be 13.0, got {p.trajectory[-1].x}")
    _assert(_approx(p.confidence, 1.0), f"vehicle confidence should be 1.0, got {p.confidence}")
    _assert(_approx(res.timestamp, 1.0), "result timestamp should mirror perception")
    print("PASS test_constant_velocity_extrapolation")


def test_2d_velocity():
    # Lateral component too: pos=(5,2) vel=(2,-1) at t=0.5 -> (6, 1.5)
    pred = KinematicPrediction()
    agent = DetectedAgent(agent_id=7, pos=Vec2(5, 2), vel=Vec2(2, -1),
                          agent_class="vehicle")
    res = pred.predict(_ego_state(), PerceptionResult(agents=[agent]))
    p = res.predictions[0]
    _assert(_approx(p.trajectory[0].x, 6.0) and _approx(p.trajectory[0].y, 1.5),
            f"2D traj[0] should be (6.0, 1.5), got ({p.trajectory[0].x},{p.trajectory[0].y})")
    print("PASS test_2d_velocity")


def test_drop_behind_agent():
    pred = KinematicPrediction()
    ahead = DetectedAgent(agent_id=1, pos=Vec2(10, 0), vel=Vec2(1, 0))
    behind = DetectedAgent(agent_id=2, pos=Vec2(-5, 0), vel=Vec2(0, 0))
    res = pred.predict(_ego_state(), PerceptionResult(agents=[ahead, behind]))
    ids = [p.agent_id for p in res.predictions]
    _assert(1 in ids and 2 not in ids,
            f"behind agent should be dropped, got ids={ids}")
    print("PASS test_drop_behind_agent")


def test_drop_threshold_boundary():
    # Agent exactly at the threshold pos.x = _DROP_BEHIND_X is KEPT (>= test).
    pred = KinematicPrediction()
    edge = DetectedAgent(agent_id=99, pos=Vec2(_DROP_BEHIND_X, 0),
                          vel=Vec2(0, 0))
    res = pred.predict(_ego_state(), PerceptionResult(agents=[edge]))
    _assert(len(res.predictions) == 1 and res.predictions[0].agent_id == 99,
            f"agent at threshold x={_DROP_BEHIND_X} should be kept, got {[p.agent_id for p in res.predictions]}")
    # Just past the threshold is dropped.
    past = DetectedAgent(agent_id=100, pos=Vec2(_DROP_BEHIND_X - 0.01, 0),
                         vel=Vec2(0, 0))
    res2 = pred.predict(_ego_state(), PerceptionResult(agents=[past]))
    _assert(len(res2.predictions) == 0,
            "agent just behind threshold should be dropped")
    print("PASS test_drop_threshold_boundary")


def test_pedestrian_lower_confidence():
    pred = KinematicPrediction()
    veh = DetectedAgent(agent_id=1, pos=Vec2(10, 0), vel=Vec2(1, 0),
                        agent_class="vehicle")
    ped = DetectedAgent(agent_id=2, pos=Vec2(8, 2), vel=Vec2(0, -1),
                        agent_class="pedestrian")
    cyc = DetectedAgent(agent_id=3, pos=Vec2(12, -1), vel=Vec2(2, 0),
                        agent_class="cyclist")
    res = pred.predict(_ego_state(), PerceptionResult(agents=[veh, ped, cyc]))
    by_id = {p.agent_id: p for p in res.predictions}
    _assert(_approx(by_id[1].confidence, 1.0), f"vehicle conf should be 1.0, got {by_id[1].confidence}")
    _assert(_approx(by_id[2].confidence, 0.7), f"pedestrian conf should be 0.7, got {by_id[2].confidence}")
    _assert(_approx(by_id[3].confidence, 0.85), f"cyclist conf should be 0.85, got {by_id[3].confidence}")
    # Pedestrian lower than vehicle, specifically.
    _assert(by_id[2].confidence < by_id[1].confidence,
            "pedestrian confidence must be lower than vehicle")
    print("PASS test_pedestrian_lower_confidence")


def test_empty_perception():
    pred = KinematicPrediction()
    res = pred.predict(_ego_state(), PerceptionResult(agents=[]))
    _assert(res.predictions == [], "empty perception should yield empty predictions")
    print("PASS test_empty_perception")


def test_custom_horizon():
    pred = KinematicPrediction(horizon_s=2.0, dt_s=1.0)  # times = [1.0, 2.0]
    agent = DetectedAgent(agent_id=1, pos=Vec2(0, 0), vel=Vec2(2, 0))
    res = pred.predict(_ego_state(), PerceptionResult(agents=[agent]))
    p = res.predictions[0]
    _assert(len(p.trajectory) == 2, f"custom horizon should give 2 pts, got {len(p.trajectory)}")
    _assert(_approx(p.trajectory[0].x, 2.0), f"traj[0].x should be 2.0, got {p.trajectory[0].x}")
    _assert(_approx(p.trajectory[1].x, 4.0), f"traj[1].x should be 4.0, got {p.trajectory[1].x}")
    print("PASS test_custom_horizon")


def test_invalid_horizon_raises():
    try:
        KinematicPrediction(horizon_s=0.0, dt_s=0.5)
    except ValueError:
        print("PASS test_invalid_horizon_raises")
        return
    _assert(False, "horizon_s=0 should raise ValueError")


def test_learned_stub_raises():
    stub = LearnedPredictionStub()
    try:
        stub.predict(_ego_state(), PerceptionResult())
    except NotImplementedError:
        print("PASS test_learned_stub_raises")
        return
    _assert(False, "LearnedPredictionStub.predict should raise NotImplementedError")


def test_protocol_compatibility():
    # KinematicPrediction satisfies the PredictionModule Protocol (duck-typed).
    from .modular_stack import PredictionModule
    pred = KinematicPrediction()
    _assert(isinstance(pred, PredictionModule),
            "KinematicPrediction should satisfy the PredictionModule Protocol")
    print("PASS test_protocol_compatibility")


def main():
    test_constant_velocity_extrapolation()
    test_2d_velocity()
    test_drop_behind_agent()
    test_drop_threshold_boundary()
    test_pedestrian_lower_confidence()
    test_empty_perception()
    test_custom_horizon()
    test_invalid_horizon_raises()
    test_learned_stub_raises()
    test_protocol_compatibility()
    print("ALL PREDICTION TESTS PASSED")


if __name__ == "__main__":
    main()
