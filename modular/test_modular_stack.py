"""Unit test for the modular stack orchestrator (Phase 2).

Pure-Python, no CARLA/torch/pytest deps -> runs offline with stub modules.
Proves: (1) the wiring compiles, (2) step() calls modules in the correct order
(perception->prediction->planner->controller->safety_monitor), (3) data flows
through the typed contract, (4) the safety veto overrides on perception loss.

Run:  .venv/bin/python -m modular.test_modular_stack
"""
import sys
from .messages import (
    Vec2, VehicleState, PerceptionResult, PredictionResult,
    PlannedTrajectory, TrajectoryPoint, ControlCommand,
)
from .modular_stack import ModularStack, StubSafetyMonitor


class _RecordingPerception:
    def __init__(self, healthy=True, fwd=999.0):
        self.healthy = healthy
        self.fwd = fwd
        self.called = False

    def perceive(self, state):
        self.called = True
        return PerceptionResult(
            forward_obstacle_dist=self.fwd, perception_healthy=self.healthy,
            timestamp=state.timestamp,
        )


class _RecordingPrediction:
    def __init__(self):
        self.called = False
        self.got_perception = False

    def predict(self, state, perception):
        self.called = True
        self.got_perception = isinstance(perception, PerceptionResult)
        return PredictionResult(timestamp=state.timestamp)


class _RecordingPlanner:
    def __init__(self):
        self.called = False
        self.got_prediction = False

    def plan(self, state, perception, prediction):
        self.called = True
        self.got_prediction = isinstance(prediction, PredictionResult)
        # plan: drive straight 10 m at 3 m/s.
        return PlannedTrajectory(
            points=[TrajectoryPoint(pos=Vec2(x=2.0 * (i + 1), y=0.0),
                                    speed=3.0, time=0.5 * (i + 1))
                    for i in range(5)],
            timestamp=state.timestamp,
        )


class _RecordingController:
    def __init__(self):
        self.called = False
        self.got_trajectory = False

    def control(self, state, trajectory):
        self.called = True
        self.got_trajectory = isinstance(trajectory, PlannedTrajectory)
        return ControlCommand(steer=0.0, throttle=0.4, brake=0.0,
                              source="modular", timestamp=state.timestamp)


def _assert(cond, msg):
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def test_pipeline_order_and_types():
    per = _RecordingPerception(healthy=True)
    pred = _RecordingPrediction()
    plan = _RecordingPlanner()
    ctrl = _RecordingController()
    stack = ModularStack(per, pred, plan, ctrl, StubSafetyMonitor())

    state = VehicleState(pos=Vec2(0, 0), vel=Vec2(3, 0), speed=3.0,
                         heading=0.0, timestamp=1.0)
    cmd = stack.step(state)

    _assert(per.called, "perception not called")
    _assert(pred.called and pred.got_perception, "prediction did not get PerceptionResult")
    _assert(plan.called and plan.got_prediction, "planner did not get PredictionResult")
    _assert(ctrl.called and ctrl.got_trajectory, "controller did not get PlannedTrajectory")
    _assert(isinstance(cmd, ControlCommand), "step did not return ControlCommand")
    _assert(cmd.source == "modular", f"healthy path source should be modular, got {cmd.source}")
    _assert(cmd.throttle > 0.0 and cmd.brake == 0.0, "healthy path should drive forward")
    print("PASS test_pipeline_order_and_types")


def test_safety_veto_on_perception_loss():
    per = _RecordingPerception(healthy=False, fwd=999.0)
    pred = _RecordingPrediction()
    plan = _RecordingPlanner()
    ctrl = _RecordingController()
    stack = ModularStack(per, pred, plan, ctrl, StubSafetyMonitor())

    state = VehicleState(pos=Vec2(0, 0), vel=Vec2(3, 0), speed=3.0,
                         heading=0.0, timestamp=2.0)
    cmd = stack.step(state)

    # controller proposed throttle, but safety monitor must veto -> safe-stop.
    _assert(ctrl.called, "controller still runs (veto is post-control)")
    _assert(cmd.source == "safety_veto", f"perception-loss should be safety_veto, got {cmd.source}")
    _assert(cmd.throttle == 0.0 and cmd.brake == 1.0 and cmd.steer == 0.0,
            f"perception-loss safe-stop should be full brake/no throttle, got {cmd}")
    print("PASS test_safety_veto_on_perception_loss")


def main():
    test_pipeline_order_and_types()
    test_safety_veto_on_perception_loss()
    print("ALL MODULAR STACK TESTS PASSED")


if __name__ == "__main__":
    main()
