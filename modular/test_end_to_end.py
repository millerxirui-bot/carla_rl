"""End-to-end smoke test for the modular stack (Phase 2 milestone).

Wires the REAL module implementations (not stubs) through ModularStack.step()
and proves the typed contract holds across a full control cycle:
  StubPerception -> KinematicPrediction -> LatticePlanner ->
    PurePursuitController -> StubSafetyMonitor

StubPerception stands in for CarlaPerception (which needs exclusive live CARLA,
gated on the user killing PPO via `!`). The other three modules are the REAL
candidate implementations. This is the offline proof that the modular, verifiable
stack composes end-to-end over the typed contract -- the Phase 2 "per-module
unit-testable + stack composes" exit criterion.

CANDIDATE architecture -- not certified, not deployed, not L4.
Run:  .venv/bin/python -m modular.test_end_to_end
"""
import sys

from .messages import Vec2, VehicleState, PerceptionResult
from .modular_stack import ModularStack, StubSafetyMonitor
from .perception import StubPerception
from .prediction import KinematicPrediction
from .planner import LatticePlanner
from .controller import PurePursuitController


def _assert(cond, msg):
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


class _UnhealthyPerception:
    """Stub that reports perception loss -> exercises the R8 safe-stop veto."""
    def perceive(self, state: VehicleState) -> PerceptionResult:
        return PerceptionResult(perception_healthy=False, timestamp=state.timestamp)


def _make_stack(perception):
    return ModularStack(
        perception=perception,
        prediction=KinematicPrediction(),
        planner=LatticePlanner(),
        controller=PurePursuitController(),
        safety_monitor=StubSafetyMonitor(),
    )


def test_healthy_dodges_lead_vehicle():
    """StubPerception places a lead vehicle 10 m ahead at 0.5 m/s relative.
    The straight lattice candidate collides with its predicted path, so the
    planner must pick a lateral shift -> the controller steers off-centre.
    Proves the full perceive->predict->plan->control pipeline composes."""
    stack = _make_stack(StubPerception())
    state = VehicleState(pos=Vec2(0, 0), vel=Vec2(3, 0), speed=3.0,
                         heading=0.0, timestamp=0.0)
    cmd = stack.step(state)
    _assert(cmd.source == "modular", f"healthy path source should be modular, got {cmd.source}")
    _assert(cmd.throttle > 0.0, f"should still drive forward, throttle={cmd.throttle}")
    _assert(cmd.brake < 1.0, f"should not full-brake on a clear-ish road, brake={cmd.brake}")
    # The lead agent blocks straight-ahead at ~12 m; planner should pick a
    # shift candidate -> non-zero steer. (Pure-pursuit curvature sign: left=+, right=-.)
    _assert(cmd.steer != 0.0, f"expected a dodge steer (lead vehicle ahead), steer={cmd.steer}")
    print(f"PASS test_healthy_dodges_lead_vehicle (steer={cmd.steer:+.4f}, "
          f"throttle={cmd.throttle:.3f}, brake={cmd.brake:.3f})")


def test_perception_loss_safe_stops():
    """R8: perception unhealthy -> safety monitor vetoes the controller's
    command -> safe-stop (full brake, no throttle, no steer) regardless of what
    the planner/controller proposed."""
    stack = _make_stack(_UnhealthyPerception())
    state = VehicleState(pos=Vec2(0, 0), vel=Vec2(3, 0), speed=3.0,
                         heading=0.0, timestamp=1.0)
    cmd = stack.step(state)
    _assert(cmd.source == "safety_veto", f"perception-loss should be safety_veto, got {cmd.source}")
    _assert(cmd.throttle == 0.0 and cmd.brake == 1.0 and cmd.steer == 0.0,
            f"perception-loss safe-stop should be full brake/no throttle/straight, got {cmd}")
    print(f"PASS test_perception_loss_safe_stops (brake={cmd.brake}, source={cmd.source})")


def test_protocol_composition():
    """All four real modules structurally satisfy their Protocols, so the
    orchestrator's runtime_checkable isinstance gates accept them."""
    from .modular_stack import (PerceptionModule, PredictionModule,
                                PlannerModule, ControllerModule)
    _assert(isinstance(StubPerception(), PerceptionModule), "StubPerception != PerceptionModule")
    _assert(isinstance(KinematicPrediction(), PredictionModule), "KinematicPrediction != PredictionModule")
    _assert(isinstance(LatticePlanner(), PlannerModule), "LatticePlanner != PlannerModule")
    _assert(isinstance(PurePursuitController(), ControllerModule), "PurePursuitController != ControllerModule")
    print("PASS test_protocol_composition (all 4 real modules satisfy their Protocols)")


def main():
    test_healthy_dodges_lead_vehicle()
    test_perception_loss_safe_stops()
    test_protocol_composition()
    print("=== END-TO-END MODULAR STACK SMOKE: ALL PASSED ===")


if __name__ == "__main__":
    main()
