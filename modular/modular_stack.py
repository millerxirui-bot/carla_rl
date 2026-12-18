"""Modular stack orchestrator (Phase 2).

Wires perception -> prediction -> planner -> controller -> safety_monitor in a
step() loop, speaking ONLY the messages.py typed contract. Each module is an
injectable Protocol (Strategy) so the stack is unit-testable with stubs and the
real CARLA-backed implementations slot in later.

This is the certifiable-stack SHAPE (CANDIDATE, not certified): modular,
verifiable, with the PPO-as-decider path REMOVED from control. The PPO may
survive as a perception/behavior component, NOT as the driving decider.

The safety_monitor is the runtime fail-safe veto (ON in all modes, not just
demo). It adapts safety_supervisor.py to the veto() interface -- the stub here
implements the R8 perception-loss safe-stop (the most safety-critical rule);
the full R1-R8 adapter is a follow-up (see _SafetySupervisorAdapter TODO).
"""
from __future__ import annotations
from typing import Protocol, runtime_checkable

from .messages import (
    VehicleState, PerceptionResult, PredictionResult,
    PlannedTrajectory, ControlCommand,
)


@runtime_checkable
class PerceptionModule(Protocol):
    def perceive(self, state: VehicleState) -> PerceptionResult: ...


@runtime_checkable
class PredictionModule(Protocol):
    def predict(self, state: VehicleState,
                perception: PerceptionResult) -> PredictionResult: ...


@runtime_checkable
class PlannerModule(Protocol):
    def plan(self, state: VehicleState, perception: PerceptionResult,
             prediction: PredictionResult) -> PlannedTrajectory: ...


@runtime_checkable
class ControllerModule(Protocol):
    def control(self, state: VehicleState,
                trajectory: PlannedTrajectory) -> ControlCommand: ...


@runtime_checkable
class SafetyMonitor(Protocol):
    def veto(self, state: VehicleState, perception: PerceptionResult,
             command: ControlCommand) -> ControlCommand: ...


class StubSafetyMonitor:
    """Minimal safety monitor: R8 perception-loss safe-stop + pass-through.

    The full implementation adapts safety_supervisor.py (R1-R8) to the veto()
    interface. That adapter is a follow-up -- it needs type-mapping between
    messages.VehicleState/PerceptionResult and the supervisor's snapshot struct.
    Until then this stub owns the single most safety-critical rule (R8: if
    perception is unhealthy, safe-stop regardless of the controller's command).
    """

    def veto(self, state: VehicleState, perception: PerceptionResult,
             command: ControlCommand) -> ControlCommand:
        if not perception.perception_healthy:
            return ControlCommand(
                steer=0.0, throttle=0.0, brake=1.0,
                source="safety_veto", timestamp=command.timestamp,
            )
        return command


class ModularStack:
    """The Phase-2 driving stack. step(state) -> ControlCommand.

    Replaces the 15-stage carla_env step() shield chain (clip->safety->...->
    VehicleControl) with a modular pipeline. The safety_monitor is stage 2
    (veto ON in all modes) -- the same architectural position as in the live
    env, but now over a typed contract instead of raw arrays.
    """

    def __init__(self, perception: PerceptionModule, prediction: PredictionModule,
                 planner: PlannerModule, controller: ControllerModule,
                 safety_monitor: SafetyMonitor):
        self.perception = perception
        self.prediction = prediction
        self.planner = planner
        self.controller = controller
        self.safety_monitor = safety_monitor

    def step(self, state: VehicleState) -> ControlCommand:
        """One control cycle. Pure (no CARLA) -> unit-testable."""
        perception = self.perception.perceive(state)
        prediction = self.prediction.predict(state, perception)
        trajectory = self.planner.plan(state, perception, prediction)
        command = self.controller.control(state, trajectory)
        command = self.safety_monitor.veto(state, perception, command)
        return command
