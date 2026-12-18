"""Prediction module for the modular autonomous-driving stack (Phase 2).

Implements the `PredictionModule` Protocol from modular_stack.py: consumes ego
`VehicleState` + `PerceptionResult` (agents already relative to ego, ego frame)
and produces `PredictionResult` (predicted future trajectories, relative to
ego, ego frame).

Two implementations are slotted here:

  * `KinematicPrediction` -- the CANDIDATE baseline. Constant-velocity linear
    extrapolation: pos + vel*t for t in a fixed horizon. Honest maturity:
    "kinematic, not learned". It is deterministic, auditable, and safe to ship
    behind a typed contract while a learned predictor is trained. It does NOT
    model interactions (car-following, yielding, lane-change), intent, or map
    constraints -- it is a straight-line projection of the current velocity.

  * `LearnedPredictionStub` -- placeholder for the future learned variant
    (e.g. a trajectory predictor trained on CARLA ground-truth agent traces).
    Raises NotImplementedError so the orchestrator interface has the learned
    variant slotted but cannot accidentally run it.

CANDIDATE architecture -- not certified, not deployed, not "L4".
"""
from __future__ import annotations
from typing import List

from .messages import (
    Vec2, VehicleState, PerceptionResult, PredictionResult, AgentPrediction,
    DetectedAgent,
)


# Pedestrians are less predictable than vehicles (intent changes suddenly,
# high lateral agility). A learned model would capture this from data; the
# kinematic baseline encodes it as a fixed confidence discount so downstream
# consumers (planner / safety_monitor) still get a calibrated-ish signal.
_CONFIDENCE_BY_CLASS = {
    "vehicle": 1.0,
    "cyclist": 0.85,   # agile but more constrained than pedestrians
    "pedestrian": 0.7,
    "static": 1.0,     # not moving -> constant-velocity (zero) is exact
}

# Drop agents this far behind the ego (x < -DROP_BEHIND_X m, ego frame x=fwd).
# They are not relevant to forward planning and their relative trajectory would
# diverge (ego moves away from them); the planner does not need them.
_DROP_BEHIND_X = -2.0


class KinematicPrediction:
    """Constant-velocity linear extrapolation (kinematic baseline).

    For each detected agent ahead of the ego (pos.x >= -DROP_BEHIND_X), the
    predicted future position at time t is:

        predicted_pos(t) = pos + vel * t        (ego frame, relative to ego)

    This assumes the agent holds its current ego-frame velocity for the whole
    horizon. It is the simplest physically-grounded predictor: auditable,
    deterministic, no model weights to drift. It deliberately ignores:
      - map / lane constraints (a turning car is projected straight),
      - interactions (car-following, yielding, obstacle avoidance),
      - intent (a pedestrian about to step off the curb),
      - ego motion (positions stay relative to the *current* ego frame, so the
        trajectory is "where the agent will be relative to where ego is now",
        NOT relative to where ego will be -- this matches the contract: the
        planner re-derives relative geometry each cycle).
    Honest maturity: kinematic baseline, NOT learned.

    Parameters
    ----------
    horizon_s : float
        How far into the future to predict, seconds.
    dt_s : float
        Spacing between trajectory samples, seconds. The first sample is at
        t = dt_s (NOT t = 0 -- t=0 is the perception position, already known);
        this yields `int(horizon_s / dt_s)` future points.
    """

    def __init__(self, horizon_s: float = 3.0, dt_s: float = 0.5):
        if horizon_s <= 0.0 or dt_s <= 0.0:
            raise ValueError(
                f"horizon_s and dt_s must be > 0, got {horizon_s=}, {dt_s=}")
        if dt_s > horizon_s:
            raise ValueError(
                f"dt_s ({dt_s}) must be <= horizon_s ({horizon_s})")
        self.horizon_s = horizon_s
        self.dt_s = dt_s
        # Sample times: dt, 2*dt, ..., up to (and incl if it divides) horizon.
        n = int(round(horizon_s / dt_s))
        self._times: List[float] = [dt_s * i for i in range(1, n + 1)]

    def predict(self, state: VehicleState,
                perception: PerceptionResult) -> PredictionResult:
        """Predict future trajectories for all relevant detected agents.

        Returns one `AgentPrediction` per agent with pos.x >= -DROP_BEHIND_X
        (agents behind the ego are dropped as not relevant to forward planning).
        Trajectories are lists of `Vec2` in the ego frame, relative to ego,
        at future times t = dt, 2*dt, ..., horizon.
        """
        predictions: List[AgentPrediction] = []
        for agent in perception.agents:
            if agent.pos.x < _DROP_BEHIND_X:
                continue  # behind ego -- not relevant ahead
            predictions.append(self._predict_one(agent))
        return PredictionResult(predictions=predictions,
                                timestamp=perception.timestamp)

    def _predict_one(self, agent: DetectedAgent) -> AgentPrediction:
        # pos + vel * t, all in ego frame, relative to ego.
        traj = [
            Vec2(x=agent.pos.x + agent.vel.x * t,
                 y=agent.pos.y + agent.vel.y * t)
            for t in self._times
        ]
        return AgentPrediction(
            agent_id=agent.agent_id,
            trajectory=traj,
            confidence=_CONFIDENCE_BY_CLASS.get(
                agent.agent_class, _CONFIDENCE_BY_CLASS["vehicle"]),
        )


class LearnedPredictionStub:
    """Placeholder for a future learned trajectory predictor.

    TODO: train a predictor (e.g. a small MLP / Transformer / diffusion head)
    on CARLA ground-truth agent trajectories (carla.Actor.get_transform() over
    a horizon, recorded per-frame) so it learns:
      - lane-following curvature (a turning car curves, not goes straight),
      - interactions (car-following gaps, yielding at junctions),
      - intent (pedestrian about to step off the curb),
      - map-awareness (agents stay in their lane / on the road).

    The learned variant would implement the SAME `PredictionModule` Protocol
    and be A/B'd against `KinematicPrediction` on offline trajectory-error
    metrics (ADE/FDE) and on downstream closed-loop safety metrics before being
    trusted in anything beyond shadow mode.

    Until trained + validated, this stub raises NotImplementedError so the
    orchestrator interface has the learned variant slotted but cannot
    accidentally run it. Honest maturity: STUB, not trained.
    """

    def __init__(self, *args, **kwargs):
        # Accept-and-ignore ctor args so a future config-driven stack can wire
        # this class in place of KinematicPrediction without changing call
        # sites. It still refuses to predict.
        pass

    def predict(self, state: VehicleState,
                perception: PerceptionResult) -> PredictionResult:
        raise NotImplementedError(
            "LearnedPredictionStub.predict: not trained yet. Use "
            "KinematicPrediction (the kinematic baseline) until a learned "
            "predictor is trained on CARLA ground-truth trajectories and "
            "validated offline (ADE/FDE) + in closed-loop shadow mode."
        )
