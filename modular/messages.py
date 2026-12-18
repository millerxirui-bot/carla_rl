"""Typed message contract for the modular autonomous-driving stack (Phase 2).

Pure-Python dataclasses, NO carla/torch deps -> unit-testable in isolation.
The modular stack (perception->prediction->planner->controller->safety_monitor)
speaks ONLY these types at module boundaries. This is the certifiable-interface
contract (CANDIDATE, not certified).

Conventions:
  - All SI units, world frame X-forward / Y-left (right-handed, Z-up).
  - Relative-to-ego frames are explicitly named (pos.rel = relative to ego).
  - Timestamps are seconds, monotonic, relative to episode start.
  - Forward-obstacle / distances in metres; inf = none detected.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Vec2:
    """2D point/vector, metres. World frame unless noted otherwise."""
    x: float = 0.0
    y: float = 0.0


@dataclass
class VehicleState:
    """Ego vehicle state. The input to every module."""
    pos: Vec2 = field(default_factory=Vec2)     # m, world
    vel: Vec2 = field(default_factory=Vec2)     # m/s, world
    speed: float = 0.0                         # m/s scalar (|vel|)
    heading: float = 0.0                       # rad, world frame
    yaw_rate: float = 0.0                      # rad/s
    timestamp: float = 0.0                     # s, monotonic


@dataclass
class DetectedAgent:
    """A perceived other agent. pos/vel are RELATIVE to ego (ego frame)."""
    agent_id: int = 0
    pos: Vec2 = field(default_factory=Vec2)     # m, ego frame (x=fwd, y=left)
    vel: Vec2 = field(default_factory=Vec2)     # m/s, ego frame
    heading: float = 0.0                        # rad, world
    agent_class: str = "vehicle"               # vehicle|pedestrian|cyclist|static
    confidence: float = 1.0


@dataclass
class TrafficLight:
    light_id: int = 0
    pos: Vec2 = field(default_factory=Vec2)     # ego frame
    state: str = "green"                        # red|green|yellow|unknown
    distance: float = 0.0                       # m, forward to stop line
    facing_ego: bool = False                   # True = controls our direction


@dataclass
class TrafficSign:
    sign_id: int = 0
    pos: Vec2 = field(default_factory=Vec2)     # ego frame
    sign_class: str = ""                        # stop|yield|speed_limit|speed_bump|warning
    value: Optional[float] = None              # m/s for speed_limit, else None
    distance: float = 0.0                       # m, forward


@dataclass
class LaneBoundaries:
    left_boundary: List[Vec2] = field(default_factory=list)   # world-frame polyline
    right_boundary: List[Vec2] = field(default_factory=list)
    drivable_poly: List[Vec2] = field(default_factory=list)   # drivable space polygon


@dataclass
class PerceptionResult:
    """Output of the perception module."""
    agents: List[DetectedAgent] = field(default_factory=list)
    lights: List[TrafficLight] = field(default_factory=list)
    signs: List[TrafficSign] = field(default_factory=list)
    lanes: Optional[LaneBoundaries] = None
    forward_obstacle_dist: float = float("inf")  # m, nearest in-path (inf = clear)
    perception_healthy: bool = True             # False -> R8 perception-loss safe-stop
    timestamp: float = 0.0


@dataclass
class AgentPrediction:
    """Predicted future trajectory of one agent, RELATIVE to ego, ego frame."""
    agent_id: int = 0
    trajectory: List[Vec2] = field(default_factory=list)  # predicted future pos, m, ego frame
    confidence: float = 1.0


@dataclass
class PredictionResult:
    predictions: List[AgentPrediction] = field(default_factory=list)
    timestamp: float = 0.0


@dataclass
class TrajectoryPoint:
    """One waypoint of a planned trajectory. World frame."""
    pos: Vec2 = field(default_factory=Vec2)    # m, world
    speed: float = 0.0                         # m/s target at this point
    heading: float = 0.0                        # rad, world
    time: float = 0.0                           # s, relative to plan start


@dataclass
class PlannedTrajectory:
    """Output of the planner."""
    points: List[TrajectoryPoint] = field(default_factory=list)
    route_command: float = 0.0                 # -1..1 (left..right) traceability only
    timestamp: float = 0.0


@dataclass
class ControlCommand:
    """Output of the controller -> what reaches the vehicle (post safety veto)."""
    steer: float = 0.0       # -1..1 (left..right)
    throttle: float = 0.0   # 0..1
    brake: float = 0.0       # 0..1
    source: str = "modular"  # modular|safety_veto|fallback
    timestamp: float = 0.0
