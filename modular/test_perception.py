"""Unit test for the perception module (Phase 2 modular stack).

Pure-Python, no CARLA / no torch / no pytest -> runs offline. Proves:
  (1) StubPerception.perceive() returns a valid PerceptionResult with the
      expected deterministic fields (one agent, one green light, lane
      boundaries, forward obstacle, healthy).
  (2) CarlaPerception's mapping logic is exercised against a lightweight
      mock env object (a small class with the attrs the adapter reads). The
      mock env does NOT import carla; the adapter's `try: import carla`
      inside methods means it imports cleanly without carla installed.

Run:  .venv/bin/python -m modular.test_perception
"""
import math
import sys

from .messages import (
    Vec2, VehicleState, PerceptionResult,
    DetectedAgent, TrafficLight, TrafficSign, LaneBoundaries,
)
from .perception import StubPerception, CarlaPerception, _world_to_ego


def _assert(cond, msg):
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Mock env for CarlaPerception tests.
#
# A tiny stand-in for a carla_env instance. Holds the attrs the adapter reads:
# _ego, _traffic, _walkers, _tl_actors, _tl_focus, _yolo_stop_dist, _yolo_yield,
# _bump_ahead, _near_stop_dist, _near_speedlim_val, _near_speedlim_dist,
# _forward_obstacle_distance(), _perception_last_ts.
# Actor objects expose get_transform()/get_velocity()/get_location()/id as
# plain attributes (no carla import).
# ---------------------------------------------------------------------------

class _Loc:
    def __init__(self, x, y, z=0.0):
        self.x = x; self.y = y; self.z = z

class _Vel:
    def __init__(self, x, y, z=0.0):
        self.x = x; self.y = y; self.z = z

class _Rot:
    def __init__(self, yaw=0.0):
        self.yaw = yaw

class _Tf:
    def __init__(self, x, y, yaw=0.0, z=0.0):
        self.location = _Loc(x, y, z)
        self.rotation = _Rot(yaw)

class _MockActor:
    def __init__(self, aid, x, y, vx=0.0, vy=0.0, yaw=0.0, z=0.0):
        self.id = aid
        self._tf = _Tf(x, y, yaw, z)
        self._v = _Vel(vx, vy)

    def get_transform(self):
        return self._tf

    def get_velocity(self):
        return self._v

    def get_location(self):
        return self._tf.location


# A stand-in for carla.TrafficLightState that does not need carla installed.
# _MockTLState values compare by identity (==), matching the adapter's probe.
class _MockTLState:
    def __init__(self, name):
        self.name = name


class _MockTLActor:
    """A traffic-light actor. state is one of _MockTLState, gettable."""
    def __init__(self, lid, x, y, state_name="green"):
        self.id = lid
        self._tf = _Tf(x, y)
        self._state_name = state_name

    def get_state(self):
        return _MockTLState(self._state_name)

    def get_transform(self):
        return self._tf


class _MockEnv:
    """Minimal stand-in for a CarlaEnv with the attrs the adapter reads."""

    def __init__(self, ego, traffic=None, walkers=None, tl_actors=None,
                 tl_focus=None, tl_focus_red=False, tl_focus_dist=0.0,
                 tl_focus_passed=False,
                 yolo_stop_dist=None, yolo_yield=False, bump_ahead=False,
                 near_stop_dist=None,
                 near_speedlim_val=None, near_speedlim_dist=None,
                 forward_obstacle=999.0,
                 perception_last_ts=None):
        self._ego = ego
        self._traffic = traffic or []
        self._walkers = walkers or []
        self._obstacles = []
        self._tl_actors = tl_actors or []
        self._tl_focus = tl_focus
        self._tl_focus_red = tl_focus_red
        self._tl_focus_dist = tl_focus_dist
        self._tl_focus_passed = tl_focus_passed
        self._yolo_stop_dist = yolo_stop_dist
        self._yolo_yield = yolo_yield
        self._bump_ahead = bump_ahead
        self._near_stop_dist = near_stop_dist
        self._near_speedlim_val = near_speedlim_val
        self._near_speedlim_dist = near_speedlim_dist
        self._fwd = forward_obstacle
        self._perception_last_ts = perception_last_ts
        self._sign_reader = None  # adapter reads .up lazily; None -> healthy

    def _forward_obstacle_distance(self):
        return self._fwd


# ---------------------------------------------------------------------------
# StubPerception tests.
# ---------------------------------------------------------------------------

def test_stub_returns_valid_result():
    sp = StubPerception()
    st = VehicleState(pos=Vec2(0, 0), vel=Vec2(3, 0), speed=3.0,
                      heading=0.0, timestamp=1.0)
    r = sp.perceive(st)
    _assert(isinstance(r, PerceptionResult), "stub did not return PerceptionResult")
    _assert(r.perception_healthy is True, "stub should be healthy")
    _assert(r.timestamp == 1.0, f"stub timestamp mismatch {r.timestamp}")
    _assert(len(r.agents) == 1, f"stub should return one agent, got {len(r.agents)}")
    a = r.agents[0]
    _assert(isinstance(a, DetectedAgent), "agent is not DetectedAgent")
    _assert(a.agent_class == "vehicle", f"agent class {a.agent_class}")
    _assert(a.pos.x == 10.0 and a.pos.y == 0.0,
            f"agent pos should be (10,0), got ({a.pos.x},{a.pos.y})")
    _assert(a.vel.x == 0.5, f"agent rel vel x should be 0.5, got {a.vel.x}")
    _assert(len(r.lights) == 1, f"stub should return one light, got {len(r.lights)}")
    l = r.lights[0]
    _assert(l.state == "green", f"light state should be green, got {l.state}")
    _assert(l.distance == 30.0 and l.facing_ego is True,
            f"light distance/facing wrong: {l.distance} {l.facing_ego}")
    _assert(r.lanes is not None, "stub should provide lane boundaries")
    _assert(len(r.lanes.left_boundary) == 2 and len(r.lanes.right_boundary) == 2,
            "lane boundary polylines should have 2 pts")
    _assert(len(r.lanes.drivable_poly) == 4, "drivable poly should be 4 pts")
    _assert(r.forward_obstacle_dist == 12.0,
            f"forward obstacle should be 12.0, got {r.forward_obstacle_dist}")
    _assert(r.signs == [], "stub should have no signs")
    print("PASS test_stub_returns_valid_result")


def test_stub_is_deterministic():
    """Two calls with the same state return equal results (no RNG)."""
    sp = StubPerception()
    st = VehicleState(pos=Vec2(0, 0), vel=Vec2(3, 0), speed=3.0,
                      heading=0.0, timestamp=2.0)
    a = sp.perceive(st)
    b = sp.perceive(st)
    _assert(a.agents[0].pos.x == b.agents[0].pos.x, "stub not deterministic (pos)")
    _assert(a.forward_obstacle_dist == b.forward_obstacle_dist,
            "stub not deterministic (fwd)")
    _assert(a.lights[0].state == b.lights[0].state,
            "stub not deterministic (light)")
    print("PASS test_stub_is_deterministic")


# ---------------------------------------------------------------------------
# CarlaPerception tests against the mock env.
# ---------------------------------------------------------------------------

def test_carla_perception_empty_env():
    """No actors, no lights: perception_healthy depends on ego only."""
    env = _MockEnv(ego=_MockActor(0, 0, 0),
                   forward_obstacle=999.0)
    cp = CarlaPerception(env)
    st = VehicleState(pos=Vec2(0, 0), vel=Vec2(0, 0), speed=0.0,
                      heading=0.0, timestamp=0.5)
    r = cp.perceive(st)
    _assert(isinstance(r, PerceptionResult), "carla adapter did not return PerceptionResult")
    _assert(r.perception_healthy is True, "ego present -> healthy")
    _assert(r.agents == [], "empty env should yield no agents")
    _assert(r.lights == [], "empty env should yield no lights")
    _assert(r.signs == [], "empty env should yield no signs")
    _assert(r.lanes is None, "carla adapter has no clean lane signal -> None")
    _assert(r.forward_obstacle_dist == 999.0, "forward obstacle passthrough")
    _assert(r.timestamp == 0.5, "timestamp passthrough")
    print("PASS test_carla_perception_empty_env")


def test_carla_perception_detects_lead_vehicle():
    """A vehicle 10 m ahead at heading=0 (ego frame = world) is detected."""
    ego = _MockActor(0, 0.0, 0.0)
    lead = _MockActor(1, 10.0, 0.0, vx=0.5, vy=0.0)
    env = _MockEnv(ego=ego, traffic=[lead], forward_obstacle=10.0)
    cp = CarlaPerception(env)
    st = VehicleState(pos=Vec2(0, 0), vel=Vec2(3, 0), speed=3.0,
                      heading=0.0, timestamp=1.0)
    r = cp.perceive(st)
    _assert(len(r.agents) == 1, f"expected 1 agent, got {len(r.agents)}")
    a = r.agents[0]
    _assert(a.agent_id == 1, f"agent id {a.agent_id}")
    _assert(a.agent_class == "vehicle", f"agent class {a.agent_class}")
    _assert(abs(a.pos.x - 10.0) < 1e-6 and abs(a.pos.y) < 1e-6,
            f"agent rel pos should be (10,0), got ({a.pos.x},{a.pos.y})")
    _assert(abs(a.vel.x - 0.5) < 1e-6, f"agent rel vel x should be 0.5, got {a.vel.x}")
    _assert(r.forward_obstacle_dist == 10.0, "fwd obstacle passthrough")
    print("PASS test_carla_perception_detects_lead_vehicle")


def test_carla_perception_filters_out_of_range():
    """An actor beyond sensor_range is dropped; one behind (fx<-3) is dropped."""
    ego = _MockActor(0, 0.0, 0.0)
    far = _MockActor(1, 200.0, 0.0)          # beyond default 60 m range
    behind = _MockActor(2, -10.0, 0.0)       # behind ego (fx < -3)
    near = _MockActor(3, 0.1, 0.0)           # under the 0.5 m floor
    ok = _MockActor(4, 12.0, 1.0)            # valid
    env = _MockEnv(ego=ego, traffic=[far, behind, near, ok])
    cp = CarlaPerception(env)
    st = VehicleState(heading=0.0, speed=3.0, timestamp=1.0)
    r = cp.perceive(st)
    ids = [a.agent_id for a in r.agents]
    _assert(ids == [4], f"expected only agent 4, got {ids}")
    print("PASS test_carla_perception_filters_out_of_range")


def test_carla_perception_rotates_to_ego_frame():
    """At heading=pi/2 (ego forward = +y world), a lead at world (0, 10)
    maps to ego frame (10, 0)."""
    ego = _MockActor(0, 0.0, 0.0)
    lead = _MockActor(1, 0.0, 10.0)          # 10 m along +y world
    env = _MockEnv(ego=ego, traffic=[lead])
    cp = CarlaPerception(env)
    st = VehicleState(heading=math.pi / 2.0, speed=3.0, timestamp=1.0)
    r = cp.perceive(st)
    _assert(len(r.agents) == 1, "expected the rotated lead")
    a = r.agents[0]
    _assert(abs(a.pos.x - 10.0) < 1e-6 and abs(a.pos.y) < 1e-6,
            f"rotated agent should be (10,0), got ({a.pos.x},{a.pos.y})")
    print("PASS test_carla_perception_rotates_to_ego_frame")


def test_carla_perception_detects_pedestrian():
    ego = _MockActor(0, 0.0, 0.0)
    ped = _MockActor(99, 5.0, -2.0)
    env = _MockEnv(ego=ego, walkers=[ped])
    cp = CarlaPerception(env)
    st = VehicleState(heading=0.0, speed=3.0, timestamp=1.0)
    r = cp.perceive(st)
    _assert(len(r.agents) == 1, f"expected 1 ped, got {len(r.agents)}")
    a = r.agents[0]
    _assert(a.agent_class == "pedestrian", f"class {a.agent_class}")
    _assert(abs(a.pos.x - 5.0) < 1e-6 and abs(a.pos.y + 2.0) < 1e-6,
            f"ped rel pos should be (5,-2), got ({a.pos.x},{a.pos.y})")
    print("PASS test_carla_perception_detects_pedestrian")


def test_carla_perception_focus_light_unmapped_without_carla():
    """Without carla installed, the focus-light state maps to 'unknown' and is
    NOT surfaced (the enum comparison can't resolve). This is the honest
    unit-test-path behaviour: the live adapter needs carla in the venv to
    resolve the state string. Verifies graceful no-carla handling."""
    ego = _MockActor(0, 0.0, 0.0)
    tl = _MockTLActor(7, 30.0, 0.0, state_name="red")
    env = _MockEnv(ego=ego, tl_actors=[tl], tl_focus=7,
                   tl_focus_red=True, tl_focus_dist=30.0)
    cp = CarlaPerception(env)
    st = VehicleState(heading=0.0, speed=3.0, timestamp=1.0)
    r = cp.perceive(st)
    # state maps to 'unknown' without the carla enum -> not surfaced.
    _assert(r.lights == [], "without carla enum the focus light should not surface")
    print("PASS test_carla_perception_focus_light_unmapped_without_carla")


def test_carla_perception_signs_from_env_stash():
    """Signs are surfaced from the env's already-stashed YOLO/GT results."""
    ego = _MockActor(0, 0.0, 0.0)
    env = _MockEnv(ego=ego,
                   yolo_stop_dist=14.0,
                   near_stop_dist=12.0,        # GT closer -> min wins
                   yolo_yield=True,
                   bump_ahead=True,
                   near_speedlim_val=8.33,     # 30 km/h -> ~8.33 m/s
                   near_speedlim_dist=40.0,
                   forward_obstacle=12.0)
    cp = CarlaPerception(env)
    st = VehicleState(heading=0.0, speed=3.0, timestamp=1.0)
    r = cp.perceive(st)
    classes = {s.sign_class: s for s in r.signs}
    _assert("stop" in classes, f"expected a stop sign, got {[s.sign_class for s in r.signs]}")
    _assert(classes["stop"].distance == 12.0,
            f"stop dist should be min(14,12)=12, got {classes['stop'].distance}")
    _assert("yield" in classes, "expected a yield sign")
    _assert("speed_bump" in classes, "expected a speed_bump sign")
    _assert("speed_limit" in classes, "expected a speed_limit sign")
    sl = classes["speed_limit"]
    _assert(abs(sl.value - 8.33) < 0.01, f"speed_limit value {sl.value}")
    _assert(sl.distance == 40.0, f"speed_limit distance {sl.distance}")
    print("PASS test_carla_perception_signs_from_env_stash")


def test_carla_perception_no_signs_when_stashes_empty():
    ego = _MockActor(0, 0.0, 0.0)
    env = _MockEnv(ego=ego)  # all sign stashes None/False
    cp = CarlaPerception(env)
    st = VehicleState(heading=0.0, speed=3.0, timestamp=1.0)
    r = cp.perceive(st)
    _assert(r.signs == [], f"expected no signs, got {r.signs}")
    print("PASS test_carla_perception_no_signs_when_stashes_empty")


def test_carla_perception_unhealthy_when_ego_none():
    env = _MockEnv(ego=None)
    cp = CarlaPerception(env)
    st = VehicleState(heading=0.0, speed=0.0, timestamp=1.0)
    r = cp.perceive(st)
    _assert(r.perception_healthy is False, "ego None -> unhealthy (R8)")
    _assert(r.agents == [] and r.lights == [],
            "ego None -> no agents/lights surfaced")
    print("PASS test_carla_perception_unhealthy_when_ego_none")


def test_carla_perception_unhealthy_on_stale_heartbeat():
    """A _perception_last_ts more than 5 s in the past -> unhealthy."""
    import time
    ego = _MockActor(0, 0.0, 0.0)
    env = _MockEnv(ego=ego, perception_last_ts=time.time() - 10.0)
    cp = CarlaPerception(env)
    st = VehicleState(heading=0.0, speed=3.0, timestamp=1.0)
    r = cp.perceive(st)
    _assert(r.perception_healthy is False, "stale heartbeat -> unhealthy (R8)")
    print("PASS test_carla_perception_unhealthy_on_stale_heartbeat")


def test_carla_perception_healthy_with_fresh_heartbeat():
    import time
    ego = _MockActor(0, 0.0, 0.0)
    env = _MockEnv(ego=ego, perception_last_ts=time.time())
    cp = CarlaPerception(env)
    st = VehicleState(heading=0.0, speed=3.0, timestamp=1.0)
    r = cp.perceive(st)
    _assert(r.perception_healthy is True, "fresh heartbeat -> healthy")
    print("PASS test_carla_perception_healthy_with_fresh_heartbeat")


def test_world_to_ego_helper():
    # identity at heading 0
    fx, fy = _world_to_ego(10.0, 0.0, 0.0)
    _assert(abs(fx - 10.0) < 1e-9 and abs(fy) < 1e-9, "heading 0 identity failed")
    # at heading pi/2 (forward = +y world), world (0, 10) -> ego (10, 0)
    fx, fy = _world_to_ego(0.0, 10.0, math.pi / 2.0)
    _assert(abs(fx - 10.0) < 1e-9 and abs(fy) < 1e-9, "heading pi/2 rotation failed")
    # at heading pi (forward = -x world), world (-5, 0) -> ego (5, 0)
    fx, fy = _world_to_ego(-5.0, 0.0, math.pi)
    _assert(abs(fx - 5.0) < 1e-9 and abs(fy) < 1e-9, "heading pi rotation failed")
    print("PASS test_world_to_ego_helper")


def test_carla_perception_satisfies_protocol():
    """Both classes structurally satisfy the PerceptionModule Protocol."""
    from .modular_stack import PerceptionModule
    _assert(isinstance(StubPerception(), PerceptionModule),
            "StubPerception must satisfy PerceptionModule Protocol")
    # CarlaPerception needs an env arg; build against a mock env.
    _assert(isinstance(CarlaPerception(_MockEnv(ego=_MockActor(0, 0, 0))),
                       PerceptionModule),
            "CarlaPerception must satisfy PerceptionModule Protocol")
    print("PASS test_carla_perception_satisfies_protocol")


def main():
    test_stub_returns_valid_result()
    test_stub_is_deterministic()
    test_world_to_ego_helper()
    test_carla_perception_empty_env()
    test_carla_perception_detects_lead_vehicle()
    test_carla_perception_filters_out_of_range()
    test_carla_perception_rotates_to_ego_frame()
    test_carla_perception_detects_pedestrian()
    test_carla_perception_focus_light_unmapped_without_carla()
    test_carla_perception_signs_from_env_stash()
    test_carla_perception_no_signs_when_stashes_empty()
    test_carla_perception_unhealthy_when_ego_none()
    test_carla_perception_unhealthy_on_stale_heartbeat()
    test_carla_perception_healthy_with_fresh_heartbeat()
    test_carla_perception_satisfies_protocol()
    print("ALL PERCEPTION TESTS PASSED")


if __name__ == "__main__":
    main()
