"""Unit tests for the controller module (Phase 2).

Pure-Python, no CARLA/torch/pytest deps -> runs offline. Plain asserts, run via:

    .venv/bin/python -m modular.test_controller

Covers (per the controller contract):
  1. Trajectory straight ahead (x=2,4,6,8,10, y=0), target speed 3, ego at
     speed 3 heading 0 -> steer approx 0, throttle > 0, brake 0.
  2. Trajectory curving RIGHT (points drifting -y in ego frame -> steer
     NEGATIVE, i.e. turn right). Verifies the steer polarity matches the
     ControlCommand contract (-1..1 left..right).
  3. Trajectory target speed 0, ego speed 5 -> brake > 0, throttle 0.

Also: stub controller determinism + MPC stub raises NotImplementedError.

NOTE: ``_world_to_ego`` is exercised through the controller; the unit tests use
hand-built VehicleState + PlannedTrajectory so the math is closed-form-checkable.
"""
import sys

from .messages import Vec2, VehicleState, PlannedTrajectory, TrajectoryPoint
from .controller import (
    PurePursuitController, MPCController, StubController, _clamp, _world_to_ego,
)


def _straight_traj(speed: float = 3.0) -> PlannedTrajectory:
    """x = 2,4,6,8,10 ; y = 0 (straight ahead in +x)."""
    pts = [TrajectoryPoint(pos=Vec2(x=float(x), y=0.0), speed=speed,
                           heading=0.0, time=float(x) / max(speed, 1e-6))
           for x in (2, 4, 6, 8, 10)]
    return PlannedTrajectory(points=pts, route_command=0.0, timestamp=0.0)


def _curve_right_traj() -> PlannedTrajectory:
    """A path curving RIGHT in the ego frame: y goes negative as x grows.

    World points chosen so that, with ego at origin heading 0, the ego-frame
    y_e is negative and growing in magnitude -> steer must be NEGATIVE (right).
    """
    pts = [
        TrajectoryPoint(pos=Vec2(x=2.0, y=-0.2), speed=3.0, heading=-0.1, time=0.6),
        TrajectoryPoint(pos=Vec2(x=4.0, y=-0.8), speed=3.0, heading=-0.2, time=1.3),
        TrajectoryPoint(pos=Vec2(x=6.0, y=-1.8), speed=3.0, heading=-0.3, time=2.0),
        TrajectoryPoint(pos=Vec2(x=8.0, y=-3.2), speed=3.0, heading=-0.4, time=2.7),
        TrajectoryPoint(pos=Vec2(x=10.0, y=-5.0), speed=3.0, heading=-0.5, time=3.3),
    ]
    return PlannedTrajectory(points=pts, route_command=-1.0, timestamp=0.0)


def _ego(speed: float = 3.0, pos=(0.0, 0.0), heading: float = 0.0) -> VehicleState:
    return VehicleState(
        pos=Vec2(x=pos[0], y=pos[1]),
        vel=Vec2(x=speed, y=0.0),
        speed=speed,
        heading=heading,
        yaw_rate=0.0,
        timestamp=0.0,
    )


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def test_straight_ahead() -> None:
    """Straight trajectory, matched speed -> steer~0, throttle>0, brake=0."""
    ctrl = PurePursuitController()
    state = _ego(speed=3.0)
    traj = _straight_traj(speed=3.0)
    cmd = ctrl.control(state, traj)
    assert isinstance(cmd.steer, float) and isinstance(cmd.throttle, float)
    assert abs(cmd.steer) < 1e-6, f"straight-ahead steer should be ~0, got {cmd.steer}"
    assert cmd.throttle > 0.0, f"throttle should be >0 (creep floor), got {cmd.throttle}"
    assert cmd.brake == 0.0, f"brake should be 0 at matched speed, got {cmd.brake}"
    assert cmd.source == "modular"
    assert cmd.timestamp == state.timestamp
    print(f"  straight-ahead: steer={cmd.steer:.6f} throttle={cmd.throttle:.4f} "
          f"brake={cmd.brake:.4f}  OK")


def test_curve_right_steers_negative() -> None:
    """Path curving right (negative ego-frame y) -> steer NEGATIVE (right)."""
    ctrl = PurePursuitController()
    state = _ego(speed=3.0)
    traj = _curve_right_traj()
    cmd = ctrl.control(state, traj)
    assert cmd.steer < 0.0, (
        f"right curve should command NEGATIVE steer (turn right), got {cmd.steer}"
    )
    # sanity: a meaningful magnitude, not numerically-zero
    assert abs(cmd.steer) > 1e-3, f"steer magnitude too small to mean anything: {cmd.steer}"
    # accelerating branch because target speed (3) == ego speed (3) -> matched -> creep
    assert cmd.throttle >= 0.0
    assert cmd.brake == 0.0
    print(f"  curve-right:     steer={cmd.steer:.6f} throttle={cmd.throttle:.4f} "
          f"brake={cmd.brake:.4f}  OK")


def test_curve_left_steers_positive() -> None:
    """Symmetry check: path curving LEFT (+y ego frame) -> steer POSITIVE (left).

    Not in the minimal contract but pins the polarity so the right-curve test
    isn't a coincidental sign. Mirrors expert_driver.py's left/right steer
    convention (y>0 -> steer left).
    """
    ctrl = PurePursuitController()
    state = _ego(speed=3.0)
    # mirror of _curve_right_traj across y=0
    pts = [
        TrajectoryPoint(pos=Vec2(x=2.0, y=0.2), speed=3.0, heading=0.1, time=0.6),
        TrajectoryPoint(pos=Vec2(x=4.0, y=0.8), speed=3.0, heading=0.2, time=1.3),
        TrajectoryPoint(pos=Vec2(x=6.0, y=1.8), speed=3.0, heading=0.3, time=2.0),
        TrajectoryPoint(pos=Vec2(x=8.0, y=3.2), speed=3.0, heading=0.4, time=2.7),
        TrajectoryPoint(pos=Vec2(x=10.0, y=5.0), speed=3.0, heading=0.5, time=3.3),
    ]
    traj = PlannedTrajectory(points=pts, route_command=1.0, timestamp=0.0)
    cmd = ctrl.control(state, traj)
    assert cmd.steer > 0.0, f"left curve should command POSITIVE steer (turn left), got {cmd.steer}"
    print(f"  curve-left:      steer={cmd.steer:.6f} throttle={cmd.throttle:.4f} "
          f"brake={cmd.brake:.4f}  OK")


def test_overspeed_brakes() -> None:
    """Target speed 0, ego speed 5 -> brake>0, throttle=0."""
    ctrl = PurePursuitController()
    state = _ego(speed=5.0)
    traj = _straight_traj(speed=0.0)
    cmd = ctrl.control(state, traj)
    assert cmd.brake > 0.0, f"overspeed should brake, got brake={cmd.brake}"
    assert cmd.throttle == 0.0, (
        f"overspeed should cut throttle (mutual exclusion), got throttle={cmd.throttle}"
    )
    # brake proportional to error (5 m/s * kb 0.5 = 2.5 -> capped 1.0)
    assert cmd.brake == 1.0, f"large overspeed should saturate brake to 1.0, got {cmd.brake}"
    # steer still ~0 on a straight path even while braking
    assert abs(cmd.steer) < 1e-6, f"steer should be ~0 on straight path, got {cmd.steer}"
    print(f"  overspeed-brake: steer={cmd.steer:.6f} throttle={cmd.throttle:.4f} "
          f"brake={cmd.brake:.4f}  OK")


def test_underspeed_throttles() -> None:
    """Target speed 5, ego speed 0 -> throttle>0, brake=0 (accelerate from stop).

    Not in the minimal contract but pins the accelerating branch + creep floor.
    """
    ctrl = PurePursuitController()
    state = _ego(speed=0.0)
    traj = _straight_traj(speed=5.0)
    cmd = ctrl.control(state, traj)
    assert cmd.throttle > 0.0, f"underspeed should throttle, got throttle={cmd.throttle}"
    assert cmd.brake == 0.0, f"underspeed should not brake, got brake={cmd.brake}"
    # kp*err + floor = 0.5*5 + 0.08 = 2.58 -> capped 1.0
    assert cmd.throttle == 1.0, (
        f"large underspeed should saturate throttle to 1.0, got {cmd.throttle}"
    )
    print(f"  underspeed-acc:  steer={cmd.steer:.6f} throttle={cmd.throttle:.4f} "
          f"brake={cmd.brake:.4f}  OK")


def test_empty_trajectory_parks() -> None:
    """No trajectory points -> controller parks (brake=1, throttle=0, steer=0)."""
    ctrl = PurePursuitController()
    state = _ego(speed=3.0)
    traj = PlannedTrajectory(points=[], route_command=0.0, timestamp=0.0)
    cmd = ctrl.control(state, traj)
    assert cmd.brake == 1.0, f"empty trajectory should brake=1 (park), got {cmd.brake}"
    assert cmd.throttle == 0.0
    assert cmd.steer == 0.0
    print(f"  empty-traj-park: steer={cmd.steer:.6f} throttle={cmd.throttle:.4f} "
          f"brake={cmd.brake:.4f}  OK")


def test_heading_rotation_world_to_ego() -> None:
    """_world_to_ego correctness: a target dead-ahead in world must be +x_e, ~0 y_e
    for any heading; a target off to world-y when heading=0 -> +y_e (left).
    Pins the rotation that the steer polarity depends on."""
    # heading 0, target straight ahead in +x
    state = _ego(speed=1.0, pos=(0.0, 0.0), heading=0.0)
    x_e, y_e = _world_to_ego(Vec2(x=5.0, y=0.0), state)
    assert abs(x_e - 5.0) < 1e-9 and abs(y_e) < 1e-9, (x_e, y_e)
    # heading 0, target at +y -> left in ego frame (y_e > 0)
    x_e, y_e = _world_to_ego(Vec2(x=0.0, y=5.0), state)
    assert abs(x_e) < 1e-9 and abs(y_e - 5.0) < 1e-9, (x_e, y_e)
    # heading +pi/2 (nose pointing +y), target at world (0,5) -> dead ahead in
    # ego frame: x_e ~ 5, y_e ~ 0
    state = _ego(speed=1.0, pos=(0.0, 0.0), heading=1.5707963267948966)
    x_e, y_e = _world_to_ego(Vec2(x=0.0, y=5.0), state)
    assert abs(x_e - 5.0) < 1e-9 and abs(y_e) < 1e-9, (x_e, y_e)
    # translation: target at world (10, 10), ego at (10, 10) -> ego-frame origin
    state = _ego(speed=1.0, pos=(10.0, 10.0), heading=0.0)
    x_e, y_e = _world_to_ego(Vec2(x=10.0, y=10.0), state)
    assert abs(x_e) < 1e-9 and abs(y_e) < 1e-9, (x_e, y_e)
    print("  world_to_ego rotations: OK")


def test_stub_controller_deterministic() -> None:
    """StubController returns straight + 0.4 throttle + 0 brake, source=modular."""
    ctrl = StubController()
    cmd = ctrl.control(_ego(speed=2.0), _straight_traj())
    assert cmd.steer == 0.0
    assert cmd.throttle == 0.4
    assert cmd.brake == 0.0
    assert cmd.source == "modular"
    # deterministic across calls
    cmd2 = ctrl.control(_ego(speed=9.0), PlannedTrajectory(points=[], timestamp=0.0))
    assert (cmd.steer, cmd.throttle, cmd.brake) == (cmd2.steer, cmd2.throttle, cmd2.brake)
    print(f"  stub-deterministic: steer={cmd.steer} throttle={cmd.throttle} "
          f"brake={cmd.brake}  OK")


def test_mpc_stub_raises() -> None:
    """MPCController.control() raises NotImplementedError (stub, not wired)."""
    ctrl = MPCController()
    raised = False
    try:
        ctrl.control(_ego(speed=1.0), _straight_traj())
    except NotImplementedError as e:
        raised = True
        assert "STUB" in str(e) or "Phase 5" in str(e), str(e)
    assert raised, "MPCController.control() should raise NotImplementedError"
    print("  mpc-stub-raises: NotImplementedError  OK")


def test_clamp_helper() -> None:
    """_clamp is the building block for steer/throttle/brake saturation."""
    assert _clamp(0.5, 0.0, 1.0) == 0.5
    assert _clamp(-2.0, -1.0, 1.0) == -1.0
    assert _clamp(5.0, 0.0, 1.0) == 1.0
    assert _clamp(0.0, 0.0, 1.0) == 0.0
    print("  clamp-helper: OK")


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def _run() -> int:
    tests = [
        ("test_clamp_helper", test_clamp_helper),
        ("test_heading_rotation_world_to_ego", test_heading_rotation_world_to_ego),
        ("test_straight_ahead", test_straight_ahead),
        ("test_curve_right_steers_negative", test_curve_right_steers_negative),
        ("test_curve_left_steers_positive", test_curve_left_steers_positive),
        ("test_overspeed_brakes", test_overspeed_brakes),
        ("test_underspeed_throttles", test_underspeed_throttles),
        ("test_empty_trajectory_parks", test_empty_trajectory_parks),
        ("test_stub_controller_deterministic", test_stub_controller_deterministic),
        ("test_mpc_stub_raises", test_mpc_stub_raises),
    ]
    passed = 0
    failed = 0
    print("=== modular.test_controller ===")
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {name}: {e}")
        except Exception as e:  # noqa: BLE001 -- surface any unexpected error
            failed += 1
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"=== {passed} passed, {failed} failed "
          f"({passed + failed} total) ===")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run())
