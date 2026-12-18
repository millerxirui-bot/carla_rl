"""Smoke test for SafetySupervisor rule logic (no CARLA / no SB3 needed).

Builds crafted (VehicleState, PerceptionSnapshot) pairs and asserts the
correct veto fires. Verifies the MISRA-portable pure module in isolation.
"""
from __future__ import annotations

from safety_supervisor import (
    SafetyConfig,
    SafetySupervisor,
    VehicleState,
    PerceptionSnapshot,
)

CFG = SafetyConfig(
    d_brake=5.0, ttc_min=1.5, stop_zone=8.0, stop_dwell=1.0, stop_sticky_s=5.0,
    red_zone=15.0, red_creep=1.0, stale_red_s=30.0, speedlim_slack=0.5, bump_cap=3.0,
    yield_dist=10.0, perception_timeout=0.5, junction_speed_cap=3.0,
)


def act(steer=0.0, throttle=0.5, brake=0.0):
    return [steer, throttle, brake]


def vstate(speed=5.0, age=0.0, has_lidar=True, at_junction=False):
    return VehicleState(speed_ms=speed, at_junction=at_junction,
                        perception_age_s=age, has_lidar=has_lidar)


def perc(fwd=999.0, stop=999.0, red=False, red_d=999.0, passed=False,
         lim=0.0, has_lim=False, yld=False, bump=False, junction=False,
         vis_red=False, vis_red_d=999.0):
    return PerceptionSnapshot(fwd_obstacle_dist_m=fwd, stop_sign_dist_m=stop,
                              red_light=red, red_light_dist_m=red_d,
                              red_passed=passed, active_speedlim_ms=lim,
                              has_speedlim=has_lim, yield_sign=yld,
                              bump_ahead=bump, near_junction=junction,
                              vision_red=vis_red, vision_red_dist_m=vis_red_d)


def main() -> int:
    s = SafetySupervisor(CFG)
    failures = []

    # R1a: obstacle closer than d_brake -> hard brake.
    r = s.check(act(), vstate(speed=5.0), perc(fwd=3.0))
    assert r.vetoed and r.rule_id == "R1" and r.brake == 1.0, r
    print("R1a obstacle<d_brake         OK", r.reason)

    # R1b: TTC < ttc_min (obstacle far but closing fast) -> hard brake.
    r = s.check(act(), vstate(speed=20.0), perc(fwd=20.0))  # ttc=1.0s
    assert r.vetoed and r.rule_id == "R1", r
    print("R1b TTC<ttc_min              OK", r.reason)

    # R2: stop sign in zone, moving -> brake to stop.
    s.reset()
    r = s.check(act(), vstate(speed=5.0), perc(stop=5.0))
    assert r.vetoed and r.rule_id == "R2" and r.brake == 0.6, r
    print("R2 stop->brake               OK", r.reason)

    # R2 dwell: now nearly stopped -> served latch set; next call still in zone
    # within dwell -> holds brake.
    r = s.check(act(), vstate(speed=0.1), perc(stop=4.5))
    assert s._stop_served, "stop should be latched served"
    r = s.check(act(), vstate(speed=0.1), perc(stop=4.0))
    assert r.vetoed and r.rule_id == "R2", r
    print("R2 dwell hold                OK", r.reason)

    # R3: red light in zone, moving -> brake to stop.
    s.reset()
    r = s.check(act(), vstate(speed=5.0), perc(red=True, red_d=10.0))
    assert r.vetoed and r.rule_id == "R3" and r.brake == 0.6, r
    print("R3 red->stop                 OK", r.reason)

    # R3 vision-red: NO ground-truth red, but COCO YOLO SAW a red within zone ->
    # hard brake anyway (the "technologically impossible to keep going" path).
    s.reset()
    r = s.check(act(), vstate(speed=5.0), perc(vis_red=True, vis_red_d=10.0))
    assert r.vetoed and r.rule_id == "R3" and r.brake == 0.6, r
    assert "vision" in r.reason, r
    print("R3 vision-red->stop          OK", r.reason)

    # R3 vision-red out of zone -> no veto (a red seen 60m away is not a stop).
    s.reset()
    r = s.check(act(), vstate(speed=5.0), perc(vis_red=True, vis_red_d=60.0))
    assert not r.vetoed, r
    print("R3 vision-red far -> pass    OK", r.reason)

    # R3 creep hold: slow at red -> light brake hold.
    r = s.check(act(), vstate(speed=0.5), perc(red=True, red_d=5.0))
    assert r.vetoed and r.rule_id == "R3" and r.brake == 0.3, r
    print("R3 creep hold                OK", r.reason)

    # R3 stale-red: held stopped at red > stale_red_s -> malfunctioning signal
    # -> degrade to all-way-stop (release brake, pass the driver's action
    # through, forward path still guarded by R1). Inject a stale hold ts to
    # simulate the bounded wait having elapsed.
    import time as _t
    s._red_hold_ts = _t.time() - (CFG.stale_red_s + 1.0)
    r = s.check(act(throttle=0.6), vstate(speed=0.0), perc(red=True, red_d=5.0))
    assert not r.vetoed and r.rule_id is None, r
    assert r.throttle == 0.6 and r.brake == 0.0, r
    print("R3 stale-red -> proceed      OK", r.reason)
    # R3 stale-red but forward blocked -> R1 has priority (hard brake) so the
    # car does NOT proceed into traffic even on a stale red.
    s._red_hold_ts = _t.time() - (CFG.stale_red_s + 1.0)
    r = s.check(act(throttle=0.6), vstate(speed=0.0),
                perc(fwd=2.0, red=True, red_d=5.0))
    assert r.vetoed and r.rule_id == "R1", r
    print("R3 stale-red +fwd blocked R1 OK", r.reason)

    # R7: junction + over cap -> cap speed (throttle 0, brake>0).
    s.reset()
    r = s.check(act(), vstate(speed=6.0, at_junction=True), perc(junction=True))
    assert r.vetoed and r.rule_id == "R7" and r.throttle == 0.0, r
    print("R7 junction cap              OK", r.reason)

    # R4: over posted limit -> cut throttle (no brake).
    s.reset()
    r = s.check(act(), vstate(speed=8.0), perc(lim=5.0, has_lim=True))  # 8>5.5
    assert r.vetoed and r.rule_id == "R4" and r.throttle == 0.0 and r.brake == 0.0, r
    print("R4 speedlimit cut            OK", r.reason)

    # R6: yield + obstacle within yield_dist -> brake.
    s.reset()
    r = s.check(act(), vstate(speed=5.0), perc(yld=True, fwd=8.0))
    assert r.vetoed and r.rule_id == "R6" and r.brake == 0.6, r
    print("R6 yield->stop               OK", r.reason)

    # R8: perception stale -> fail-safe (override_steer True, full brake).
    s.reset()
    s._last_good_steer = 0.2  # pretend a prior good steer
    r = s.check(act(steer=-0.5), vstate(speed=4.0, age=2.0, has_lidar=True),
                perc())
    assert r.vetoed and r.rule_id == "R8" and r.override_steer and r.steer == 0.2, r
    print("R8 perception-loss stop      OK", r.reason)

    # R8 persists: still moving, perception back for one frame -> stays failsafe.
    r = s.check(act(steer=0.0), vstate(speed=3.0, age=0.0, has_lidar=True),
                perc())
    assert r.vetoed and r.rule_id == "R8", r
    print("R8 persists until stopped    OK", r.reason)

    # Pass-through: nothing unsafe -> driver action unchanged.
    s.reset()
    r = s.check(act(steer=0.1, throttle=0.4, brake=0.0),
                vstate(speed=4.0), perc())
    assert not r.vetoed and r.throttle == 0.4 and r.steer == 0.1, r
    print("pass-through                 OK", r.reason)

    # R2 sticky latch (2026-10-18): the permanent-stop-at-stop-sign bug.
    # Car serves a stop sign (latches served), then stop_sign_dist FLICKERS
    # out-of-zone momentarily (a direct-on sign is noisy at close range) then
    # comes back in-zone. The OLD unconditional reset re-armed the latch, so
    # the back-in-zone frame re-fired "stop sign ahead -> stop" -> re-latch ->
    # reset -> re-brake ... = permanent stop. The sticky window must NOT reset
    # on the flicker, so the back-in-zone frame falls through (proceed), not
    # re-brake. Built with stop_sticky_s=5 so a time.monotonic mock isn't needed
    # for the flicker step (0s elapsed << 5s).
    s.reset()
    import time as _t
    r = s.check(act(), vstate(speed=5.0), perc(stop=5.0))          # approach -> brake
    assert r.vetoed and r.rule_id == "R2", r
    r = s.check(act(), vstate(speed=0.1), perc(stop=4.5))          # stop -> latch served
    assert s._stop_served, "served latch should set on stop"
    _served_ts = s._stop_served_ts
    # flicker: sign momentarily out of zone, immediately (0s elapsed) -> NO reset
    r = s.check(act(), vstate(speed=0.2), perc(stop=99.0))         # flicker out-of-zone
    assert s._stop_served, "sticky: flicker must NOT reset the latch"
    assert s._stop_served_ts == _served_ts, "sticky: served_ts must not move on flicker"
    # back in-zone, still within dwell? dwell=1s, ~0s elapsed -> hold brake (dwell)
    # but NOT a fresh "stop sign ahead -> stop" (that path is the re-brake cycle).
    r = s.check(act(), vstate(speed=0.2), perc(stop=4.0))          # back in-zone
    assert s._stop_served, "still served after re-entering zone"
    print("R2 sticky flicker (no reset) OK", r.reason)

    # R2 sticky expiry: after the sticky window, an out-of-zone frame DOES reset,
    # so a genuinely new stop sign encountered later is treated as a new stop.
    s._stop_served_ts = _t.time() - (CFG.stop_sticky_s + 1.0)      # fast-forward past window
    r = s.check(act(), vstate(speed=0.2), perc(stop=99.0))         # out-of-zone, post-window
    assert not s._stop_served, "sticky window elapsed -> latch should reset"
    print("R2 sticky expiry -> reset    OK", r.reason)

    print("\n== ALL RULE SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
