"""Rule-based expert driver for behavior-cloning demonstrations.

The "imitation" expert: a deterministic, correct CARLA driver that exhibits
exactly the human-driving behaviors the user asked the policy to learn:
  - stops at red lights (gradual brake to a halt)
  - stops at stop signs (then proceeds)
  - does NOT drive too fast (cruise below speed_cap; creeps at junctions;
    obeys perceived speed-limit signs)
  - stays in its lane (waypoint-relative PD steer)
  - does not drive into obstacles (forward-gap brake)

This is IN-DOMAIN imitation: the demos are (CARLA obs -> CARLA expert action),
so the obs distribution matches what the 61M PPO's perception branch was
trained on. That is the key difference from the earlier comma2k19 human-BC
attempt, which DESTROYED the RGB prior because real dashcam RGB is out-of-
distribution for a CARLA-trained perception branch. Here there is no domain
shift, so full-backbone BC is safe (no prior destruction).

The expert's BASE action is fed to env.step(); the env's narrow shields
(lane-keep / traffic-control / emergency-brake) then correct it, and the
POST-SHIELD action is what we record as the BC target -- so the policy learns
to internalise the shield behaviour (stop at red, hold lane, don't crash)
rather than depending on the shields at inference time.

No reward is involved anywhere -> nothing to game (the whole point of switching
to imitation: kill the sit-to-survive / coast-to-survive exploit class).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


class ExpertDriver:
    """Deterministic rule-based CARLA driver. act(env) -> (steer, throttle, brake)."""

    def __init__(self,
                 cruise_speed: float = 7.0,     # m/s target on open road (user: "a bit too slow -> make it faster"; 7 m/s ~= 25 km/h, brisk town speed)
                 junction_speed: float = 3.0,  # m/s creep at junctions (lowered 3.5->3.0 for turn safety)
                 steer_k_lat: float = 1.0,     # per m of lateral offset (toward centre)
                 steer_k_head: float = 1.6,    # per rad of heading error (toward lane fwd)
                 steer_k_pursuit: float = 1.6, # per rad of heading error to the route TARGET waypoint (pure-pursuit turn select)
                 headway_brake_dist: float = 4.0,   # m: forward obstacle closer -> brake
                 headway_soft_dist: float = 9.0,    # m: start easing throttle
                 red_brake_zone: float = 18.0,     # m: latched red closer -> brake to stop
                 red_creep: float = 1.0,            # m/s creep toward the stop line (not a dead stop mid-zone)
                 stop_zone: float = 10.0,           # m: stop sign closer -> stop
                 ):
        self.cruise = cruise_speed
        self.junction_speed = junction_speed
        self.k_lat = steer_k_lat
        self.k_head = steer_k_head
        self.k_pursuit = steer_k_pursuit
        self.headway_brake = headway_brake_dist
        self.headway_soft = headway_soft_dist
        self.red_zone = red_brake_zone
        self.red_creep = red_creep
        self.stop_zone = stop_zone

    # ---- helpers reading the env's stashed perception/state (all one-step
    # fresh because act() is called AFTER _get_obs in the previous step's
    # tail; for the FIRST action we fall back to safe zeros). ----------
    @staticmethod
    def _speed(env) -> float:
        try:
            v = env._ego.get_velocity()
            return math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
        except Exception:
            return 0.0

    @staticmethod
    def _fwd_obstacle(env) -> float:
        try:
            d = env._forward_obstacle_distance()
            return float(d) if d == d else float("inf")  # nan guard
        except Exception:
            return float("inf")

    def act(self, env) -> Tuple[float, float, float]:
        """Return the expert's BASE action (steer, throttle, brake) in [-1,1]x[0,1]x[0,1]."""
        cfg = getattr(env, "cfg", {})
        speed = self._speed(env)
        lat = float(getattr(env, "_lateral", 0.0) or 0.0)
        head = float(getattr(env, "_heading_err", 0.0) or 0.0)
        near_j = bool(getattr(env, "_near_junction", False))
        obs_d = self._fwd_obstacle(env)
        tl_red = bool(getattr(env, "_tl_focus_red", False))
        tl_dist = float(getattr(env, "_tl_focus_dist", 0.0) or 0.0)
        stop_d = getattr(env, "_near_stop_dist", None)
        stop_d = float(stop_d) if stop_d is not None else float("inf")
        stop_served = bool(getattr(env, "_tc_stop_served", False))
        speedlim = getattr(env, "_active_speedlim", None)
        # ROUTE FOLLOWING (L4 mission layer): the env stashes a signed turn
        # command (_route_command: 0=straight, +-1=full L/R, +-0.5=slight) +
        # the next route waypoint to aim at (_target_wp). At a junction with a
        # turn commanded, pure-pursuit the target waypoint so the expert takes
        # the CORRECT exit (left/right vs straight) per the planned route --
        # otherwise it just lane-follows and goes straight (the pre-route
        # behaviour). On open road / straight command, keep the lane PD.
        #
        # GUARD: route-following is INERT unless the env is in route mode
        # (cfg["use_route"] True AND the env exposes _route_command). When
        # inert, route_cmd=0.0 / target_wp=None -> turn_commanded is False ->
        # the expert falls back to pure PD lane-follow (the pre-route
        # behaviour), so the 12-state lane-follow policy is unaffected.
        if getattr(env, "cfg", {}).get("use_route") and hasattr(env, "_route_command"):
            route_cmd = float(getattr(env, "_route_command", 0.0) or 0.0)
            target_wp = getattr(env, "_target_wp", None)
        else:
            route_cmd = 0.0
            target_wp = None

        # ---- STEER: lane-follow PD by default; PURE-PURSUIT toward the route's
        # target waypoint when a turn is commanded at a junction. CARLA is
        # left-handed (x fwd, y right): atan2(fwd.x*ty - fwd.y*tx, fwd.x*tx +
        # fwd.y*ty) > 0  <=>  target is to the RIGHT of the nose -> steer right
        # (+), mirroring the lane heading_err sign so k_pursuit uses the same
        # polarity as k_head. ----
        steer = float(np.clip(-(self.k_lat * lat) + (self.k_head * head), -1.0, 1.0))
        turn_commanded = abs(route_cmd) >= 0.01 and near_j
        if turn_commanded and target_wp is not None:
            try:
                tf = env._ego.get_transform()
                fwd = tf.get_forward_vector()
                loc = tf.location
                tloc = target_wp.transform.location
                dx = tloc.x - loc.x
                dy = tloc.y - loc.y
                head_t = math.atan2(fwd.x * dy - fwd.y * dx,
                                     fwd.x * dx + fwd.y * dy)
                # pure-pursuit steer toward the target waypoint; slight turns
                # (|cmd|~0.5) get a proportionally gentler gain so we don't
                # overshoot a lane-change vs a full junction turn.
                gain = self.k_pursuit * (0.6 + 0.4 * abs(route_cmd))
                steer = float(np.clip(gain * head_t, -1.0, 1.0))
            except Exception:
                # fall back to lane PD if the target/transform read fails -- the
                # shields + lane-keep still keep the car on the road.
                pass

        # ---- target speed: open road < cap; creep at junctions; obey a seen
        # speed-limit sign (signs are km/h -> /3.6 to m/s). "don't drive too fast." -
        target = self.cruise
        if near_j:
            target = self.junction_speed
        if speedlim is not None:
            try:
                target = min(target, float(speedlim) / 3.6)
            except (TypeError, ValueError):
                pass

        # ---- decide stop vs go. Priority: red light > stop sign > obstacle. -
        brake = 0.0
        throttle = 0.0
        halt = False

        if tl_red and tl_dist < self.red_zone:
            # gradual brake to a halt as we approach the red (the user spec:
            # "brake over distance, come to a gradual halt"). Creep only when
            # still far; firm brake as the line nears.
            if tl_dist < 5.0:
                halt = True
            else:
                target = min(target, self.red_creep)
        elif (not stop_served) and stop_d < self.stop_zone:
            # stop sign: come to a halt at the line; the tc shield latches
            # served once stopped, then we proceed (handled next steps).
            if stop_d < 4.0:
                halt = True
            else:
                target = min(target, self.red_creep)
        elif obs_d < self.headway_brake:
            halt = True
        elif obs_d < self.headway_soft:
            target = min(target, max(0.0, target * (obs_d / self.headway_soft)))

        if halt:
            # firm-but-smooth brake to a stop; no throttle.
            throttle = 0.0
            brake = 0.8 if speed > 0.5 else 1.0
        else:
            # PI-ish throttle toward target; light brake if overshooting.
            err = target - speed
            throttle = float(np.clip(0.5 * err, 0.0, 1.0))
            if speed > target + 1.0:
                brake = float(np.clip(0.3 * (speed - target), 0.0, 0.5))
                throttle = 0.0

        steer = float(np.clip(steer, -1.0, 1.0))
        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake = float(np.clip(brake, 0.0, 1.0))
        return steer, throttle, brake
