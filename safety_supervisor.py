"""AI-independent rule-based safety supervisor for the CARLA driving agent.

This is the "fail-safe plan" -- a hard veto layer that runs every control step
BEFORE the driver's proposed action reaches the wheels. It can ONLY veto
(brake / cut-throttle / force-stop / hold-steer); it NEVER proposes an action.
Independent of the PPO policy so a policy glitch cannot cause an unsafe action.
This is the candidate code for a later AUTOSAR Adaptive + MISRA C++ port (see
SAFETY_CASE.md for the rule -> requirement -> safety-goal traceability).

MISRA-portable style (so the C++ port is mechanical):
  * frozen dataclasses for all inputs/outputs/config  -> C++ POD structs
  * an explicit if/elif rule ladder (no dict-dispatch) -> C++ switch
  * NO try/except in the rule path -- anomalies route to the R8 fail-safe stop
  * all mutable state is bounded class members (a couple of latches + one
    dwell timestamp); no unbounded collections, no heap-after-init
  * pure rule helpers with documented latch side effects
  * thresholds read from a frozen SafetyConfig (no magic numbers inline)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


# --------------------------------------------------------------------------- #
# Rule / safety-requirement catalog (traceability -> SAFETY_CASE.md)
# --------------------------------------------------------------------------- #
# Each rule R<n> maps to a safety requirement SR<n> and an ASIL-D safety goal.
# ASIL-D is the TARGET for the later certified port; this Python is the
# candidate, NOT a certified artifact.
RULES = (
    # (rule_id, name, sr_id, safety_goal, asil_target)
    ("R1", "collision_imminent",   "SR1", "prevent forward collision",            "ASIL-D"),
    ("R2", "stop_sign_obey",       "SR2", "obey mandatory stop",                  "ASIL-D"),
    ("R3", "red_light_obey",       "SR3", "obey traffic signal",                  "ASIL-D"),
    ("R4", "speed_limit_obey",     "SR4", "obey posted speed limit",              "ASIL-B"),
    ("R5", "speed_bump_negotiate", "SR5", "negotiate road hazards at safe speed", "ASIL-A"),
    ("R6", "yield_give_way",       "SR6", "give way at intersections",            "ASIL-B"),
    ("R7", "junction_slow",        "SR7", "cautious junction traversal",          "ASIL-B"),
    ("R8", "perception_loss_safe_stop", "SR8", "safe stop on perception loss (no "
                                             "single point of failure)",           "ASIL-D"),
)


# --------------------------------------------------------------------------- #
# Frozen data types (-> C++ POD structs in the AUTOSAR Adaptive port)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SafetyConfig:
    """Frozen threshold set. Built once from the env's cfg dict."""
    d_brake: float               # m: forward obstacle closer than this -> R1 hard brake
    ttc_min: float               # s: time-to-collision below this -> R1 hard brake
    stop_zone: float             # m: stop sign within this -> R2 force stop
    stop_dwell: float            # s: hold brake after a confirmed stop before releasing
    stop_sticky_s: float         # s (2026-10-18): STICKY R2 latch. Once served a
                                 # stop sign, keep _stop_served sticky for this
                                 # many seconds even if stop_sign_dist flickers
                                 # out-of-zone (a direct-on sign's detection angle
                                 # is noisy at close range). The OLD unconditional
                                 # reset on out-of-zone let the flicker reset the
                                 # latch, so the next in-zone frame re-fired "stop
                                 # sign ahead -> stop" -> re-latch -> reset ->
                                 # re-brake ... = permanent stop. Same latch-on-noise
                                 # class as the dead steer-jitter / dead-red bugs.
                                 # After the sticky window a new in-zone sign is
                                 # treated as a new stop (signs are >this apart on
                                 # any real road at low speed).
    red_zone: float              # m: red light within this -> R3 force stop
    red_creep: float             # m/s: creep allowed while held at red
    stale_red_s: float           # s: held at a stopped red longer than this -> the
                                 # signal is treated as malfunctioning and R3
                                 # degrades to the all-way-stop doctrine (release
                                 # the brake, let the driver proceed; R1 still
                                 # guards the forward path). Bounds the deadlock a
                                 # stuck/pre-trigger CARLA light would otherwise
                                 # hold indefinitely (a real red is far shorter).
    speedlim_slack: float        # m/s over the posted limit before R4 cuts throttle
    bump_cap: float              # m/s: speed-bump rule caps speed to this (R5)
    yield_dist: float           # m: yield + obstacle within this -> R6 brake
    perception_timeout: float    # s: no fresh perception past this -> R8 fail-safe
    junction_speed_cap: float    # m/s: junction rule caps speed to this (R7)

    @staticmethod
    def from_cfg(cfg: dict) -> "SafetyConfig":
        return SafetyConfig(
            d_brake=float(cfg["safety_d_brake"]),
            ttc_min=float(cfg["safety_ttc_min"]),
            stop_zone=float(cfg["safety_stop_zone"]),
            stop_dwell=float(cfg["safety_stop_dwell"]),
            stop_sticky_s=float(cfg.get("safety_stop_sticky_s", 5.0)),
            red_zone=float(cfg["safety_red_zone"]),
            red_creep=float(cfg["safety_red_creep"]),
            stale_red_s=float(cfg["safety_stale_red_s"]),
            speedlim_slack=float(cfg["safety_speedlim_slack"]),
            bump_cap=float(cfg["safety_bump_cap"]),
            yield_dist=float(cfg["safety_yield_dist"]),
            perception_timeout=float(cfg["safety_perception_timeout"]),
            junction_speed_cap=float(cfg["junction_speed_cap"]),
        )


@dataclass(frozen=True)
class VehicleState:
    """Ego state at the top of the step (fresh, pre-tick)."""
    speed_ms: float
    at_junction: bool
    perception_age_s: float       # seconds since the last fresh perception
    has_lidar: bool               # a lidar BEV exists for this step


@dataclass(frozen=True)
class PerceptionSnapshot:
    """One-step-stale perception stashed by the env (acceptable for a hard veto:
    the action is held across frame_skip ticks anyway)."""
    fwd_obstacle_dist_m: float    # nearest obstacle in the forward path cone (inf=none)
    stop_sign_dist_m: float       # nearest stop sign ahead (inf=none)
    red_light: bool               # latched focus light is red (ground-truth)
    red_light_dist_m: float       # metres to the focus light
    red_passed: bool              # ego has driven past the focus light
    active_speedlim_ms: float     # latched posted limit, m/s (0.0 if has_speedlim False)
    has_speedlim: bool            # a posted limit is active
    yield_sign: bool              # a yield sign is ahead
    bump_ahead: bool              # a speed bump is ahead (R5, via YOLO sign-reader)
    near_junction: bool           # ego at/approaching a junction
    vision_red: bool = False      # COCO YOLO vision-read red light (perception-honest:
                                  # the car STOPPED because it SAW red in pixels, not
                                  # because the sim whispered the state). False-positive
                                  # / missed-detection behaviour is bounded by stale_red_s.
    vision_red_dist_m: float = float("inf")  # metres to the vision red (inf = none seen)


@dataclass(frozen=True)
class SafeAction:
    """The supervisor's decision. If not vetoed, the driver's action passes
    through unchanged. If vetoed, the env writes these steer/throttle/brake
    instead. override_steer=False means 'keep the driver's proposed steer';
    True means 'hold the supervisor's steer' (only R8, on perception loss)."""
    steer: float
    throttle: float
    brake: float
    vetoed: bool
    override_steer: bool
    rule_id: Optional[str]
    reason: str


# --------------------------------------------------------------------------- #
# The supervisor
# --------------------------------------------------------------------------- #
class SafetySupervisor:
    """Stateful, deterministic, bounded. Holds a few latches + one dwell
    timestamp. check() is the single entry point -- the method that becomes the
    AUTOSAR Adaptive runnable in the C++ port."""

    def __init__(self, config: SafetyConfig) -> None:
        self.cfg = config
        # R2 stop-sign latch: served (stopped) at the current stop sign?
        self._stop_served: bool = False
        self._stop_served_ts: float = 0.0
        # R3 red-light hold latch: wall-clock time we FIRST started holding at a
        # stopped red (0.0 = not currently holding). Bounds the hold so a
        # stuck/malfunctioning signal cannot deadlock the car indefinitely.
        self._red_hold_ts: float = 0.0
        # R8 fail-safe: are we in the perception-loss safe-stop state?
        self._failsafe_active: bool = False
        # the last "good" steer to hold if we lose perception (R8).
        self._last_good_steer: float = 0.0

    def reset(self) -> None:
        """Clear all latches/timers for a new episode."""
        self._stop_served = False
        self._stop_served_ts = 0.0
        self._red_hold_ts = 0.0
        self._failsafe_active = False
        self._last_good_steer = 0.0

    # --- rule helpers (pure modulo documented latch side effects) ----------
    @staticmethod
    def _hard_brake(steer: float, rule_id: str, reason: str) -> SafeAction:
        """Full emergency brake; keep the driver's proposed steer."""
        return SafeAction(steer=steer, throttle=0.0, brake=1.0,
                          vetoed=True, override_steer=False,
                          rule_id=rule_id, reason=reason)

    @staticmethod
    def _brake_to_stop(steer: float, rule_id: str, reason: str) -> SafeAction:
        """Moderate brake to reach a stop; keep the driver's proposed steer.
        0.6 (not 1.0) to avoid wheel-lock skidding a light CARLA vehicle."""
        return SafeAction(steer=steer, throttle=0.0, brake=0.6,
                          vetoed=True, override_steer=False,
                          rule_id=rule_id, reason=reason)

    @staticmethod
    def _cap_speed(steer: float, cap: float, speed: float,
                   rule_id: str, reason: str) -> SafeAction:
        """Cut throttle + light proportional brake to ease speed down to cap."""
        excess = speed - cap
        brake = 0.0 if excess <= 0.0 else min(0.4, 0.1 * excess)
        return SafeAction(steer=steer, throttle=0.0, brake=brake,
                          vetoed=True, override_steer=False,
                          rule_id=rule_id, reason=reason)

    def _failsafe_stop(self, rule_id: str, reason: str) -> SafeAction:
        """R8 redundant secondary path: cut throttle, full brake, hold the last
        good steer -> safe stop. This is the ISO 26262 no-single-point-of-failure
        fallback that brings the car to a halt independent of perception."""
        return SafeAction(steer=self._last_good_steer, throttle=0.0, brake=1.0,
                          vetoed=True, override_steer=True,
                          rule_id=rule_id, reason=reason)

    # --- the runnable -----------------------------------------------------
    def check(self, proposed_action, vehicle: VehicleState,
              perception: PerceptionSnapshot) -> SafeAction:
        """Evaluate the driver's proposed action against the hard safety rules.
        Returns a SafeAction (vetoed or pass-through). Explicit if/elif ladder
        -> C++ switch in the port. No exception handling: any anomaly upstream
        routes here as a stale/inf perception, which R8 catches conservatively.
        """
        steer = float(proposed_action[0])
        throttle = float(proposed_action[1])
        brake = float(proposed_action[2])
        speed = vehicle.speed_ms

        # --- R8: perception loss (checked FIRST -- if perception is gone the
        # other rules' inputs are untrustworthy, and this is the redundant
        # safety path that must engage regardless of everything else). -------
        perception_lost = (vehicle.perception_age_s > self.cfg.perception_timeout
                            or not vehicle.has_lidar)
        if perception_lost:
            self._failsafe_active = True
        # track the last good steer only while perception is fresh and we are
        # not already in fail-safe (so the held steer on loss is a sane one).
        if not perception_lost and not self._failsafe_active:
            self._last_good_steer = steer
        if self._failsafe_active:
            # stay in fail-safe until perception is reliably back AND we have
            # nearly stopped (no snap-exit on a single fresh frame mid-failure).
            if (not perception_lost) and speed < 0.5:
                self._failsafe_active = False
            else:
                return self._failsafe_stop("R8", "perception loss -> safe stop")

        # --- R1: collision imminent (distance OR time-to-collision). -------
        if perception.fwd_obstacle_dist_m < self.cfg.d_brake:
            return self._hard_brake(steer, "R1", "forward obstacle < d_brake")
        if speed > 0.5:
            ttc = perception.fwd_obstacle_dist_m / speed
            if ttc < self.cfg.ttc_min:
                return self._hard_brake(steer, "R1", "TTC < ttc_min")

        # --- R2: stop sign (mandatory stop + dwell + release). -------------
        if perception.stop_sign_dist_m <= self.cfg.stop_zone:
            if not self._stop_served:
                if speed > 0.3:
                    return self._brake_to_stop(steer, "R2", "stop sign ahead -> stop")
                # reached a stop: latch served + start the dwell timer.
                self._stop_served = True
                self._stop_served_ts = time.time()
            else:
                # already served: hold brake through the dwell, then release.
                if (time.time() - self._stop_served_ts) < self.cfg.stop_dwell:
                    return self._brake_to_stop(steer, "R2", "stop sign dwell")
                # past the dwell -> fall through and let the driver proceed.
        else:
            # STICKY (2026-10-18): sign momentarily out of zone. Don't reset the
            # latch on a flicker -- a direct-on stop sign's detection bounces
            # across stop_zone at close range, and the old unconditional reset
            # here let the next in-zone frame re-fire "stop sign ahead -> stop"
            # -> re-latch -> reset -> re-brake ... = permanent stop. Only reset
            # once the sticky window has elapsed (we've had time to clear the
            # sign); a new in-zone sign after that is a new stop.
            if self._stop_served and \
               (time.time() - self._stop_served_ts) > self.cfg.stop_sticky_s:
                self._stop_served = False

        # --- R3: red light (latched focus light, not yet passed). ----------
        # Bounded hold: a signal held red while we are stopped longer than
        # stale_red_s is treated as malfunctioning (a real red is far shorter).
        # Deadlocking at a stuck signal is itself a hazard (rear-end / gridlock),
        # so after the bounded wait R3 degrades to the all-way-stop doctrine --
        # release the brake and let the driver proceed. R1 (checked above) still
        # guards the forward path, so this can only let the car move when the
        # way ahead is clear. SOTIF: the rule itself introduced the deadlock; the
        # timeout is the mitigation. A too-low threshold is self-correcting in
        # training (proceeding into a still-active red -> cross traffic -> R1 /
        # crash penalty re-teaches the stop), so the bound errs short on purpose.
        # R3 fires on EITHER source: the sim's ground-truth focus light OR the
        # COCO YOLO vision read. The vision path is the honest one for the pitch
        # ("the car stopped because it SAW the red in pixels"); the ground-truth
        # path is the reliable sim backstop. OR-ing them is strictly safer (stop
        # if EITHER says red). A vision false-positive that never clears is
        # bounded by stale_red_s below -> all-way-stop proceed (SOTIF mitigation).
        gt_red = (perception.red_light and not perception.red_passed
                  and perception.red_light_dist_m <= self.cfg.red_zone)
        vis_red = (perception.vision_red
                   and perception.vision_red_dist_m <= self.cfg.red_zone)
        if gt_red or vis_red:
            src = "vision red" if (vis_red and not gt_red) else (
                  "red light" if gt_red else "red light")
            if speed > self.cfg.red_creep:
                # approaching the line: brake to a stop. Not yet holding.
                self._red_hold_ts = 0.0
                return self._brake_to_stop(steer, "R3", f"{src} ahead -> stop")
            # stopped at the red: start / continue the bounded hold timer.
            if self._red_hold_ts == 0.0:
                self._red_hold_ts = time.time()
            held_s = time.time() - self._red_hold_ts
            if held_s < self.cfg.stale_red_s:
                # normal hold: light brake at the line while we wait for green.
                return SafeAction(steer=steer, throttle=0.0, brake=0.3,
                                  vetoed=True, override_steer=False,
                                  rule_id="R3", reason="red light creep hold")
            # STALE RED: held stopped at red > stale_red_s -> malfunctioning
            # signal. Release the hold and pass the driver's action through
            # (all-way-stop proceed). R1 guards the forward path; if anything is
            # ahead R1 has already hard-braked above and we never reach here.
            return SafeAction(steer=steer, throttle=throttle, brake=brake,
                              vetoed=False, override_steer=False,
                              rule_id=None, reason="stale red -> all-way-stop proceed")
        # red condition no longer met (light went green / we passed it / out of
        # range): clear the hold timer so the next red starts a fresh count.
        if self._red_hold_ts != 0.0:
            self._red_hold_ts = 0.0

        # --- R7: junction (hard-veto twin of the reward's junction term). --
        # Checked before R4/R6 since a junction caps speed regardless of the
        # posted limit.
        if perception.near_junction and speed > self.cfg.junction_speed_cap:
            return self._cap_speed(steer, self.cfg.junction_speed_cap, speed,
                                    "R7", "junction -> cap speed")

        # --- R4: speed limit (cut throttle when over the posted limit). ----
        if perception.has_speedlim and speed > (
                perception.active_speedlim_ms + self.cfg.speedlim_slack):
            return SafeAction(steer=steer, throttle=0.0, brake=0.0,
                              vetoed=True, override_steer=False,
                              rule_id="R4", reason="over posted limit -> cut throttle")

        # --- R5: speed bump. LIVE via the YOLO26x sign-reader (best.pt) feeding
        # bump_ahead in the env's perception snapshot. Caps speed to bump_cap.
        if perception.bump_ahead and speed > self.cfg.bump_cap:
            return self._cap_speed(steer, self.cfg.bump_cap, speed,
                                    "R5", "speed bump -> cap speed")

        # --- R6: yield (yield sign + something approaching within yield_dist).
        if perception.yield_sign and perception.fwd_obstacle_dist_m < self.cfg.yield_dist:
            return self._brake_to_stop(steer, "R6", "yield + cross traffic -> stop")

        # --- No veto: pass the driver's proposed action through unchanged. --
        return SafeAction(steer=steer, throttle=throttle, brake=brake,
                          vetoed=False, override_steer=False,
                          rule_id=None, reason="pass-through")
