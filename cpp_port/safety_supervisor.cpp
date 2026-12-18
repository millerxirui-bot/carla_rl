/**
 * @file safety_supervisor.cpp
 * @brief Candidate MISRA-C++-shaped port of safety_supervisor.py (R1-R8).
 *
 * STATUS: CANDIDATE, NOT CERTIFIED, NOT YET MISRA-CHECKER-VERIFIED.
 *
 * 1:1 behavioural port of the Python safety_supervisor.check() ladder. The
 * rule order and every threshold comparison match the Python exactly; see
 * porting_notes.md for the line-by-line traceability table. The only faithful
 * deviation is the injected `now_s` wall-clock parameter (D1) -- the Python
 * reads time.time() inline; the C++ takes the time as an argument so the
 * safety path has no hidden time dependency and is unit-testable without a
 * clock mock.
 */
#include "safety_supervisor.hpp"

#include <cstdio>   // std::snprintf
#include <cstring>  // std::strncpy

namespace safety {

// --------------------------------------------------------------------------- //
// rule id label
// --------------------------------------------------------------------------- //
const char* rule_id_label(RuleId id) noexcept {
    switch (id) {
        case RuleId::R1: return "R1";
        case RuleId::R2: return "R2";
        case RuleId::R3: return "R3";
        case RuleId::R4: return "R4";
        case RuleId::R5: return "R5";
        case RuleId::R6: return "R6";
        case RuleId::R7: return "R7";
        case RuleId::R8: return "R8";
        case RuleId::None: // fall through
        default:          break;
    }
    return "None";
}

// --------------------------------------------------------------------------- //
// constructor / reset
// --------------------------------------------------------------------------- //
SafetySupervisor::SafetySupervisor(const SafetyConfig& config) noexcept
    : cfg_(config),
      stop_served_(false),
      stop_served_ts_(0.0),
      red_hold_ts_(0.0),
      failsafe_active_(false),
      last_good_steer_(0.0) {
}

void SafetySupervisor::reset() noexcept {
    stop_served_      = false;
    stop_served_ts_   = 0.0;
    red_hold_ts_      = 0.0;
    failsafe_active_  = false;
    last_good_steer_  = 0.0;
}

// --------------------------------------------------------------------------- //
// private helpers (mirror the Python @staticmethod helpers)
// --------------------------------------------------------------------------- //
void SafetySupervisor::set_reason_(SafeAction& out, const char* reason) noexcept {
    // Fixed-buffer copy, always null-terminated, never overflows.
    std::strncpy(out.reason, reason, sizeof(out.reason) - 1U);
    out.reason[sizeof(out.reason) - 1U] = '\0';
}

SafeAction SafetySupervisor::hard_brake_(double steer, RuleId rule_id,
                                          const char* reason) const noexcept {
    // Full emergency brake; keep the driver's proposed steer.
    SafeAction out;
    out.steer         = steer;
    out.throttle      = 0.0;
    out.brake         = 1.0;
    out.vetoed        = true;
    out.override_steer= false;
    out.rule_id       = rule_id;
    set_reason_(out, reason);
    return out;
}

SafeAction SafetySupervisor::brake_to_stop_(double steer, RuleId rule_id,
                                            const char* reason) const noexcept {
    // Moderate brake to reach a stop; keep the driver's proposed steer.
    // 0.6 (not 1.0) to avoid wheel-lock skidding a light CARLA vehicle.
    SafeAction out;
    out.steer         = steer;
    out.throttle      = 0.0;
    out.brake         = 0.6;
    out.vetoed        = true;
    out.override_steer= false;
    out.rule_id       = rule_id;
    set_reason_(out, reason);
    return out;
}

SafeAction SafetySupervisor::cap_speed_(double steer, double cap, double speed,
                                        RuleId rule_id,
                                        const char* reason) const noexcept {
    // Cut throttle + light proportional brake to ease speed down to cap.
    double excess = speed - cap;
    double brake  = (excess <= 0.0) ? 0.0 :
                    ((0.1 * excess) < 0.4 ? (0.1 * excess) : 0.4);
    SafeAction out;
    out.steer         = steer;
    out.throttle      = 0.0;
    out.brake         = brake;
    out.vetoed        = true;
    out.override_steer= false;
    out.rule_id       = rule_id;
    set_reason_(out, reason);
    return out;
}

SafeAction SafetySupervisor::failsafe_stop_(RuleId rule_id,
                                            const char* reason) const noexcept {
    // R8 redundant secondary path: cut throttle, full brake, hold the last
    // good steer -> safe stop. ISO 26262 no-single-point-of-failure fallback.
    SafeAction out;
    out.steer         = last_good_steer_;
    out.throttle      = 0.0;
    out.brake         = 1.0;
    out.vetoed        = true;
    out.override_steer= true;
    out.rule_id       = rule_id;
    set_reason_(out, reason);
    return out;
}

// --------------------------------------------------------------------------- //
// the runnable -- 1:1 with Python SafetySupervisor.check()
// --------------------------------------------------------------------------- //
SafeAction SafetySupervisor::check(const double proposed_action[3],
                                   const VehicleState& vehicle,
                                   const PerceptionSnapshot& perception,
                                   double now_s) noexcept {
    const double steer    = proposed_action[0];
    const double throttle = proposed_action[1];
    const double brake    = proposed_action[2];
    const double speed    = vehicle.speed_ms;

    // --- R8: perception loss (checked FIRST). -------------------------------
    const bool perception_lost =
        (vehicle.perception_age_s > cfg_.perception_timeout) ||
        (!vehicle.has_lidar);
    if (perception_lost) {
        failsafe_active_ = true;
    }
    // track the last good steer only while perception is fresh and we are
    // not already in fail-safe (so the held steer on loss is a sane one).
    if (!perception_lost && !failsafe_active_) {
        last_good_steer_ = steer;
    }
    if (failsafe_active_) {
        // stay in fail-safe until perception is reliably back AND we have
        // nearly stopped (no snap-exit on a single fresh frame mid-failure).
        if ((!perception_lost) && (speed < 0.5)) {
            failsafe_active_ = false;
        } else {
            return failsafe_stop_(RuleId::R8,
                                  "perception loss -> safe stop");
        }
    }

    // --- R1: collision imminent (distance OR time-to-collision). -----------
    if (perception.fwd_obstacle_dist_m < cfg_.d_brake) {
        return hard_brake_(steer, RuleId::R1, "forward obstacle < d_brake");
    }
    if (speed > 0.5) {
        const double ttc = perception.fwd_obstacle_dist_m / speed;
        if (ttc < cfg_.ttc_min) {
            return hard_brake_(steer, RuleId::R1, "TTC < ttc_min");
        }
    }

    // --- R2: stop sign (mandatory stop + dwell + release). ------------------
    if (perception.stop_sign_dist_m <= cfg_.stop_zone) {
        if (!stop_served_) {
            if (speed > 0.3) {
                return brake_to_stop_(steer, RuleId::R2,
                                      "stop sign ahead -> stop");
            }
            // reached a stop: latch served + start the dwell timer.
            stop_served_    = true;
            stop_served_ts_ = now_s;
        } else {
            // already served: hold brake through the dwell, then release.
            if ((now_s - stop_served_ts_) < cfg_.stop_dwell) {
                return brake_to_stop_(steer, RuleId::R2, "stop sign dwell");
            }
            // past the dwell -> fall through and let the driver proceed.
        }
    } else {
        // STICKY: sign momentarily out of zone. Don't reset the latch on a
        // flicker (direct-on stop sign's detection bounces across stop_zone
        // at close range). Only reset once the sticky window has elapsed;
        // a new in-zone sign after that is a new stop.
        if (stop_served_ &&
            ((now_s - stop_served_ts_) > cfg_.stop_sticky_s)) {
            stop_served_ = false;
        }
    }

    // --- R3: red light (latched focus light, not yet passed). --------------
    const bool gt_red =
        (perception.red_light && !perception.red_passed &&
         perception.red_light_dist_m <= cfg_.red_zone);
    const bool vis_red =
        (perception.vision_red &&
         perception.vision_red_dist_m <= cfg_.red_zone);
    if (gt_red || vis_red) {
        // src: "vision red" only when vision-only; otherwise "red light".
        const char* src = ((vis_red && !gt_red) ? "vision red" : "red light");
        if (speed > cfg_.red_creep) {
            // approaching the line: brake to a stop. Not yet holding.
            red_hold_ts_ = 0.0;
            // Python builds the reason with an f-string: f"{src} ahead -> stop".
            char reason[64];
            std::snprintf(reason, sizeof(reason), "%s ahead -> stop", src);
            return brake_to_stop_(steer, RuleId::R3, reason);
        }
        // stopped at the red: start / continue the bounded hold timer.
        if (red_hold_ts_ == 0.0) {
            red_hold_ts_ = now_s;
        }
        const double held_s = now_s - red_hold_ts_;
        if (held_s < cfg_.stale_red_s) {
            // normal hold: light brake at the line while we wait for green.
            SafeAction out;
            out.steer         = steer;
            out.throttle      = 0.0;
            out.brake         = 0.3;
            out.vetoed        = true;
            out.override_steer= false;
            out.rule_id       = RuleId::R3;
            set_reason_(out, "red light creep hold");
            return out;
        }
        // STALE RED: held stopped at red > stale_red_s -> malfunctioning
        // signal. Release the hold and pass the driver's action through
        // (all-way-stop proceed). R1 guards the forward path.
        SafeAction out;
        out.steer         = steer;
        out.throttle      = throttle;
        out.brake         = brake;
        out.vetoed        = false;
        out.override_steer= false;
        out.rule_id       = RuleId::None;
        set_reason_(out, "stale red -> all-way-stop proceed");
        return out;
    }
    // red condition no longer met: clear the hold timer so the next red
    // starts a fresh count.
    if (red_hold_ts_ != 0.0) {
        red_hold_ts_ = 0.0;
    }

    // --- R7: junction (hard-veto twin of the reward's junction term). ------
    // Checked before R4/R6 since a junction caps speed regardless of the
    // posted limit.
    if (perception.near_junction && (speed > cfg_.junction_speed_cap)) {
        return cap_speed_(steer, cfg_.junction_speed_cap, speed,
                          RuleId::R7, "junction -> cap speed");
    }

    // --- R4: speed limit (cut throttle when over the posted limit). --------
    if (perception.has_speedlim &&
        (speed > (perception.active_speedlim_ms + cfg_.speedlim_slack))) {
        SafeAction out;
        out.steer         = steer;
        out.throttle      = 0.0;
        out.brake         = 0.0;
        out.vetoed        = true;
        out.override_steer= false;
        out.rule_id       = RuleId::R4;
        set_reason_(out, "over posted limit -> cut throttle");
        return out;
    }

    // --- R5: speed bump. Caps speed to bump_cap. ---------------------------
    if (perception.bump_ahead && (speed > cfg_.bump_cap)) {
        return cap_speed_(steer, cfg_.bump_cap, speed,
                          RuleId::R5, "speed bump -> cap speed");
    }

    // --- R6: yield (yield sign + something approaching within yield_dist). -
    if (perception.yield_sign &&
        (perception.fwd_obstacle_dist_m < cfg_.yield_dist)) {
        return brake_to_stop_(steer, RuleId::R6,
                              "yield + cross traffic -> stop");
    }

    // --- No veto: pass the driver's proposed action through unchanged. -----
    SafeAction out;
    out.steer         = steer;
    out.throttle      = throttle;
    out.brake         = brake;
    out.vetoed        = false;
    out.override_steer= false;
    out.rule_id       = RuleId::None;
    set_reason_(out, "pass-through");
    return out;
}

}  // namespace safety
