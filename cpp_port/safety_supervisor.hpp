/**
 * @file safety_supervisor.hpp
 * @brief Candidate MISRA-C++-shaped port of safety_supervisor.py (R1-R8).
 *
 * STATUS: CANDIDATE, NOT CERTIFIED, NOT YET MISRA-CHECKER-VERIFIED.
 *
 * This is a 1:1 behavioural port of the pure-Python safety supervisor that
 * acts as the AI-independent hard-veto layer for the CARLA driving agent. The
 * Python file is the executable specification; this header + its .cpp reproduce
 * its behaviour faithfully. See porting_notes.md for the Python<->C++
 * traceability table and the list of faithful deviations.
 *
 * MISRA-shape (target, not yet checker-verified):
 *   - fixed-width integer types (std::uint8_t etc.) via <cstdint>;
 *   - POD structs for all inputs/outputs/config (no vtable, no heap on the hot
 *     path; SafeAction carries fixed-size char arrays, not std::string);
 *   - explicit if/else ladder preserving the Python rule order R8->R1->R2->
 *     R3->R7->R4->R5->R6->pass-through (see porting_notes.md);
 *   - no exceptions in the rule path (nothrow; an upstream anomaly arrives as
 *     a stale / sentinel perception and is caught conservatively by R8);
 *   - no dynamic allocation in check() (all outputs are stack PODs);
 *   - namespace + include guards (no #pragma once, per MISRA preference).
 *
 * The Python check() reads wall-clock time via time.time() inline for the R2
 * dwell / sticky latch and the R3 stale-red timer. A hidden time dependency is
 * not acceptable in a safety path (and is untestable without a clock mock), so
 * the C++ port injects the current time as a `double now_s` parameter to
 * check(). This is a faithful, documented deviation (see porting_notes.md D1).
 */
#ifndef SAFETY_SUPERVISOR_HPP
#define SAFETY_SUPERVISOR_HPP

#include <cstdint>

namespace safety {

// --------------------------------------------------------------------------- //
// Constants
// --------------------------------------------------------------------------- //
/// Sentinel for "no obstacle / no stop sign / no vision red seen" (mirrors the
/// Python float("inf")). Using an explicit named constant rather than raw
/// std::numeric_limits in the rule path keeps the magic number out of the
/// decision ladder (MISRA-style).
constexpr double kNoObstacleDist = 1.0e18;  // effectively +inf for range tests

// --------------------------------------------------------------------------- //
// Rule id enum (mirrors Python's rule_id string "R1".."R8"/None)
// --------------------------------------------------------------------------- //
enum class RuleId : std::uint8_t {
    None = 0U,
    R1   = 1U,
    R2   = 2U,
    R3   = 3U,
    R4   = 4U,
    R5   = 5U,
    R6   = 6U,
    R7   = 7U,
    R8   = 8U
};

/// Null-terminated C-string label for a rule id ("R1".."R8" or "None").
/// Returned pointer is to a static literal; safe to copy into a buffer.
const char* rule_id_label(RuleId id) noexcept;

// --------------------------------------------------------------------------- //
// Frozen threshold set (mirrors Python SafetyConfig frozen dataclass).
// --------------------------------------------------------------------------- //
struct SafetyConfig {
    double d_brake;            // m: forward obstacle closer than this -> R1 hard brake
    double ttc_min;            // s: time-to-collision below this -> R1 hard brake
    double stop_zone;          // m: stop sign within this -> R2 force stop
    double stop_dwell;         // s: hold brake after a confirmed stop before releasing
    double stop_sticky_s;      // s: sticky R2 latch window (see porting_notes R2-sticky)
    double red_zone;           // m: red light within this -> R3 force stop
    double red_creep;          // m/s: creep allowed while held at red
    double stale_red_s;        // s: held at a stopped red longer than this -> R3 degrade
    double speedlim_slack;     // m/s over the posted limit before R4 cuts throttle
    double bump_cap;           // m/s: speed-bump rule caps speed to this (R5)
    double yield_dist;         // m: yield + obstacle within this -> R6 brake
    double perception_timeout; // s: no fresh perception past this -> R8 fail-safe
    double junction_speed_cap; // m/s: junction rule caps speed to this (R7)
};

// --------------------------------------------------------------------------- //
// Ego state at the top of the step (mirrors Python VehicleState).
// --------------------------------------------------------------------------- //
struct VehicleState {
    double speed_ms;          // m/s
    bool    at_junction;      // ego at/approaching a junction
    double  perception_age_s; // seconds since the last fresh perception
    bool    has_lidar;        // a lidar BEV exists for this step
};

// --------------------------------------------------------------------------- //
// One-step-stale perception stash (mirrors Python PerceptionSnapshot).
// --------------------------------------------------------------------------- //
struct PerceptionSnapshot {
    double fwd_obstacle_dist_m; // nearest obstacle in the forward path cone (kNoObstacleDist=none)
    double stop_sign_dist_m;    // nearest stop sign ahead (kNoObstacleDist=none)
    bool   red_light;            // latched focus light is red (ground-truth)
    double red_light_dist_m;    // metres to the focus light
    bool   red_passed;          // ego has driven past the focus light
    double active_speedlim_ms;  // latched posted limit, m/s (0.0 if has_speedlim false)
    bool   has_speedlim;        // a posted limit is active
    bool   yield_sign;          // a yield sign is ahead
    bool   bump_ahead;          // a speed bump is ahead (R5)
    bool   near_junction;       // ego at/approaching a junction
    bool   vision_red;          // COCO YOLO vision-read red light
    double vision_red_dist_m;   // metres to the vision red (kNoObstacleDist=none)
};

// --------------------------------------------------------------------------- //
// The supervisor's decision (mirrors Python SafeAction).
//
// rule_id is a typed enum (not a string) for MISRA-shape; rule_id_label()
// converts it. reason is a fixed 64-byte buffer (no heap, no std::string on the
// hot path). override_steer=false means "keep the driver's proposed steer";
// true means "hold the supervisor's steer" (only R8).
// --------------------------------------------------------------------------- //
struct SafeAction {
    double  steer;
    double  throttle;
    double  brake;
    bool    vetoed;
    bool    override_steer;
    RuleId  rule_id;
    char    reason[64];  // null-terminated reason string
};

// --------------------------------------------------------------------------- //
// The supervisor (stateful, deterministic, bounded).
//
// Holds the same bounded mutable state as the Python class: two latches
// (_stop_served, _failsafe_active), one last-good steer, and two wall-clock
// timestamps (_stop_served_ts, _red_hold_ts). reset() clears them per episode.
// check() is the single entry point -- the method that becomes the AUTOSAR
// Adaptive runnable.
// --------------------------------------------------------------------------- //
class SafetySupervisor {
public:
    /// Construct with a frozen threshold set (mirrors __init__(config)).
    explicit SafetySupervisor(const SafetyConfig& config) noexcept;

    /// Clear all latches/timers for a new episode (mirrors reset()).
    void reset() noexcept;

    /// Evaluate the driver's proposed action against the hard safety rules.
    /// now_s is the injected wall-clock time in seconds (see porting_notes D1).
    /// proposed_action[0]=steer,[1]=throttle,[2]=brake (3-element array).
    /// NOT const: check() mutates the R2/R3/R8 latches (mirrors Python).
    SafeAction check(const double proposed_action[3],
                     const VehicleState& vehicle,
                     const PerceptionSnapshot& perception,
                     double now_s) noexcept;

    // --- accessors used by the test harness to mirror Python's introspection ---
    bool   stop_served() const noexcept { return stop_served_; }
    double stop_served_ts() const noexcept { return stop_served_ts_; }
    double red_hold_ts() const noexcept { return red_hold_ts_; }
    bool   failsafe_active() const noexcept { return failsafe_active_; }
    double last_good_steer() const noexcept { return last_good_steer_; }

    // --- test-harness mutators (mirror the Python tests' direct latch poking,
    //     e.g. s._red_hold_ts = ... and s._last_good_steer = ...). Production
    //     code must NOT call these; they exist only so the C++ test harness can
    //     inject stale-timer states identically to the Python golden tests. ---
    void set_red_hold_ts_for_test(double ts) noexcept { red_hold_ts_ = ts; }
    void set_stop_served_ts_for_test(double ts) noexcept { stop_served_ts_ = ts; }
    void set_last_good_steer_for_test(double s) noexcept { last_good_steer_ = s; }

private:
    SafetyConfig cfg_;  // frozen-by-convention (no mutator exposed)

    // R2 stop-sign latch
    bool   stop_served_;
    double stop_served_ts_;
    // R3 red-light hold timer
    double red_hold_ts_;
    // R8 fail-safe
    bool   failsafe_active_;
    double last_good_steer_;

    // --- rule helpers (pure modulo documented latch side effects). The
    //     Python helpers are @staticmethod; here they are private member fns
    //     because _failsafe_stop reads _last_good_steer. ---
    SafeAction hard_brake_(double steer, RuleId rule_id,
                           const char* reason) const noexcept;
    SafeAction brake_to_stop_(double steer, RuleId rule_id,
                              const char* reason) const noexcept;
    SafeAction cap_speed_(double steer, double cap, double speed,
                          RuleId rule_id, const char* reason) const noexcept;
    SafeAction failsafe_stop_(RuleId rule_id, const char* reason) const noexcept;

    /// Copy a reason string into a SafeAction's fixed buffer (no heap).
    static void set_reason_(SafeAction& out, const char* reason) noexcept;
};

}  // namespace safety

#endif  // SAFETY_SUPERVISOR_HPP
