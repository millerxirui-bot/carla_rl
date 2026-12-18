# Porting Notes — `safety_supervisor.py` -> candidate MISRA-C++ port

> **Status: CANDIDATE, NOT CERTIFIED, NOT YET MISRA-CHECKER-VERIFIED.**
> The Python `safety_supervisor.py` is the executable specification; the C++
> files (`safety_supervisor.hpp` / `.cpp`) reproduce its behaviour faithfully.
> "MISRA-shape" means the code is *structured* for a later MISRA C++ checker
> pass (POD structs, fixed-width types, no exceptions on the rule path, no
> hot-path heap, explicit if/else ladder). It has **not** been run through a
> MISRA C++ compliance checker and has not been certified. Real ASIL-D
> certification needs HIL, hardware architectural metrics (SPFM/LFM/PMHF), and
> an independent assessor's sign-off -- none of which exist here.

## 1. Files

| File | Role |
|------|------|
| `safety_supervisor.py` (unchanged, the spec) | Python reference implementation |
| `cpp_port/safety_supervisor.hpp` | MISRA-shape header: POD structs, enum, class decl |
| `cpp_port/safety_supervisor.cpp` | 1:1 behavioural implementation of `check()` |
| `cpp_port/porting_notes.md` | this traceability + deviations document |

## 2. Python <-> C++ traceability table (rule -> function -> lines)

Rule order in `check()` is **R8 -> R1 -> R2 -> R3 -> R7 -> R4 -> R5 -> R6 ->
pass-through**, exactly as in the Python (R8 first because perception loss
makes every other rule's inputs untrustworthy; R7 before R4 because a junction
caps speed regardless of the posted limit). The C++ preserves this order
verbatim.

| Rule | Python (`safety_supervisor.py`) | C++ (`safety_supervisor.cpp`) | Notes |
|------|----------------------------------|-------------------------------|-------|
| R8 perception-loss | `check()` lines 229-243 | `SafetySupervisor::check()` R8 block | Latches `_failsafe_active`; clears only when perception fresh AND speed<0.5; else `failsafe_stop_()` |
| R1 collision (dist) | line 246-247 | R1 distance branch | `fwd_obstacle_dist_m < d_brake` -> `hard_brake_` |
| R1 collision (TTC) | lines 248-251 | R1 TTC branch | only when `speed > 0.5`; `ttc = fwd/speed`; `< ttc_min` -> `hard_brake_` |
| R2 stop sign (in-zone, unserved) | lines 254-260 | R2 in-zone unserved branch | `speed > 0.3` -> `brake_to_stop_`; else latch served + `stop_served_ts_=now_s` |
| R2 stop sign (in-zone, served dwell) | lines 262-265 | R2 in-zone served branch | `(now - served_ts) < stop_dwell` -> `brake_to_stop_`; else fall through |
| R2 sticky (out-of-zone, no reset on flicker) | lines 267-276 | R2 out-of-zone branch | reset only if served AND `(now - served_ts) > stop_sticky_s` |
| R3 red (gt+vis OR) | lines 295-298 | R3 condition | `gt_red || vis_red` (strictly safer: stop if EITHER says red) |
| R3 red approaching | lines 302-305 | R3 approaching branch | `speed > red_creep` -> `red_hold_ts_=0` + `brake_to_stop_`; reason built with `snprintf` (Python f-string) |
| R3 red creep hold | lines 307-314 | R3 hold branch | start timer if 0; `held < stale_red_s` -> brake 0.3 |
| R3 stale-red -> proceed | lines 316-321 | R3 stale branch | `vetoed=false`, pass driver action through; R1 still guards forward path |
| R3 red condition cleared | lines 323-325 | R3 clear-timer branch | `red_hold_ts_ != 0` -> reset to 0 |
| R7 junction | lines 330-332 | R7 block | `near_junction && speed > junction_speed_cap` -> `cap_speed_` |
| R4 speed limit | lines 335-339 | R4 block | `has_speedlim && speed > (active_speedlim + slack)` -> cut throttle (brake 0) |
| R5 speed bump | lines 343-345 | R5 block | `bump_ahead && speed > bump_cap` -> `cap_speed_` |
| R6 yield | lines 348-349 | R6 block | `yield_sign && fwd_obstacle_dist < yield_dist` -> `brake_to_stop_` |
| pass-through | lines 352-354 | final block | `vetoed=false`, driver action unchanged |
| helper `_hard_brake` | lines 180-185 | `SafetySupervisor::hard_brake_` | brake 1.0, throttle 0, keep steer |
| helper `_brake_to_stop` | lines 187-193 | `SafetySupervisor::brake_to_stop_` | brake 0.6 (avoids light-CARLA wheel-lock) |
| helper `_cap_speed` | lines 195-203 | `SafetySupervisor::cap_speed_` | `brake = min(0.4, 0.1*excess)` if excess>0 else 0 |
| helper `_failsafe_stop` | lines 205-211 | `SafetySupervisor::failsafe_stop_` | brake 1.0, override_steer true, hold `last_good_steer_` |
| `reset()` | lines 171-177 | `SafetySupervisor::reset()` | clears both latches + both timestamps + last-good-steer |
| `SafetyConfig.from_cfg` | lines 86-101 | (no C++ equivalent; caller builds the struct) | Python reads from a cfg dict; C++ takes a plain `SafetyConfig` |

## 3. Type mapping (Python dataclass -> C++ POD)

| Python | C++ | Rationale |
|--------|-----|-----------|
| `@dataclass(frozen=True) SafetyConfig` | `struct SafetyConfig` (const-by-convention; held by value in the class) | Plain POD, no vtable; MISRA-preferred over a class with getters |
| `VehicleState` | `struct VehicleState` | 1:1 field mapping |
| `PerceptionSnapshot` (with `= float("inf")` defaults) | `struct PerceptionSnapshot` (no defaults; caller fills `kNoObstacleDist`) | C++ has no `inf` literal default; the sentinel `kNoObstacleDist` is named at namespace scope so the magic number is not inline in the rule path |
| `SafeAction` (with `rule_id: Optional[str]`, `reason: str`) | `struct SafeAction` with `RuleId` enum + `char reason[64]` | typed enum + fixed buffer (no `std::string`, no heap on hot path) |
| `RULES` tuple of strings | `enum class RuleId : std::uint8_t` + `rule_id_label()` | MISRA-shape: enum over stringly-typed ids |
| `time.time()` inline reads | injected `double now_s` parameter | see deviation D1 |
| Python `min(0.4, 0.1*excess)` | ternary `(0.1*excess) < 0.4 ? (0.1*excess) : 0.4` | no `<algorithm>` needed; branchless-friendly, no heap |

## 4. Faithful deviations (each justified)

These are places where the C++ intentionally differs from a literal transcription
of the Python. None change the observable behaviour on the golden tests; each is
documented so a reviewer can challenge it.

- **D1 -- injected `now_s` parameter (signature change).** The Python
  `check(proposed, vehicle, perception)` reads `time.time()` inline for the R2
  dwell / sticky timer and the R3 stale-red timer. The C++ port takes a
  `double now_s` as an extra parameter: `check(proposed, vehicle, perception,
  now_s)`. Rationale: (a) a hidden wall-clock dependency in a safety path is
  not acceptable for an AUTOSAR Adaptive runnable (determinism / testability);
  (b) the Python golden tests already fake the clock by directly poking
  `s._red_hold_ts` / `s._stop_served_ts` -- the C++ port exposes the same
  poke via `set_*_for_test()` accessors and supplies `now_s` from the test
  harness, so the tests inject identical state. This is the single most
  significant deviation; it is faithful because it changes *how* time enters,
  not *what* the rules do with it.

- **D2 -- `rule_id` is an enum, not a string.** Python `SafeAction.rule_id` is
  `Optional[str]` ("R1".."R8" or `None`). The C++ uses
  `enum class RuleId : std::uint8_t { None, R1..R8 }` plus a `rule_id_label()`
  accessor that returns the same "R1".."R8"/"None" strings. Rationale: a typed
  enum is MISRA-preferred over stringly-typed ids (no parsing, no buffer
  overflow, exhaustive switch). Behaviour-identical for the golden tests, which
  only compare `r.rule_id == "R1"` etc. -- the C++ test harness compares
  `r.rule_id == RuleId::R1`.

- **D3 -- `reason` is a fixed `char[64]`, not `std::string`.** Avoids
  heap allocation on the hot path (MISRA-shape). The Python reasons are all
  short literals (longest is "stale red -> all-way-stop proceed" = 33 chars);
  64 bytes is ample and is truncated-with-null-terminator on overflow
  (`set_reason_` uses `strncpy` + forced terminator). No current reason is
  truncated; the truncation is a defensive bound only.

- **D4 -- no `from_cfg` factory.** Python builds `SafetyConfig` from a cfg
  dict via `SafetyConfig.from_cfg(cfg)`. The C++ port has no equivalent: the
  caller (the env / a future AUTOSAR Adaptive integration) constructs the
  `SafetyConfig` struct directly from whatever config source it uses. This is
  out of scope for the rule-path port and changes nothing observable. A future
  AUTOSAR port would populate the struct from a `constexpr` config table or an
  ara::per JSON manifest.

- **D5 -- `std::snprintf` for the R3 reason string.** Python builds the R3
  approach reason with an f-string `f"{src} ahead -> stop"` where `src` is
  "vision red" or "red light". The C++ uses `std::snprintf(reason, 64, "%s
  ahead -> stop", src)`. `<cstdio>` is used; MISRA C++ flags `snprintf`
  (rule 21.6 category) but it is the standard bounded-format option and the
  inputs are bounded literals. This is a candidate for a future MISRA
  deviation record. A stricter port could replace it with a fixed
  `if (vis_red && !gt_red) ... "vision red ahead -> stop" else ... "red light
  ahead -> stop"` -- behaviour-identical, no `<cstdio>`. (Left as `snprintf`
  for now to mirror the Python's single-line construction; flagged here.)

- **D6 -- no exceptions in the rule path.** Python documents "no try/except
  in the rule path; any anomaly routes here as a stale/inf perception caught
  by R8". The C++ enforces this structurally: every function in the rule path
  is `noexcept`, and `check()` takes no fallible operations (no allocations,
  no I/O, no parsing). An upstream anomaly (e.g. a NaN `fwd_obstacle_dist_m`)
  is **not** specifically handled -- it would propagate through the
  comparisons (NaN comparisons are false, so a NaN distance would NOT trigger
  R1 distance, but a NaN speed would skip the TTC branch). This matches
  Python's reliance on `inf` sentinels from the caller; the caller must
  supply `kNoObstacleDist` for "no obstacle". A hardened port would add a
  `std::isfinite` pre-check that routes any non-finite input to R8 -- noted
  as a **candidate future hardening**, NOT yet implemented, because the Python
  does not do it either (faithful 1:1).

## 5. Golden-test mapping (Python -> C++ test harness)

The Python `test_safety_supervisor.py` has 12 named cases (the file prints 16
"OK" lines because several cases make multiple `check()` calls / assertions).
The C++ test harness (NOT yet written -- recommended next step) must reproduce
these behaviours. The mapping below uses the same `now_s` injection point so
the C++ tests poke latch state identically to the Python tests.

The test config (mirrors `CFG` in the Python test, lines 15-19):

```cpp
safety::SafetyConfig CFG{
  /*d_brake*/5.0, /*ttc_min*/1.5, /*stop_zone*/8.0, /*stop_dwell*/1.0,
  /*stop_sticky_s*/5.0, /*red_zone*/15.0, /*red_creep*/1.0,
  /*stale_red_s*/30.0, /*speedlim_slack*/0.5, /*bump_cap*/3.0,
  /*yield_dist*/10.0, /*perception_timeout*/0.5, /*junction_speed_cap*/3.0
};
```

| # | Python test (line) | Behaviour | C++ test-case equivalent |
|---|--------------------|-----------|--------------------------|
| 1 | R1a (line 47) | obstacle 3m < d_brake 5 -> hard brake, brake==1.0, rule R1 | `check({0,0.5,0}, vstate(5.0,0,true), perc(fwd=3.0), now)` -> `vetoed && rule_id==R1 && brake==1.0` |
| 2 | R1b (line 52) | speed 20, fwd 20 -> ttc=1.0 < 1.5 -> hard brake, rule R1 | `check({0,0.5,0}, vstate(20.0,0,true), perc(fwd=20.0), now)` -> `vetoed && rule_id==R1` |
| 3 | R2 stop (line 58) | stop sign 5m in zone, moving -> brake 0.6, rule R2 | after `reset()`: `check({0,0.5,0}, vstate(5.0,0,true), perc(stop=5.0), now)` -> `vetoed && rule_id==R2 && brake==0.6` |
| 4 | R2 dwell hold (lines 64-67) | served latch set; next in-zone within dwell -> hold brake R2 | call again at speed 0.1 (latch sets), then call at stop=4.0 -> `stop_served()==true`; second call `rule_id==R2` |
| 5 | R3 red->stop (line 72) | gt red in zone, moving -> brake 0.6, rule R3 | after `reset()`: `check({...}, vstate(5.0), perc(red=true, red_d=10.0), now)` -> `vetoed && rule_id==R3 && brake==0.6` |
| 6 | R3 vision-red (line 79) | no gt red, vis_red in zone -> brake 0.6, reason contains "vision" | after `reset()`: `check({...}, vstate(5.0), perc(vis_red=true, vis_red_d=10.0), now)` -> `vetoed && rule_id==R3 && brake==0.6 && strstr(reason,"vision")` |
| 7 | R3 vision-red far (line 86) | vis_red 60m out of zone -> no veto | `check({...}, vstate(5.0), perc(vis_red=true, vis_red_d=60.0), now)` -> `!vetoed` |
| 8 | R3 creep hold (line 91) | speed 0.5 < red_creep 1.0? NOTE Python `speed > red_creep` is false at 0.5 -> hold branch, brake 0.3 | `check({...}, vstate(0.5), perc(red=true, red_d=5.0), now)` -> `vetoed && rule_id==R3 && brake==0.3` |
| 9 | R3 stale-red -> proceed (lines 100-103) | poke `red_hold_ts = now - (stale_red_s + 1)`; speed 0 -> not vetoed, throttle passthrough, rule None | `set_red_hold_ts_for_test(now - 31.0)`; `check({0,0.6,0}, vstate(0.0), perc(red=true, red_d=5.0), now)` -> `!vetoed && rule_id==None && throttle==0.6 && brake==0.0` |
| 10 | R3 stale-red + fwd blocked (lines 107-110) | same poke + fwd=2.0 -> R1 preempts (hard brake) | `set_red_hold_ts_for_test(now - 31.0)`; `check({0,0.6,0}, vstate(0.0), perc(fwd=2.0, red=true, red_d=5.0), now)` -> `vetoed && rule_id==R1` |
| 11 | R7 junction cap (line 115) | near_junction, speed 6 > cap 3 -> cap_speed (throttle 0, brake>0) | after `reset()`: `check({...}, vstate(6.0, 0, true, at_junction=true), perc(junction=true), now)` -> `vetoed && rule_id==R7 && throttle==0.0` |
| 12 | R4 speedlimit cut (line 121) | has_lim, speed 8 > (5 + 0.5) -> cut throttle, brake 0 | after `reset()`: `check({...}, vstate(8.0), perc(lim=5.0, has_lim=true), now)` -> `vetoed && rule_id==R4 && throttle==0.0 && brake==0.0` |
| 13 | R6 yield->stop (line 127) | yield + fwd 8 < yield_dist 10 -> brake 0.6 | after `reset()`: `check({...}, vstate(5.0), perc(yld=true, fwd=8.0), now)` -> `vetoed && rule_id==R6 && brake==0.6` |
| 14 | R8 perception-loss stop (lines 133-136) | age 2 > 0.5; poke `last_good_steer=0.2`; proposed steer -0.5 -> R8, override_steer, steer==0.2 | after `reset()`; `set_last_good_steer_for_test(0.2)`; `check({-0.5,0.5,0}, vstate(4.0, age=2.0, has_lidar=true), perc(), now)` -> `vetoed && rule_id==R8 && override_steer && steer==0.2` |
| 15 | R8 persists (line 140) | still moving speed 3, perception back one frame -> stays R8 | next `check({0,0.5,0}, vstate(3.0, age=0, has_lidar=true), perc(), now)` -> `vetoed && rule_id==R8` |
| 16 | pass-through (line 147) | nothing unsafe -> driver action unchanged | after `reset()`: `check({0.1,0.4,0.0}, vstate(4.0), perc(), now)` -> `!vetoed && throttle==0.4 && steer==0.1` |
| 17 | R2 sticky flicker (lines 163-176) | approach->brake; stop->latch; flicker out-of-zone (0s elapsed) -> NO reset; back in-zone -> still served | sequence of 4 `check()` calls with `stop=5.0` then `4.5` (latch sets) then `99.0` (flicker, `stop_served()` stays true, `stop_served_ts()` unchanged) then `4.0` (back in zone, `stop_served()` still true) |
| 18 | R2 sticky expiry (lines 180-183) | poke `stop_served_ts = now - (stop_sticky_s + 1)`; out-of-zone -> latch resets | `set_stop_served_ts_for_test(now - 6.0)`; `check({...}, vstate(0.2), perc(stop=99.0), now)` -> `!stop_served()` |

(Test 17's "back in zone" frame: the Python asserts only that the latch is
still served, NOT that the response is a fresh "stop sign ahead -> stop"
re-brake -- the whole point of the sticky fix is that the back-in-zone frame
falls through to the served branch (dwell hold, since dwell=1s and ~0s
elapsed), not the unserved "stop ahead" branch. The C++ test must assert the
same: `stop_served()==true` after the back-in-zone call, and the rule is R2
dwell-hold, not a fresh stop-ahead. See Python lines 174-176.)

## 6. What is NOT yet done (honest gaps)

- **No MISRA C++ checker pass.** The code is *shaped* for MISRA C++ 2008
  (POD structs, fixed-width types, no exceptions on the rule path, no hot-path
  heap, explicit if/else ladder) but has not been run through a checker such
  as Helix QAC, Coverity MISRA, or PC-lint. Several known deviations (D5
  `snprintf`, the `set_*_for_test` accessors, `<cstdio>`/`<cstring>` includes)
  will surface as MISRA findings and need deviation records or rework.
- **No C++ test harness.** `porting_notes.md` section 5 specifies the 18
  C++ test cases that mirror the Python golden tests, but the harness `.cpp`
  itself is not written. It is the recommended next step (see section 7).
- **No AUTOSAR Adaptive skeleton.** The class is a plain C++ class, not an
  `ara::exec`-managed deterministic functional component. That is a later
  integration step on top of this rule-path port.
- **No NaN / non-finite input hardening.** The Python relies on the caller
  supplying `float("inf")` for "no obstacle"; the C++ relies on the caller
  supplying `kNoObstacleDist`. A hardened port would `std::isfinite`-check
  every perception input and route any non-finite value to R8 (perception
  loss). This is **not** implemented here because the Python does not do it
  either (faithful 1:1); it is a candidate future hardening, NOT a current
  behaviour gap vs the spec.
- **No `from_cfg` factory.** See deviation D4.

## 7. Recommended next step

1. **MISRA C++ checker pass** on `safety_supervisor.hpp` + `.cpp` (e.g. PC-lint
   or Helix QAC with MISRA C++ 2008 rule set). File deviation records for each
   justified deviation (D1-D6) and rework the rest. Expected findings:
   `snprintf` (D5), the test-only mutators (consider `#ifdef BUILD_FOR_TEST`
   gating), `<cstdio>`/`<cstring>` includes (consider a fixed `strncpy`
   replacement or a `constexpr` copy).
2. **C++ test harness** `test_safety_supervisor.cpp` mirroring the 18 cases in
   section 5, built with a trivial `assert`-based main (no GoogleTest
   dependency needed). The harness injects `now_s` explicitly so the latch-poke
   tests (9, 10, 14, 18) reproduce identically. Goal: 18/18 pass, matching the
   Python `== ALL RULE SMOKE TESTS PASSED`.
3. **Property cross-check**: run the Python and C++ supervisors on the same
   scripted `(proposed, vehicle, perception, now_s)` sequence and assert
   byte-identical `SafeAction` outputs across the sequence. This is the
   strongest possible behavioural equivalence check and is the natural
   precursor to any HIL validation.
