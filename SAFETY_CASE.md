# Safety Case — CARLA Driving Agent Safety Supervisor (candidate)

> **Status: CANDIDATE, not certified.** This documents the rule → requirement →
> safety-goal traceability for the AI-independent safety supervisor in
> `safety_supervisor.py`, structured for a later **AUTOSAR Adaptive + MISRA C++**
> port targeting **ASIL-D** (ISO 26262). Real ASIL-D certification requires
> hardware-in-the-loop testing, hardware architectural metrics (SPFM / LFM /
> PMHF), and an independent assessor's sign-off (e.g. TÜV) — none of which
> exist in this simulation research context. This is the code a real safety
> case would later be built around, not a certified artifact.

## 1. Purpose

The driving agent is a learned PPO policy. A pure end-to-end policy is not
acceptable for a safety-critical deployment: a policy glitch must not be able to
cause an unsafe action. This supervisor is an **AI-independent, rule-based hard
veto layer** that runs every control step *before* the driver's proposed action
reaches the wheels. It can only **veto** (brake / cut-throttle / force-stop /
hold-steer); it never proposes. Per ISO 26262, the safety-critical function
(bring the car to a safe state) does not depend on the AI.

## 2. Architecture (and the AUTOSAR Adaptive / MISRA C++ port target)

| Python (now)                          | AUTOSAR Adaptive C++ (later)                            |
|---------------------------------------|---------------------------------------------------------|
| `SafetySupervisor` class               | `ara::exec`-managed deterministic functional component  |
| `check(proposed, vehicle, perception)`| the runnable; called per control cycle                  |
| frozen `@dataclass` (inputs/outputs)  | POD structs (no vtable, no heap)                        |
| explicit if/elif rule ladder           | `switch` over rule id                                   |
| `SafetyConfig` (frozen thresholds)     | compile-time `constexpr` config table                   |
| `reset()` (per-episode latch clear)   | init transition of the functional component              |
| `VehicleState.perception_age_s` + `has_lidar` | health-monitor input driving R8 (redundant path)  |

MISRA-portable style enforced now so the port is mechanical:
- frozen dataclasses (immutable, → POD), fixed `SafetyConfig`, no magic numbers inline;
- explicit if/elif ladder, **no** dict-dispatch;
- **no** `try/except` in the rule path — any upstream anomaly arrives as a
  stale/`inf` perception and is caught conservatively by R8;
- all mutable state is bounded class members (two latches + one dwell
  timestamp) — no heap-after-init, no unbounded collections;
- pure rule helpers with documented latch side effects.

## 3. Rule → safety-requirement catalog (traceability)

| Rule | Name                  | SR    | Safety goal                                     | ASIL target |
|------|-----------------------|-------|--------------------------------------------------|--------------|
| R1   | collision_imminent    | SR1   | prevent forward collision                        | ASIL-D       |
| R2   | stop_sign_obey        | SR2   | obey mandatory stop                              | ASIL-D       |
| R3   | red_light_obey        | SR3   | obey traffic signal                              | ASIL-D       |
| R4   | speed_limit_obey      | SR4   | obey posted speed limit                          | ASIL-B       |
| R5   | speed_bump_negotiate  | SR5   | negotiate road hazards at safe speed             | ASIL-A       |
| R6   | yield_give_way        | SR6   | give way at intersections                        | ASIL-B       |
| R7   | junction_slow         | SR7   | cautious junction traversal                      | ASIL-B       |
| R8   | perception_loss_stop  | SR8   | safe stop on perception loss (no single point)   | ASIL-D       |

(The catalog is also defined in code in `safety_supervisor.RULES`.)

## 4. Hazard analysis & risk (HARA-lite, C × E × S → ASIL)

ISO 26262 ASIL determination: **C** (Controllability) × **E** (Exposure) ×
**S** (Severity). ASIL-D = highest. Lite rationale (not a full HARA):

| Hazard                                  | S | E | C | → ASIL | Covered by |
|-----------------------------------------|---|---|---|--------|------------|
| Forward collision with vehicle/pedestrian| 3 | 4 | 3 | D      | R1         |
| Running a mandatory stop sign           | 3 | 3 | 2 | C/D    | R2         |
| Running a red light (cross-traffic)     | 3 | 4 | 3 | D      | R3         |
| Exceeding posted speed limit             | 2 | 4 | 2 | B      | R4         |
| Hitting a road hazard at speed           | 2 | 3 | 2 | A/B    | R5         |
| Failing to give way (yield)             | 3 | 3 | 2 | C      | R6         |
| Unsafe junction entry speed             | 3 | 3 | 2 | C      | R7         |
| Perception loss with no safe stop        | 3 | 3 | 3 | D      | R8         |

## 5. Fail-safe redundancy (ISO 26262 — no single point of failure)

R8 is the redundant secondary path. The primary path is the PPO policy +
perception (YOLO signs + lidar BEV). If perception is lost (stale beyond
`safety_perception_timeout`, or no lidar), R8 engages independently of the
policy: cut throttle, full brake, hold the last good steer → safe stop. R8
*latches* and stays engaged until perception is reliably back **and** the vehicle
has nearly stopped (no snap-exit on a single fresh frame mid-failure). This is
the functional safety concept's "safe state" transition (decelerate to stop,
hold lane) achievable without the AI.

## 6. Integration

- **Veto point:** `CarlaRLEnv.step()` — after the action clip, before the steer
  rate-limit / `VehicleControl` build. A vetoed brake/throttle is what reaches
  the wheels. The action is held across `frame_skip=4` ticks, so one veto
  controls a full control batch.
- **Perception:** one-step-stale stashes from `_traffic_sign_obs`
  (`_near_stop_*`, `_near_speedlim_*`) and `_traffic_light_obs`
  (`_tl_focus_red/dist/passed`) + a fresh `_forward_obstacle_distance()` derived
  from the lidar BEV. Stale-by-one-step is acceptable for a hard veto (the
  action repeats across `frame_skip` ticks regardless).
- **Toggle:** `safety_supervisor` cfg flag. ON for `view_policy.py` / eval /
  demo. **OFF** for PPO training (`train_sb3.py`) so the reward's crash-avoidance
  signal stays honest — the driver must still learn to avoid crashes; the
  supervisor is the deployment safety net, not a training crutch.

## 7. SOTIF (ISO 21448) considerations

SOTIF addresses unsafe actions *without* a system failure — e.g. the AI
misclassifying a paper bag as a concrete block. The supervisor mitigates the
*controllability* side (R1 brakes on any forward obstacle regardless of
classification; R8 stops on perception loss). Edge-case validation of the
perception model itself (YOLO sign-reader) is a separate, ongoing activity:
- R5 (speed bump) and the R4 speed-limit *value* are stubs until the YOLO26x
  `best.pt` is integrated into the perception snapshot (the sign-reader track,
  in flight). Until then those rules do not fire.
- Quantifiable residual risk of an unsafe action due to a situational hazard is
  **not claimed here** — that requires the corner-case database + statistical
  argument SOTIF demands, out of scope for this candidate.

## 8. Verification

- `python -m py_compile safety_supervisor.py carla_env.py` — compiles.
- `python test_safety_supervisor.py` — unit smoke for R1–R8 + pass-through (no
  CARLA needed; all 12 cases pass).
- `view_policy.py --model <latest_ckpt>` with `safety_supervisor=True` — the
  live feed (localhost:8099) shows the car hard-stop at reds / stops /
  obstacles even when the raw PPO would blow through.
- PPO training still runs with `safety_supervisor=False` (reward signal intact,
  no behavior change vs current).

## 9. Out of scope / later

- The actual MISRA C++ port + AUTOSAR Adaptive skeleton (the target; Python is
  shaped for it).
- ASIL-D certification (HIL, assessor sign-off, HW metrics) — process, not
  achievable here; not claimed.
- Full HARA, FSC/TSC, safety mechanisms for the ECU platform.
- R5 speed-bump + R4 speed-limit *value* — pending YOLO26x integration.
- The deferred junction-fix + swerve re-tighten reward deploy (separate; the
  supervisor's R7 is a hard-veto complement, not a replacement for the reward fix).

---

## 10. HARA → safety goals → ASIL decomposition (per rule)

This section fleshes out the HARA-lite table in §4 into per-rule safety goals
and an **illustrative** ASIL decomposition per ISO 26262-4 (Part 4, Clause 7).
The decomposition is candidate/architectural, **not certified**: a real
decomposition requires the FSC/TSC, hardware architectural metrics (SPFM / LFM /
PMHF), and an independent assessor's sign-off, none of which exist here. ASIL
decomposition is only valid for the **safety goal**, and the decomposed elements
must be **sufficiently independent** (ISO 26262-9 Clause 5). Where independence
cannot be shown (e.g. a shared brake actuator), the higher ASIL is carried.

Notation: `X(Y)` = element implemented to ASIL X, evaluated against the safety
goal of ASIL Y. `QM(Y)` = quality-managed element contributing to a goal of
ASIL Y but not itself safety-rated.

| Rule | Hazard (S/E/C → ASIL) | Safety goal (SG) | ASIL | Decomposition (illustrative) | Independence note |
|------|------------------------|-------------------|------|------------------------------|-------------------|
| R1 | Forward collision (S3/E4/C3 → D) | SG1: prevent forward collision; bring the vehicle to a safe stop before contact | D | **B(D) + B(D)** dual channel: (a) primary perception-based obstacle brake = R1 itself; (b) redundant secondary path = R8 perception-loss safe-stop. Alt: **D(D) + QM(D)** (single full-D perception path + a QM monitor). | R8 keys off perception *health* (`perception_age_s`, `has_lidar`), not perception *content* — independent by construction. Brake actuator is shared (HW independence out of scope). |
| R2 | Running a mandatory stop sign (S3/E3/C2 → C, carried D) | SG2: obey mandatory stop — full stop at the line, dwell, then proceed | D | **B(D) + B(D)**: (a) stop-sign perception + brake = R2; (b) R8 perception-loss fallback. Alt: **D(D) + QM(D)** — stop-sign detection ASIL D, the dwell/sticky timer QM (no safety function beyond latching). | The sticky latch (`stop_sticky_s`) is itself a SOTIF mitigation against the permanent-stop deadlock; it is not a second safety channel. |
| R3 | Running a red light → cross-traffic collision (S3/E4/C3 → D) | SG3: obey traffic signal — stop at red, proceed on green/clear | D | **B(D) + B(D)** dual-sensor: (a) ground-truth focus light (`gt_red`); (b) COCO YOLO vision red (`vis_red`). OR-ing both is strictly safer (stop if EITHER says red). Plus R8 perception-loss fallback. | The two red sources are *sensor-redundant* in sim; in the real vehicle they must be physically independent (camera + V2x), not both camera-derived. `stale_red_s` is the SOTIF deadlock-mitigation, not a safety channel. |
| R4 | Exceeding posted speed limit (S2/E4/C2 → B) | SG4: obey posted speed limit — cut throttle when over the limit | B | **A(B) + A(B)**: (a) YOLO sign-reader speed-limit perception; (b) future map/V2x speed-limit cross-check (not yet implemented). Alt: **B(B) + QM(B)** (single ASIL-B perception + QM map). | R4 *value* is currently a stub pending YOLO26x `best.pt`; no second channel exists yet. Worst case = drives slightly over/under limit (low severity). |
| R5 | Hitting a road hazard at speed (S2/E3/C2 → A) | SG5: negotiate road hazards at safe speed | A | **A(A) + QM(A)** single channel — low ASIL, no dual-channel mandate. | R5 is a stub pending YOLO26x; no test case exists yet (see §11 gap). |
| R6 | Failing to give way / yield (S3/E3/C2 → C, capped B) | SG6: give way at intersections — yield to cross traffic | B | **A(B) + A(B)**: (a) yield-sign + obstacle perception = R6; (b) R1 forward-obstacle cross-coverage (R1 hard-brakes on imminent collision regardless of yield). | R6 reuses the *same* R1 forward perception, so the two A(B) elements are **not fully independent** — independence is only via the rule logic, not the sensor. Honest gap. |
| R7 | Unsafe junction entry speed (S3/E3/C2 → C, capped B) | SG7: cautious junction traversal — cap speed at junctions | B | **A(B) + A(B)**: (a) junction detection + speed cap = R7; (b) R1 forward-obstacle secondary. Alt: **B(B) + QM(B)**. | Same shared-perception independence caveat as R6. |
| R8 | Perception loss with no safe stop (S3/E3/C3 → D) | SG8: safe stop on perception loss — no single point of failure | D | **B(D) + B(D)**: (a) perception-health monitor (`perception_age_s > timeout` OR `not has_lidar`); (b) brake-actuator + held-steer safe-stop. R8 *is* the redundant secondary path for SG1/SG2/SG3. | R8 is independent of the perception content it guards (health-only input). Latched hold-until-stopped prevents snap-exit on a single fresh frame mid-failure. |

### Decomposition rationale (honest gaps)

- **Shared brake actuator.** R1/R2/R3/R8 all command the same physical brake.
  True HW independence (dual brake channels) is out of scope for this sim
  prototype; the higher ASIL (D) is therefore carried by the actuator path in
  any real assessment. Documented, not resolved.
- **Shared forward perception.** R1, R6, and R7 all consume the same
  `fwd_obstacle_dist_m` / junction signal. The B(D)+B(D) decomposition for R6/R7
  is therefore *logical* redundancy (different rule logic), not *sensor*
  redundancy. A real assessor would require a second sensor (e.g. radar +
  camera) for the second B(D).
- **R5 has no redundant path and no test.** Lowest ASIL (A), but the gap is
  real and tracked in §11 and §9.
- **ASIL caps are project decisions, not derived ratings.** R6/R7 are capped
  at B per the project's mapping (§3); a full HARA might rate them C. The cap
  is conservative-but-uncertified.

## 11. Traceability matrix (SG → rule → code → C++ port → test)

Line ranges are against `safety_supervisor.py` (the runnable `check()` method,
plus the `_hard_brake` / `_brake_to_stop` / `_cap_speed` / `_failsafe_stop`
helpers at lines 180-211). Test cases are against
`test_safety_supervisor.py`. C++ port function names follow the AUTOSAR
Adaptive runnable convention targeted in §2; **all C++ cells are "pending
port"** — the MISRA C++ port does not yet exist (§9).

| SG | Rule | `safety_supervisor.py` line range | (Future) C++ port runnable | `test_safety_supervisor.py` case(s) | Status |
|----|------|------------------------------------|----------------------------|--------------------------------------|--------|
| SG1 | R1 collision_imminent | 245-251 (also helpers 180-185) | `SafetySupervisor::CheckR1CollisionImminent()` — **pending port** | R1a obstacle<d_brake (47-49); R1b TTC<ttc_min (52-54) | covered (2 cases) |
| SG2 | R2 stop_sign_obey | 253-276 (sticky latch 274-276) | `SafetySupervisor::CheckR2StopSignObey()` — **pending port** | R2 stop->brake (58-60); R2 dwell hold (64-68); R2 sticky flicker (163-176); R2 sticky expiry (180-183) | covered (4 cases) |
| SG3 | R3 red_light_obey | 278-325 (vision-red dual 297-299; stale-red 310-321) | `SafetySupervisor::CheckR3RedLightObey()` — **pending port** | R3 red->stop (72-74); R3 vision-red->stop (79-82); R3 vision-red far->pass (86-88); R3 creep hold (91-93); R3 stale-red->proceed (100-104); R3 stale-red +fwd blocked R1 (107-111) | covered (6 cases) |
| SG4 | R4 speed_limit_obey | 334-339 | `SafetySupervisor::CheckR4SpeedLimitObey()` — **pending port** | R4 speedlimit cut (121-123) | covered (1 case); *value* stub pending YOLO26x |
| SG5 | R5 speed_bump_negotiate | 341-345 | `SafetySupervisor::CheckR5SpeedBumpNegotiate()` — **pending port** | **none** | **GAP — no test case; rule is a stub pending YOLO26x `best.pt`** |
| SG6 | R6 yield_give_way | 347-349 | `SafetySupervisor::CheckR6YieldGiveWay()` — **pending port** | R6 yield->stop (127-129) | covered (1 case) |
| SG7 | R7 junction_slow | 327-332 | `SafetySupervisor::CheckR7JunctionSlow()` — **pending port** | R7 junction cap (115-117) | covered (1 case) |
| SG8 | R8 perception_loss_safe_stop | 226-243 (helper 205-211) | `SafetySupervisor::CheckR8PerceptionLossSafeStop()` — **pending port** | R8 perception-loss stop (133-137); R8 persists until stopped (140-143) | covered (2 cases) |
| —   | pass-through (no veto) | 352-354 | `SafetySupervisor::PassThrough()` — **pending port** | pass-through (147-150) | covered (1 case) |

**Coverage summary:** 7 of 8 rules (R1, R2, R3, R4, R6, R7, R8) have at least
one golden test case; the 12-case test file actually exercises 19 distinct
scenarios across these 7 rules + pass-through. **R5 is the only rule with zero
test coverage** — it is a stub gated on `perception.bump_ahead`, which is not
populated until the YOLO26x sign-reader `best.pt` is wired into the perception
snapshot (§9, §7). This is an honest gap, not an oversight: a test for a rule
whose input never fires would be a no-op.

## 12. SOTIF (ISO 21448) perception-trigger analysis

§7 sketched SOTIF considerations. This section enumerates the concrete
**perception-induced hazard triggers** — unsafe actions arising *without* a
system failure (the AI/perception legitimately returns a wrong-but-plausible
result). For each: the trigger, the hazardous behaviour, and the safety
constraint the supervisor (or future mechanism) enforces. Residual risk is
**not claimed** — SOTIF requires the corner-case database + statistical
argument, out of scope for this candidate (§7, §14).

| # | Trigger | Hazardous behaviour | Safety constraint (current / planned) |
|---|---------|---------------------|--------------------------------------|
| S1 | **False-positive obstacle** — YOLO/lidar reports a phantom obstacle (paper bag, shadow, spray-painted line) in the forward path | R1 hard-brakes unnecessarily → rear-end collision risk from a following vehicle | Current: `_brake_to_stop` uses brake=0.6 (not 1.0) for non-imminent stops; `_hard_brake` (1.0) only fires below `d_brake`/`ttc_min`. Planned: false-positive rate threshold + rear hazard lights / V2V rear-collision warning (not implemented). Honest gap: rear-end risk is **not** mitigated today. |
| S2 | **False-negative obstacle** — YOLO/lidar misses a real obstacle (low-contrast pedestrian, motorcycle in blind spot) | R1 does not fire → forward collision | Current: R8 perception-loss fallback fires if perception *health* degrades (stale/no lidar) — but a clean miss with healthy perception is **not** caught. Redundant lidar BEV + camera channels. Planned: dual-sensor cross-check (radar+camera), statistical miss-rate target. Honest gap: a clean false-negative with healthy perception is an unmitigated residual. |
| S3 | **Sign misread (speed limit)** — YOLO26x sign-reader reads a wrong digit (e.g. 60 as 80) | R4 caps to the wrong speed (too fast for the road, or unnecessarily slow) | Current: `speedlim_slack` bounds the over-speed tolerance; worst case is bounded by the misread magnitude. Planned: map/V2x speed-limit cross-check (second A(B) channel, §10). Severity is low (S2) and bounded — but a 60→80 misread could be unsafe in adverse weather. |
| S4 | **Traffic-light mis-classification (false-negative red)** — vision_red misses a red light (sun glare, obscured lens) | R3 does not stop → ran red → cross-traffic collision | Current: OR with ground-truth focus light (`gt_red`) in sim — a vision miss does not cause a ran-red *in simulation*. **In the real vehicle there is no ground-truth backstop**; dual-sensor (camera + V2x signal-state) is mandatory, not yet designed. Honest gap: sim-only mitigation. |
| S5 | **Traffic-light mis-classification (false-positive red)** — vision_red sees red when the light is green/yellow | R3 stops unnecessarily → rear-end risk + gridlock | Current: `stale_red_s` bounds the deadlock — after the bounded hold, R3 degrades to all-way-stop proceed (R1 still guards forward). Planned: rear hazard lights. The deadlock-mitigation is live; the rear-end risk from a hard stop on green is **not** mitigated. |
| S6 | **Stop-sign false-positive** — YOLO sees a stop sign where there is none (advertisement, shadow) | R2 forces a stop on a through-road → rear-end risk | Current: `stop_sticky_s` prevents the *permanent*-stop latch cycle; a single false-positive still causes one unnecessary stop. Planned: sign-classifier confidence threshold + map cross-check. Single-event low severity; rear-end risk unmitigated. |
| S7 | **Junction false-negative** — `near_junction` not set (map gap, GPS drift) | R7 does not cap speed → fast junction entry | Current: R1 forward-obstacle still guards collision; R7 is a speed cap, not a collision preventer. Planned: map-reliability flag. Low residual (R1 covers the collision). |
| S8 | **Perception latency spike** — perception age exceeds `perception_timeout` intermittently but recovers | R8 may latch fail-safe → full brake from speed → rear-end risk | Current: R8 latches and holds until near-stopped + perception reliably fresh (no snap-exit on one frame). This is the *conservative* choice (safe-state over mobility). Planned: graceful-degrade (limit speed rather than full stop) when latency is intermittent-but-recovering. Honest: full-stop is safe-state-correct but rear-end-exposed. |

### SOTIF residual-risk note (honest)

ISO 21448 requires quantification of residual risk from known and unknown
unsafe scenarios via a corner-case database and a statistical / simulation
argument. **None of that exists here.** The constraints above are the
*functional* mitigations; the *quantitative* argument is future work (§14). The
supervisor mitigates the *controllability* side (it can always brake), not the
*perception-adequacy* side — that remains a SOTIF open item.

## 13. ODD hazard inventory (starter — to be elaborated in ODD.md)

A formal Operational Design Domain definition (the conditions in which the
system is designed to operate) is a separate deliverable, `ODD.md`, not yet
written. The following is a **starter hazard inventory** of ODD-relevant
scenarios the supervisor and ODD-scoping must eventually address. Each is
marked *to be elaborated in ODD.md* — coverage claims are **not** made here.

| # | ODD hazard | Relevance to supervisor | Status |
|---|------------|-------------------------|--------|
| O1 | Pedestrian jaywalk (urban, unsignalised crossing) | R1 forward-obstacle brake; depends on lidar/YOLO detecting the pedestrian in time. SOTIF S2 (false-negative) applies. | to be elaborated in ODD.md |
| O2 | Cut-in vehicle (highway, lane-change into ego lane) | R1 TTC brake; TTC threshold must cover the cut-in relative velocity. Current `ttc_min` tuned for urban speeds. | to be elaborated in ODD.md |
| O3 | Occluded pedestrian (parked vehicle occlusion) | R1 cannot see through occlusion; requires slow-creep-at-occlusion policy (not implemented). Honest gap. | to be elaborated in ODD.md |
| O4 | Stalled vehicle in lane | R1 obstacle brake; covered functionally. Rear-end-from-behind risk (S1) applies. | to be elaborated in ODD.md |
| O5 | Door-zone (parked car door opening into ego path) | R1 may detect the door as obstacle; requires door-open intent prediction (not implemented). | to be elaborated in ODD.md |
| O6 | Glare (direct sun, oncoming headlights) | Perception degradation → SOTIF S4/S5 (traffic-light mis-class); may trigger R8 if perception age spikes (S8). | to be elaborated in ODD.md |
| O7 | Low sun / long shadows (low-angle, dusk/dawn) | Sign-reader false-positive/negative (S3, S6); lane-perception noise. | to be elaborated in ODD.md |
| O8 | Wet road (reduced friction, aquaplaning) | Brake authority reduced; `_brake_to_stop` 0.6 / `_hard_brake` 1.0 assume dry friction. No friction estimator. Honest gap. | to be elaborated in ODD.md |
| O9 | Snow / fog (visibility < sensor range) | ODD exclusion candidate — system should degrade/out-of-ODD-stop. Not implemented. | to be elaborated in ODD.md |
| O10 | Construction zone / changed road geometry | Map-reliability flag (S7); out-of-map behaviour. Not implemented. | to be elaborated in ODD.md |

The ODD boundary itself (geofence, speed range, weather, time-of-day,
road-class) is part of the Phase 8 fleet-validation plan (§14) and is **not**
defined in this candidate document.

## 14. Honest maturity statement

This document is a **candidate safety case for a simulation research
prototype**, not a certified safety case. Specifically:

- **Not certified.** No ISO 26262 functional safety assessment has been
  performed. No TÜV / DEKRA / equivalent assessor has reviewed this material.
  The ASIL levels in §3/§4/§10 are **targets** for a future certified port,
  not achieved ratings. The HARA in §4 is HARA-*lite* (C×E×S rationale only);
  a full HARA, FSC/TSC, safety mechanisms, and hardware architectural metrics
  (SPFM / LFM / PMHF) are not present.
- **Sim prototype.** The supervisor (`safety_supervisor.py`) runs in the CARLA
  simulator against ground-truth-derived perception stashes. Real-world sensor
  noise, ECU timing, bus latency, and hardware fault modes are **not**
  modelled. Several mitigations (notably S4, the OR-with-ground-truth red-light
  backstop) are **sim-only** and have no real-vehicle equivalent.
- **Not submitted to any authority.** This document has not been, and is not
  intended to be, submitted to any regulator, homologation body, or
  certification authority. It is internal research traceability.
- **MISRA C++ port does not exist.** The AUTOSAR Adaptive / MISRA C++ target
  (§2) is the intended deployment form; all C++ cells in §11 are **pending
  port**. The Python supervisor is shaped for a mechanical port, but the port
  itself, the AUTOSAR RTE integration, and the HIL validation are future work
  (§9).
- **SOTIF statistical argument absent.** ISO 21448 requires a corner-case
  database and a quantitative residual-risk argument. Neither exists (§12).
  The constraints in §12 are functional mitigations, not a SOTIF claim.
- **L4 deployment requires Phase 8.** Per the project plan, real L4 deployment
  requires: (a) the modular, certifiable-stack architecture pivot (not the
  current end-to-end PPO), (b) Phase 8 fleet validation in the real world
  across the ODD, (c) independent safety assessment, and (d) the full ISO
  26262 + SOTIF + (for L4) UL 4600 process. None of these are complete. The
  supervisor documented here is a *candidate fail-safe layer* for that future
  stack, not a deployment-ready L4 system.
- **No SAE level is claimed.** The current honest level of the overall system
  is "no SAE level — sim research prototype." This candidate safety case does
  not change that.

The intent is honest traceability from rule → safety goal → test, so that a
future real safety effort (independent assessor, HIL, fleet validation) has a
structured starting point rather than a blank page. Nothing here should be
read as a safety, certification, or deployment claim.
