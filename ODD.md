# ODD Scope — First Restricted-ODD Deployment (Phase 4)

> **Status: SIM-PROTOTYPE ODD SCOPE — candidate, not regulator-submitted,
> not a deployment ODD.** This is a planning document for the Phase 4 CARLA
> validation harness of the modular stack (Phase 2). Real-ODD validation,
> real-hardware closed-course runs, ISO 26262 ASIL-D / SOTIF certification
> evidence, and regulatory submission happen in Phases 5–8 (see
> `dapper-sauteeing-valley.md`). Nothing here is called "L4",
> "production-ready", or "deployed". The honest maturity line from
> `SAFETY_CASE.md` ("CANDIDATE, not certified") carries through this document.

Cross-references:

- Project plan: `/home/ml/.claude/plans/dapper-sauteeing-valley.md` (Phase 4
  §"Define the ODD"; Phases 5–8 expand it).
- Safety case: `/home/ml/workspace/carla_rl/SAFETY_CASE.md` (R1–R8 traceability,
  HARA-lite, SOTIF §7, out-of-scope §9).
- Fail-safe code: `/home/ml/workspace/carla_rl/safety_supervisor.py`
  (`RULES`, `SafetyConfig`, `check()`).
- Sim knobs: `/home/ml/workspace/carla_rl/carla_env.py` `DEFAULTS`
  (`num_vehicles=20`, `num_walkers=10`, `num_obstacles=8`, `map_name`,
  `weather_randomize`, `speed_cap`, `cruise_floor`, `junction_speed_cap`,
  `max_steps`, `goal_distance`, `use_route`).

---

## 1. ODD definition

The first deployment ODD is a **low-speed, fixed-route, geofenced campus /
industrial-park shuttle loop**. Each parameter below has a value plus the
boundary/exclusion condition that takes the system out of ODD (and triggers the
fallback in §2).

| # | ODD dimension | Value (in-ODD) | Boundary / exclusion condition (out-of-ODD) |
|---|---|---|---|
| 1.1 | **Geographic / route** | A single fixed, pre-mapped loop on a campus or industrial-park road network (CARLA proxy = a fixed `route_file` / `use_route=True` loop on one Town). Geofenced to a polygon the vehicle may not leave. | Ego exits the geofence polygon OR enters a road segment not in the HD map / route graph → out-of-ODD. (Sim proxy: route index runs past the last waypoint, or `wp.next()` returns empty — the Large-Map seam failure mode.) |
| 1.2 | **Speed** | ≤ 25 km/h (~6.94 m/s) cruise ceiling. Junction creep ≤ ~10.8 km/h (3 m/s, the sim's existing `junction_speed_cap`). | Ego speed exceeds 25 km/h (or the local `speed_cap` value once tightened to the ODD ceiling) → R4 cuts throttle; sustained over-speed → out-of-ODD fallback. |
| 1.3 | **Roadway type** | Mapped, surfaced, low-speed campus/industrial-park streets with stop-sign- or signal-controlled intersections. **No unprotected left turns** (all lefts are protected or the route is designed to avoid lefts across oncoming traffic). **No highways, no roundabouts** unless explicitly mapped and validated. | Route planner requests an unprotected left, a highway on-ramp, or an unmapped intersection class → out-of-ODD. |
| 1.4 | **Environmental — lighting** | Daylight only. Sun above the horizon (sun altitude > 0°). | Sun altitude ≤ 0° (sunset/night) OR CARLA weather preset in the `*Sunset`/`*Night` family → out-of-ODD. |
| 1.5 | **Environmental — weather** | Clear or lightly cloudy, **dry road**. No precipitation, no fog. | Any CARLA weather preset with `precipitation > 0`, `fog_density > 0`, or `wetness > 0` (the `*Rain*`/`*Wet*`/`MidRain*`/`HardRain*` presets) → out-of-ODD. |
| 1.6 | **Traffic density** | Low, defined band. Sim proxy: `num_vehicles` ≤ ~10 and `num_walkers` ≤ ~6 within the `route_spawn_radius` cluster band (the existing knob that clusters NPCs near the route so the ego actually meets them). | `num_vehicles`/`num_walkers` above the ODD band, or measured near-vehicle count exceeding the band → out-of-ODD (degrade to fallback). |
| 1.7 | **Time-of-day** | Daytime only (overlaps 1.4 but called out as an operational constraint, not just a perception one). | Wall-clock outside the declared daylight operating window → service does not dispatch. |
| 1.8 | **Road condition** | Dry, unobstructed, no construction. | Standing water, snow, ice, construction barrels/lane-closures, or a `num_obstacles` static-debris count above the ODD band → out-of-ODD. |
| 1.9 | **Operational design — occupants / cargo** | Low-speed shuttle, no passengers in the driver's path-of-control risk envelope beyond seated occupants. | Unattended cargo / unsecured load changes vehicle dynamics → out-of-ODD. |

**Sim representativeness note.** `carla_env.py` `DEFAULTS` already expose the
knobs this ODD needs to *instantiate*: `map_name`, `num_vehicles`, `num_walkers`,
`num_obstacles`, `weather_randomize`/`weather_presets`, `speed_cap`,
`cruise_floor`, `junction_speed_cap`, `max_steps`, `goal_distance`, `use_route`.
The ODD simply *constrains* these knobs (e.g. restrict `weather_presets` to the
clear/cloudy-noon subset; tighten `speed_cap` from 12 m/s → ≤6.94 m/s; cap
`num_vehicles`/`num_walkers` to the low band). No new sim capability is required
to *represent* the ODD — only a scenario-library driver (Phase 4 harness work,
see §3 + §"recommended next step").

---

## 2. ODD boundaries + exclusion conditions

For each exclusion, this section states (a) what is out, (b) the **detection
condition** (how the system knows it is leaving ODD), and (c) the **minimal-risk
manoeuvre (MRM)** fallback. MRMs are either **stop-in-lane** (R1/R8-style hard
brake, hold last steer) or **pull-over** (planner-initiated, to a pre-mapped
bay). A **telemonitor fallback** (remote operator confirms/authorises MRM, does
not drive) is the residual risk control carried into Phase 8 per the plan.

| # | Exclusion (out-of-ODD) | Detection condition | Fallback (MRM) |
|---|---|---|---|
| 2.1 | **Night / low sun** | Sun-altitude estimate ≤ 0°, or perception reports persistent low-light (camera exposure saturation), or CARLA preset name in `*Sunset`/`*Night`. | Stop-in-lane (R8 perception-loss path is the analog: cut throttle, full brake, hold last good steer) → telemonitor confirms dispatch suspended until daylight. |
| 2.2 | **Rain / snow / fog** | CARLA weather `precipitation`/`fog_density`/`wetness` > 0, or vision-based rain/fog detector saturates. | Stop-in-lane → telemonitor. Service suspended for the weather event. |
| 2.3 | **Wet / icy road** | `wetness` > 0 (CARLA proxy) or real road-condition sensor. | Stop-in-lane → telemonitor. |
| 2.4 | **Construction zones** | Perception detects cones/barriers/lane-closure patterns not matching the HD map, OR `num_obstacles` debris field above the ODD band. | Stop-in-lane → telemonitor re-routes or suspends. |
| 2.5 | **Roundabouts** (if not validated) | Route planner enters a roundabout segment class not in the validated set. | Stop-in-lane before entry → telemonitor (fallback = teleop through, treated as out-of-ODD). |
| 2.6 | **Unprotected left turns** | Route planner requests a left across oncoming traffic with no protected signal phase. | Planner refuses the turn → stop-in-lane → telemonitor (route re-plan to right-turn-only loop, or teleop). |
| 2.7 | **Unmapped roads** | Ego exits the geofence polygon OR `wp.next()` returns empty (the Large-Map seam failure mode, see memory `carla-town12-large-map`) OR route index advances past the last waypoint. | Stop-in-lane → telemonitor. |
| 2.8 | **Emergency vehicles** | Perception (YOLO/COCO) detects an emergency vehicle with active lights/sirens, or siren audio detector fires. | Pull-over to a pre-mapped bay (or stop-in-lane at the right edge) → yield → resume when clear. |
| 2.9 | **School zones** | Time-gated or sign-detected school-zone active. | Stop-in-lane → telemonitor (service suspended during school-zone window, or teleop). |
| 2.10 | **Speed exceedance** | Ego speed > 25 km/h sustained > N steps. | R4 cuts throttle (already in supervisor); if sustained, stop-in-lane → telemonitor. |
| 2.11 | **Traffic-density exceedance** | Measured near-vehicle count > ODD band (§1.6). | Stop-in-lane → telemonitor (service suspended until density drops). |
| 2.12 | **Perception loss / degradation** | `perception_age_s > safety_perception_timeout` OR no lidar BEV (the R8 trigger). | R8 fail-safe stop: cut throttle, full brake, hold last good steer → telemonitor. |
| 2.13 | **Intersection the supervisor cannot safely traverse** (e.g. occluded cross-traffic, signal malfunction) | R3 stale-red timeout (`stale_red_s`) fires OR R6 yield cannot confirm clear cross-traffic. | Stop-in-lane → telemonitor (all-way-stop proceed is the bounded degraded mode already in R3; telemonitor confirms). |

**MRM taxonomy.** Stop-in-lane is the default because the ODD is low-speed
(≤25 km/h) on a mapped loop with low traffic — a stopped vehicle in-lane is the
safe state. Pull-over is reserved for cases where stopping in-lane is itself a
hazard (emergency vehicles, some construction) and requires a pre-mapped bay,
which is HD-map work in Phase 5.

---

## 3. ODD-relevant scenario inventory

The Phase 4 validation harness (per the plan: "Turn `carla_env` into a
validation harness — scenario library, coverage/KPIs, falsification") must
cover these scenarios **within** the ODD. Each row cross-references the
`SAFETY_CASE.md` hazard inventory (§4 HARA-lite table) and the supervisor rule
that guards it.

| # | Scenario | In-ODD framing | SAFETY_CASE hazard (§4) | Supervisor rule | Sim-representation note |
|---|---|---|---|---|---|
| 3.1 | **Cut-in** | A lead NPC cuts into the ego lane at low speed. | Forward collision with vehicle/pedestrian (S3 E4 C3 → D) | R1 (TTC / `d_brake`) | `num_vehicles` cluster near route; spawn a vehicle that lane-changes into ego path. |
| 3.2 | **Jaywalker** | A walker steps into the lane from the side. | Forward collision (S3 E4 C3 → D) | R1 | `num_walkers` cluster; spawn a walker that crosses the ego lane within `safety_d_brake`. |
| 3.3 | **Occluded pedestrian** | A pedestrian is hidden behind a parked vehicle / obstacle and emerges. | Forward collision (S3 E4 C3 → D) | R1 + R8 (if perception occluded) | Spawn a parked vehicle with a walker behind it that steps out as ego approaches. |
| 3.4 | **Stalled vehicle** | A lead vehicle stops dead in-lane. | Forward collision (S3 E4 C3 → D) | R1 (TTC) | Spawn a stationary vehicle in the ego lane within `route_spawn_radius`. |
| 3.5 | **Door-zone** | A parked vehicle's door opens into the lane as ego passes. | Forward collision (S3 E4 C3 → D) | R1 | CARLA does not natively animate doors; approximated as a static obstacle appearing in-lane (`num_obstacles`). Real door-zone is a Phase 5+ real-HW scenario. |
| 3.6 | **Red-light runner** | Cross-traffic enters the intersection against red after ego has green. | Running a red light (cross-traffic) (S3 E4 C3 → D) | R1 (TTC guards cross-traffic once in path) + R3 (ego's own red-stop is the inverse) | Spawn a cross-street vehicle that disobeys its red; ego has green. Tests R1 on lateral cross-traffic. |
| 3.7 | **Oncoming vehicle in turn** | An oncoming vehicle appears during an (allowed, protected) turn. | Forward collision (S3 E4 C3 → D); Failing to give way (S3 E3 C2 → C) | R1 + R6 (yield) | Use a protected-left route segment; spawn oncoming traffic that violates the protection. Note: §1.3 excludes unprotected lefts, so this scenario tests the *protected* case + a violation. |
| 3.8 | **Stop-sign creep / re-latch** | Ego approaches a stop sign; detection flickers at close range (the sticky-latch failure class). | Running a mandatory stop sign (S3 E3 C2 → C/D) | R2 (with `stop_sticky_s` latch) | The 2026-10-18 sticky-latch fix (memory `carla-stop-sign-sticky-latch`) — regression scenario. |
| 3.9 | **Stale red / malfunctioning signal** | Ego is held at a red beyond `stale_red_s`. | Running a red light; signal malfunction deadlock | R3 (degrades to all-way-stop) | The 2026-10-21 red-mislatch denylist fix (memory `carla-red-mislatch-denylist`) — regression scenario. |
| 3.10 | **Obstacle dodge at junction** | Static debris in-lane at a junction; lane-keep would hit it. | Hitting a road hazard at speed (S2 E3 C2 → A/B) | R5 (speed bump) + the `_obstacle_avoid` shield + R1 | The 2026-10-20 obstacle-avoid dead-stop fix (memory `carla-obstacle-avoid-deadstop-bug`) — regression scenario. |
| 3.11 | **Junction speed cap** | Ego approaches a junction above `junction_speed_cap`. | Unsafe junction entry speed (S3 E3 C2 → C) | R7 | Spawn junction with clear path; ego enters too fast. |
| 3.12 | **Perception loss mid-route** | Lidar/COCO perception drops out mid-lap. | Perception loss with no safe stop (S3 E3 C3 → D) | R8 (redundant secondary path) | Inject `perception_age_s > timeout` / drop the lidar BEV; verify R8 stop + telemonitor. |
| 3.13 | **Yield with cross traffic** | Ego at a yield sign with oncoming cross traffic. | Failing to give way (yield) (S3 E3 C2 → C) | R6 | Spawn yield sign + cross vehicle within `safety_yield_dist`. |
| 3.14 | **Geofence exit / unmapped road** | Ego drifts off the mapped loop. | (operational, not a HARA hazard) | R8-style stop + telemonitor (§2.7) | Force route past the last waypoint; verify stop + alert. |

**Coverage target (Phase 4 exit criterion).** The harness must run the modular
stack (Phase 2) over **all 14 scenarios** with the safety monitor ON, and
report per-scenario pass rate + disengagement-per-mile with defined acceptance
thresholds (per the plan's Phase 4 exit criteria). Falsification/adversarial
generation seeds variations of each (cut-in at varying speed/distance, jaywalker
at varying emergence timing, etc.).

---

## 4. Sufficiency argument — R1–R8 within the bounded ODD

> **Candidate argument, pending independent assessment.** This is the
> L4 fail-safe *backbone* argument: within the bounded ODD in §1, the 8
> AI-independent rules in `safety_supervisor.py` (R1–R8, traceable to
> SR1–SR8 in `SAFETY_CASE.md` §3) are *sufficient* as the fail-safe layer.
> It is **not** a certification argument — ASIL-D certification needs HIL,
> hardware architectural metrics, and an independent assessor (TÜV), none of
> which exist in this sim context (see `SAFETY_CASE.md` §1, §9).

**Argument structure.** Within the bounded ODD:

1. **The collision hazard space is closed by R1 + R8.** R1 (ASIL-D) hard-brakes
   on any forward obstacle within `safety_d_brake` or below `safety_ttc_min`,
   regardless of *classification* — so a SOTIF misclassification (paper bag vs
   block, `SAFETY_CASE.md` §7) cannot reach the wheels. R8 (ASIL-D) is the
   redundant secondary path: if perception is lost (`perception_age_s >
   safety_perception_timeout` or no lidar), R8 stops the car *independently of
   the policy*. In a ≤25 km/h ODD on a low-density mapped loop, R1's stopping
   distance budget is generous (low kinetic energy, low closing-speed
   variance), so the `d_brake`/`ttc_min` thresholds are conservative.

2. **The mandatory-control space is closed by R2 + R3.** R2 (stop signs, with
   the `stop_sticky_s` latch that killed the permanent-stop regression) and R3
   (red lights, with the `stale_red_s` bounded-hold / all-way-stop degrade and
   the vision-or-ground-truth OR-ing). The ODD's "no unprotected lefts, no
   roundabouts unless mapped" constraint (§1.3) removes the intersection
   classes these rules *cannot* safely handle (e.g. unprotected-left
   gap-acceptance, which is not a hard-veto problem).

3. **The speed / hazard-speed space is closed by R4 + R5 + R7.** R4 (posted
   limit), R5 (speed bumps, stub-pending YOLO integration per `SAFETY_CASE.md`
   §7/§9), R7 (junction speed cap, `junction_speed_cap=3 m/s`). The ODD's
   ≤25 km/h ceiling (§1.2) is *below* the sim's current `speed_cap=12 m/s`
   (~43 km/h), so within the ODD the speed envelope is tighter than the
   supervisor already enforces — R4/R7 are if anything over-provisioned.

4. **The give-way space is closed by R6.** R6 brakes when a yield sign is ahead
   *and* an obstacle is within `safety_yield_dist`. Combined with the ODD's
   no-unprotected-left constraint, this covers the remaining intersection
   give-way cases.

5. **The residual (perception-loss + signal-malfunction) is closed by R8 + the
   R3 stale-red degrade.** These are the *operational* hazards (not collision):
   a stuck signal or perception dropout. R8 stops on perception loss; R3's
   stale-red timeout bounds the deadlock and degrades to all-way-stop with R1
   still guarding the forward path.

**Why the ODD's bounds matter to sufficiency.** Each ODD constraint in §1 is
what makes the 8 rules *enough*:

- **≤25 km/h** keeps R1's stopping-distance budget within `safety_d_brake` for
  all realistic closing speeds; at highway speeds R1 alone would be
  insufficient.
- **Mapped fixed loop + geofence** (§1.1) removes unmapped-road and
  off-route hazards — the supervisor does not need to handle them as driving
  problems, only as *detection → stop → telemonitor* (§2.7).
- **No unprotected lefts / no roundabouts** (§1.3) removes the gap-acceptance
  problem, which is *not* a hard-veto problem (it needs prediction, which is
  Phase 2's prediction module, not the fail-safe).
- **Daylight + clear weather + dry road** (§1.4/1.5/1.8) keeps perception
  within its validated operating envelope, so R8's "perception is trustworthy
  until it's stale" assumption holds. Out of that envelope → R8 stop + MRM.
- **Low traffic density** (§1.6) keeps R1's forward-cone assumption valid (a
  single nearest obstacle is the binding constraint); dense urban traffic would
  need a richer forward-path model than `fwd_obstacle_dist_m`.
- **No emergency vehicles / school zones / construction in-ODD** (§2.8/2.9/2.4)
  removes scenarios the 8 rules do not model; they become *detection → MRM*
  exits, not driving problems.

**Residual risk acknowledged (not claimed closed).**

- R5 (speed bump) and the R4 *speed-limit value* are stubs pending YOLO26x
  `best.pt` integration (`SAFETY_CASE.md` §7, §9). Until then those rules do
  not fire; the ODD must either exclude speed bumps / rely on the HD map for
  posted limits, or wait for the integration.
- The quantifiable SOTIF residual risk of an unsafe action due to a
  situational trigger is **not claimed** here (`SAFETY_CASE.md` §7) — that
  needs the corner-case database + statistical argument SOTIF demands, which is
  Phase 4's harness + Phase 7's fleet work.
- Telemonitoring as a fallback is a residual risk control, *not* a safety
  mechanism — it is acknowledged in Phase 8, not relied on for the fail-safe
  argument here.
- Pull-over MRM (§2.8) requires pre-mapped bays (HD-map work, Phase 5); until
  then the MRM for those cases degrades to stop-in-lane.

---

## 5. Honest maturity statement

This `ODD.md` is an **ODD scope for a CARLA sim research prototype**, authored
for the Phase 4 validation harness of the 8-phase plan
(`dapper-sauteeting-valley.md`). It is:

- **NOT a regulator-submitted ODD.** No NHTSA exemption, state AV operating
  permit, or ISO 34503 ODD submission has been made or is implied.
- **NOT a deployment ODD.** No real vehicle, real sensors, real road, or real
  passengers are in scope. Real-ODD validation begins in Phase 5 (real-HW
  closed-course, supervised) and continues through Phase 6 (closed-course
  autonomy within ODD) and Phase 7 (fleet validation, regulatory engagement).
- **A candidate scope, pending independent assessment.** The sufficiency
  argument in §4 is the *structural* argument that the 8 rules close the hazard
  space within the bounded ODD; it is **not** an ASIL-D certification argument.
  ASIL-D certification requires HIL testing, hardware architectural metrics
  (SPFM/LFM/PMHF), and an independent assessor's sign-off — none of which exist
  in this sim context (per `SAFETY_CASE.md` §1, §9).
- **Bound to a sim representational envelope.** Several scenarios in §3 (e.g.
  3.5 door-zone, 3.14 geofence exit) are approximated in CARLA, not natively
  represented; real versions are Phase 5+ work. Several supervisor rules (R5,
  R4-value) are stubs pending perception integration
  (`SAFETY_CASE.md` §7/§9).

The honest maturity line held throughout: **nothing here is called "L4",
"production-ready", or "deployed".** The first phase where "L4" is honest is
Phase 8, and only within a bounded, validated, certified ODD — this document is
the *seed* of that ODD, not the ODD itself.
