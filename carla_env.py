"""CarlaRLEnv — a Gymnasium RL environment wrapping CARLA 0.9.16.

Timestep contract (the point of this file):
    * Synchronous mode  -> the client drives every tick (deterministic, reproducible).
    * fixed_delta_seconds = 0.05  -> 20 Hz physics (CARLA's recommended fixed step).
    * step() repeats the action over `frame_skip` ticks (default 4) -> 5 Hz control
      rate at 20 Hz physics. This action-repeat is the standard CARLA-RL setup and is
      what makes the timesteps "appropriate": high-rate stable physics, low-rate
      decisions, fully deterministic.

Observation: Dict {
    "camera": Box(frame_stack, H, W, 3) uint8     # front RGB, frame-stacked (signs/lanes/lights)
    "lidar":  Box(frame_stack, G, G) float32      # BEV occupancy grid, frame-stacked (MAIN: geometry/obstacles)
    "state":  Box(12) float32                     # [speed_kmh, heading_err, lateral_offset, steer,
                                                  #  red, yellow, green, dist_to_next_light_m,
                                                  #  stop_sign, yield_sign, speedlimit_sign, dist_to_next_sign_m]
                                                  #  -- the policy READS the traffic-light AND traffic-sign
                                                  #  state directly (one-hot + distance), not just inferred
                                                  #  from 80x160 pixels; RGB camera kept as the visual channel.
}
Action:      Box([-1, 0, 0], [1, 1, 1])           # (steer, throttle, brake)
"""
from __future__ import annotations

import math
import random
import time
from collections import deque
from typing import Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    import carla  # type: ignore
except ImportError:
    carla = None  # type: ignore

from spawn_utils import (
    SensorManager,
    destroy_actors,
    load_map,
    spawn_ego,
    spawn_obstacles,
    spawn_vehicles,
    spawn_walkers,
)
from safety_supervisor import (
    SafetyConfig,
    SafetySupervisor,
    VehicleState,
    PerceptionSnapshot,
)
from sign_reader import SignReader
from coco_perception import CocoPerception, TL_CLASS as COCO_TL_CLASS

# --- physics / control defaults (see module docstring) --------------------
FIXED_DELTA_SECONDS = 0.05   # 20 Hz physics
DEFAULT_FRAME_SKIP = 4        # -> 5 Hz control
DEFAULT_FRAME_STACK = 3

# Latest forward-hemisphere lidar points (N,4) sensor frame x=forward/y=right/
# z=up, stashed each BEV build so train_sb3 can render a FORWARD-facing range
# view for the web feed (a normal car's lidar shows points AHEAD, not a top-
# down map). The agent's obs (the top-down BEV) is unchanged -- this is for
# display only.
LIDAR_FWD_PTS = [None]

DEFAULTS = dict(
    host="localhost",
    port=2000,
    tm_port=8000,
    map_name="Town01",
    num_vehicles=20,
    num_walkers=10,
    num_obstacles=8,           # random static roadwork/debris props scattered on
                                # lanes (cones / barriers / debris). Hardens the
                                # agent to "errors in the road": it must READ the
                                # obstruction from the lidar BEV and steer around
                                # it. Ray-cast lidar hits them; collision fires on
                                # contact. See spawn_obstacles in spawn_utils.py.
    obs_width=160,
    obs_height=80,
    fov=90.0,
    annotate_feed=True,       # ground-truth overlay on the live feed (lights by
                              # state / stop-yield-speed signs / stop-line /
                              # vehicles + speed-HUD). CPU-only pinhole project,
                              # no perception service -> no training cost.
    frame_skip=DEFAULT_FRAME_SKIP,
    frame_stack=DEFAULT_FRAME_STACK,
    no_rendering_mode=False,
    quality_level="Low",
    goal_distance=200000.0,     # 200km -- UNREACHABLE in 4000 steps, so the
                                # goal-termination block never fires; success
                                # = surviving to max_steps (the achievable
                                # clean-drive target, pivoted down from 64k).
    # --- route-following (L4 mission layer) --------------------------- #
    # OFF by default: the running 70.6M PPO is 12-state (features_dim=652).
    # use_route=True grows state to 13 (features_dim=653) + needs the
    # route-BC surgical checkpoint (train_bc.py 652->653 zero-init) + a clean
    # PPO recycle. Inert when False: no route_planner import, no obs change,
    # no behavioral change -> safe alongside the running 12-state PPO.
    use_route=False,
    route_sampling_resolution=2.0,  # m between route waypoints (planner graph)
    route_dest_min_m=80.0,          # min spawn->destination straight distance
    route_dest_max_m=400.0,         # max spawn->destination straight distance
    route_complete_bonus=50.0,      # reward for reaching the last route waypoint
    route_advance_bonus=8.0,        # 2026-11-27: DENSE per-waypoint bonus (fires each
                                    # time _route_idx advances). route_complete_bonus
                                    # only fires on full completion (unreachable at
                                    # 87% crash -> zero turn signal). This gives a
                                    # dense +8/waypoint gradient toward junction
                                    # traversal. Set 0 to disable.
    route_spawn_radius=30.0,        # m: when use_route, cluster NPC vehicles /
                                    # walkers / obstacles within this lateral
                                    # distance of a route waypoint so the ego
                                    # actually MEETS them (vs scatter map-wide --
                                    # on Town12's 100km^2 / 10422 spawn points,
                                    # 120 random vehicles = ~1/km^2 = empty roads)
    route_lookahead_m=8.0,          # how far ahead the target waypoint sits
    route_advance_radius=3.0,       # m: advance route_idx when ego within this
    episode_log_path="",        # DURABLE episode-termination log (JSONL in the
                               # project dir -- survives /tmp truncation + PPO
                               # recycles). Empty = disabled. One line per
                               # episode end with reason (crash/offroad/idle/
                               # success/max_steps), per-ep step, cumulative
                               # num_timesteps, speed, location. Added 2026-11-18:
                               # collisions previously terminated SILENTLY (only
                               # [idle] TERM printed), so the "zero crashes over
                               # 200M" claim was UNMEASURABLE. This makes it
                               # auditable end-to-end.
    idle_term_steps=100,      # IDLE-TERMINATOR: >this many consecutive (LOWERED
                               # 150->100 2026-10-17: faster kill on any residual
                               # sit -> the value-down signal hits sooner so a
                               # stuck policy can't bank -6/step for 150 steps.
                               # Gated OFF at stopped_at_red/stop/... so legit
                               # yields (<20s sim at 5Hz) are unaffected).
                              # low-speed steps while NOT at a red/stop -> terminate
                              # the episode. Kills the "sit to survive" exploit:
                              # +k_survival makes stationary-but-alive a stable
                              # equilibrium (measured 91% of early-rollout steps at
                              # speed 0.00) that the slow_penalty can't escape (value
                              # net adapts -> advantage ~0; low action std never
                              # samples throttle>0.3 to discover "move -> +reward").
                              # 150 steps = 30s sim (frame_skip 4 x 0.05). Gated OFF
                              # at red/stop so correct waiting still survives. This is
                              # a TERMINATION change only -- touches NO reward
                              # coefficient, so it cannot disturb the crash-cycle
                              # balance (k_survival/slow_penalty untouched).
    idle_speed_thresh=0.3,    # below this lane-forward m/s counts as idle.
    max_steps=4000,             # SUCCESS HORIZON -- a clean run truncates here
                                # = a completed continuous drive ("win"). Was
                                # 64000 (unreachable -- ep_len stuck ~130 for
                                # ~19h, never approached the cap). Pivoted to
                                # 4000 (user: "make episodes shorter", a few
                                # thousand) so the bar is achievable: as the
                                # tightened std (0.050) cuts noise-induced
                                # crashes, natural ep_len can climb toward
                                # 4000 and actually reach the cap = a real
                                # win signal. crash/offroad/red-run still
                                # terminate. Ramp up later once 4000 is hit.
    seed=0,
    # --- LiDAR / BEV grid -----------------------------------------------
    # The lidar is the PRIMARY observation (geometry / obstacle / free-space
    # structure), the camera the SECONDARY one (signs / lane paint / lights).
    # A 32-ch ray-cast lidar (roof, z=1.4 m) -> a surround BEV occupancy grid
    # GxG covering +-lidar_range metres in x (fwd/back) and y (left/right),
    # frame-stacked for velocity inference. Obstacle points only (z-filtered
    # above the ground plane); empty road = 0, cars/walls/peds = bright.
    use_lidar=True,
    lidar_range=24.0,           # BEV half-extent (m) -> grid covers +-24 m
    lidar_grid=96,             # G: grid resolution (0.5 m cells at 24 m range)
    lidar_z_filter=-1.0,        # sensor-frame z (m) above which a point counts as
                                # an obstacle (ground is ~-1.4 at roof mount;
                                # -1.0 keeps car upper-bodies + taller objects,
                                # drops the flat road so it reads as free space).
    tl_obs_range=60.0,          # metres: report the nearest traffic light ahead
                                # within this range (so the policy sees an
                                # approaching light BEFORE the stop-line trigger
                                # box, not only once inside it).
    sign_obs_range=40.0,        # metres: report the nearest traffic SIGN ahead
                                # within this range (stop / yield / speed-limit).
                                # The policy READS the sign meaning directly from
                                # the state (one-hot + distance), like the traffic
                                # light, so it can condition on a stop sign from
                                # step 0 -- the RGB camera is kept as the visual
                                # channel so the policy can ALSO learn to recognise
                                # signs by appearance.

    # reward weights — EXPLOIT-PROOFED against the known reward-hacking
    # patterns: parked-car, creep-then-crash, speed-crash, and circling/
    # sideways path-farming. The previous "faster is always better" linear
    # progress term + a FIXED crash penalty made "drive fast into a wall"
    # net-positive (progress farmed per step outpaced the one-time crash
    # cost) — exactly the degeneration seen at ~40k steps (ep_len 184->19,
    # ep_rew climbing toward zero). Design goal now: the per-step optimum is
    # "cruise at ~6-8 m/s, centered, no crash"; going faster than speed_cap
    # is penalized, and a crash costs MORE the faster it happens.
    k_progress=0.6,             # +0.6 per (m/s) of lane-forward speed, CAPPED at
                                # speed_cap. Capping kills the speed-crash runaway.
    k_centering=2.0,            # +2.0 max (RAISED 1.0->2.0 2026-10-17: 70.6M drifts to
                                # |lat|1.3m — centering was under-weighted vs progress
                                # 4.8, so the policy understeered off-centre and the
                                # reactive shield caught it -> bang-bang oscillation.
                                # Stronger PROACTIVE pull so the policy holds centre
                                # BEFORE the shield fires. Still < progress, still
                                # gated >3 m/s so a parked car can't farm it). ONLY
                                # when moving (>3 m/s) — gated so a
                                # parked/creeping car can't farm it. Raised from 0.5
                                # for stricter lane-centering; still never dominant
                                # over progress (4.8 at cruise vs 1.0 centering max).
    k_steer_jitter=0.3,    # 2026-11-27: 0.6->0.3. Was calibrated for std=0.050; now
                           # std=0.135 (restored exploration floor) makes it 2.7x
                           # more punishing on noise (-0.091/step) -- a constant
                           # drag pulling the mean toward LESS steering, fighting
                           # the turn exploration we just enabled. Genuine
                           # oscillation still caught by k_steer_jerk.
                           # per step -> the crash-loop. 0.3 keeps a light
                           # penalty on noisy steer intent without punishing
                           # sustained turns. See [[carla-ppo-std-blowup]].
    k_steer_jerk=1.0,     # 2026-11-27: 3.0->1.0. WORST exploration-fighter: fires
                          # everywhere (no gate), at std=0.135 cost -0.79/step from
                          # pure noise (was -0.29 at std=0.050). Constant gradient
                          # toward less steering = opposite of turn-learning. 1.0
                          # restores old noise-cost ratio; sustained L-R sway still
                          # has high jerk regardless of coefficient.
                           # 2.0->0.6 (same rationale -- the crank is obsolete
                           # under the std clamp). Punishes rapid L-R
                           # oscillation / swerving while letting smooth
                           # sustained turns pass (~0 jerk). Stronger anti-sway
                           # lever than jitter alone: a slow L-R sway has small
                           # per-step Δ but high jerk. See _evaluate.
    # Per-step steering RATE LIMIT (max |Δsteer| applied to the vehicle per
    # control step). Control runs at 5 Hz (frame_skip=4 @ 0.05s), so 0.20/step
    # = a full lock-to-lock swing (~2.0) in ~2.2s -- responsive enough to take
    # a junction turn, but it PHYSICALLY CANNOT do the violent full-lock-left
    # then full-lock-right "last-second thrash" a saturated-std policy emits.
    # The policy's raw action[0] is still recorded in _last_steer for the
    # k_steer_jitter reward; only the APPLIED steer is rate-limited, so the
    # policy is still penalized for noisy intent even though the car can't
    # follow it instantly. A mild, realistic actuator constraint (real cars
    # can't snap steering lock-to-lock in one frame).
    steer_rate=0.30,            # TIGHTENED 0.40->0.30 (2026-10-16): the 0.40 era's
                                # premise ("policy is STEADILY +1.0, not oscillating,
                                # nothing to damp") NO LONGER HOLDS -- the 70.12M diag
                                # shows over-correction oscillation on straights: the
                                # mean flips sign ±0.20 every few steps (Δ0.40) and a
                                # 0.40 rate-limit lets the FULL flip through in one step
                                # -> overshoot center -> correct back -> swerve. 0.30
                                # spreads a Δ0.40 flip over ~1.3 steps so the car settles
                                # instead of snapping. KEPT above the old 0.20 (which
                                # kissed curbs on lane-keep wall-recovery): a Δ1.4 lane-
                                # keep correction now takes ~4.7 steps (vs 0.40's 3.5) --
                                # 1.2 steps slower, acceptable since lane-keep fires at
                                # the 1.2m threshold with room to correct.
    # --- Micro-swerve KILLERS (2026-10-16): the live diag showed the policy
    # MEAN chatters at low amplitude (-0.04..+0.08 alternating) with lk=0
    # (lane-keep shield NOT firing) -- the std clamp kills NOISE but not a
    # wobbly MEAN, and steer_rate (0.40) doesn't attenuate a 0.12 Δ (it only
    # caps big swings), so the wiggle reaches the wheels fully. Two new
    # deterministic levers that don't depend on the policy learning anything:
    steer_deadband=0.07,   # zero policy steer below this (sub-0.07 = chatter,
                           # not a real correction). 2026-10-21 RAISED 0.05->0.07:
                           # the live diag showed the BC policy wobbles to +/-0.067
                           # on straights (applied=-0.067) -- 0.05 let 0.06-0.067
                           # through = the "millimeter corrections" fidget. 0.07
                           # zeros the full chatter band; real turns (>>0.1) and
                           # the lane-keep shield's genuine corrections (added
                           # DOWNSTREAM, unaffected) still pass through.
    steer_smooth=0.25,     # low-pass (IIR) on the applied steer: applied approaches
                           # the rate-limited target at alpha/step. TIGHTENED 0.5->
                           # 0.35 (2026-10-16): the 70.12M policy OVER-CORRECTS
                           # (holds a corrective steer too long, overshoots center,
                           # flips sign) -- a stronger low-pass damps the flip
                           # transient so the car settles instead of oscillating.
                           # A sustained +0.3 turn still converges in ~7 steps
                           # (~1.4s) -- real turns preserved, chatter/over-correct
                           # killed. Does NOT cap peak steer (unlike rate-limit), so
                           # lane-keep wall-recovery still reaches full correction.
                           # TIGHTENED 0.35->0.25 (2026-11-07, user "fix the micro
                           # swervy a bit more"): residual HIGH-FREQ micro-chatter
                           # bleeding through the 0.35 low-pass -- live diag (PPO
                           # 75666000, --demo-assist) showed sign-flipping intent
                           # (-0.18,-1.00,-1.00,-0.25,-0.79,-0.01...) every step; the
                           # wheels got the IIR'd version but the wiggle amplitude was
                           # still visible. Stronger low-pass (alpha 0.25) damps the
                           # micro-wiggle by ~(1-alpha) per step while a sustained
                           # junction turn still converges to 95% in ~11 steps (~0.55s
                           # at frame_skip=1/20Hz) -- real turns preserved, chatter
                           # killed. Peak steer NOT capped (rate-limit/global-cap do
                           # that), so lane-keep wall-recovery is unaffected. ONE-
                           # VARIABLE change (steer_smooth only); loads next recycle.
    # Context-aware steering: penalize |steer| ONLY when the road ahead is
    # straight AND the car is centered AND moving. On a real curve the curvature
    # gate -> 0 (so steering for the turn is free); off-centre the centering
    # gate shrinks (steering to re-centre is free); below 3 m/s it's off. This
    # is the term that kills the residual "swerve on a straight" the jitter/jerk
    # penalties didn't fully remove — jitter/jerk punish the RATE of steer
    # change, this punishes the MAGNITUDE when there's no reason to steer at
    # all. See _evaluate (curve_amount via wp.next(12) forward-vector diff).
    k_straight_swerve=2.0,        # 2026-11-27: 4.0->2.0. At std=0.135 (restored
                                # exploration) the 4.0 cost -0.43/step from noise on
                                # straights (was -0.16 at std=0.050) -- punishes the
                                # exploration we want. Gate still exempts turns/curves;
                                # halving restores old ratio. A bad MEAN (±0.3) still
                                # pays -0.60/step -> deterred.
                                # k_survival=2.0/step dominance, the eased 2.0
                                # made a swerve cost only ~1.2/step out of +5.6,
                                # so the policy MEAN drifted swervy again
                                # ("swerving again"). The clamp (0.049) kills
                                # exploration NOISE; it does NOT deter a swervy
                                # MEAN -- that needs this penalty. 4.0 deters
                                # MEAN swerve but a clean straight drive
                                # (|steer|~0) pays ~0 of it, and +k_survival=2.0
                                # keeps long driving net-positive (so 4.0 does
                                # NOT re-trigger the crash-loop, unlike the old
                                # 6.0 pre-survival). Gated to
                                # straights+centered+moving so it CANNOT punish
                                # steering for a real turn or to re-centre.
                                # See [[carla-ppo-std-blowup]] / [[carla-dead-red-penalty-and-latch]].
    k_time=0.01,             # per-step TIME PENALTY (tiny anti-idle nudge). NOTE:
                             # this is SUBTRACTED in the reward (- cfg["k_time"]),
                             # NOT a bonus -- raising it makes long driving MORE
                             # expensive (the opposite of a survival bonus). Was
                             # mistakenly cranked 0.01->0.5 thinking it was a
                             # survival bonus; that made the crash-loop WORSE
                             # (ep_len peaked 163 then collapsed to ~80).
                             # REVERTED to 0.01. The real survival bonus is the
                             # separate +k_survival term below.
    k_survival=0.5,          # 2026-11-27: 0.0->0.5 (user-approved). Was 2.0 (sit-to-
                             # survive root) -> reverted to 0.0 on 2026-10-10. Now
                             # restored at 0.5 (NOT 2.0): under shields-off + restored
                             # exploration + the stop-sign-well fix (latched bonus +
                             # idle terminator fires) + headway-waiver fix, sitting
                             # still = -6.0(slow)+0.5 = -5.5/step (still punished) +
                             # idle-terminator kills sitting at 100 steps. 0.5 makes
                             # long clean driving clearly profitable (4000-step ep
                             # +2000 survival) WITHOUT re-creating the sit equilibrium.
                             # Revert to 0 if crash-cycling returns.
    # --- DCARW (Dynamic Context-Aware Reward Weighting, EGCARL Yan et al 2025,
    # Information Fusion DOI 10.1016/j.inffus.2025.103606) --- config-gated,
    # DEFAULT OFF so the reward is BYTE-IDENTICAL to today until flipped (no
    # disturbance to the running PPO / cold-start proof; one-variable-at-a-time
    # respected). When ON, scales two existing reward terms by a lead-proximity
    # density proxy (reuses _forward_obstacle_distance fwd_d -- ZERO extra
    # per-step RPC/lidar scan): open road (no close lead) up-weights k_progress
    # (speed/efficiency); a close lead up-weights headway_penalty (safety). v0:
    # lead-proximity proxy, NOT true surround density -- upgrade to a lidar-ring
    # surround count in a later Phase-1 pass; Phase-4 harness instruments true
    # density. See [[carla-l4-production-pivot]] Phase 1.
    dcarw=False,                # master gate; False = reward unchanged from today
    dcarw_speed_boost=0.5,      # +50% k_progress on open road (no close lead)
    dcarw_safety_boost=1.0,     # +100% headway_penalty with a close lead
    k_idle=1.0,                 # smooth slow-penalty: -k_idle*(target_speed -
                                # speed) per step. DOUBLED from 0.5 for a stricter
                                # speed floor — 0 m/s = -6/step, so the car MUST
                                # move (~6+ m/s). Proportional, no cliff to dodge
                                # by creeping (creep-then-crash exploit).
    target_speed=6.0,           # m/s slow-penalty threshold. Kept at 6 so crawling
                                # below 6 is still punished (the car MUST move) --
                                # but it is NO LONGER the cruise optimum, because
                                # speed_cap is now context-aware (see below) and
                                # rises to 12 on a clear straight. The flat cap=6
                                # that made 6 m/s the ceiling taught the policy to
                                # CRAWL -- the direct cause of the "0.3 m/s / too
                                # slow" complaint. With a raised ceiling the policy
                                # is rewarded for speed on straights and learns to
                                # go fast; the 6 stays as the curve/junction floor.
    speed_cap=12.0,             # m/s STRAIGHT-ROAD cruise ceiling. RAISED 6->12
                                # (2026-10-19): the flat 6 actively punished going
                                # fast -- PPO was rewarded for crawling at 6 and
                                # penalized above it, the opposite of "FAST". Now
                                # the EFFECTIVE cap is context-aware (computed in
                                # _compute_reward from curve_gate): 12 on a clear
                                # straight (FAST), interpolating down to
                                # cruise_floor=6 on a curve. Junctions are capped
                                # separately by junction_fast_penalty (3 m/s), and
                                # headway_penalty + the crash terminal keep the
                                # policy from just flooring it into obstacles.
                                # This is the LEARNED variable-speed path (the
                                # policy trains to go fast + slow for hazards),
                                # vs the demo-only throttle floor in view_policy.
    cruise_floor=6.0,           # m/s cap on a full curve (curve_gate=0). The
                                # effective cap = cruise_floor + (speed_cap -
                                # cruise_floor)*curve_gate, so straight=12,
                                # curve=6, gentle curve in between.
    k_fast=1.0,                 # -1.0 per (m/s) above the EFFECTIVE (context-aware)
                                # cap. Unchanged from the proven cap=6 baseline --
                                # only the cap value rose, not the slope, so the
                                # over-punish that tipped the policy into the crawl
                                # optimum (the 2.0 failure) does not recur.
    collision_penalty=120.0,    # 2026-11-27: 80->120 (user-approved). At mean crash
                                # speed 4.34 m/s: 80+12*4.34=132 (old) -> 120+12*4.34=172
                                # (new). Makes the crash cliff deeper so crash-avoidance
                                # is more strongly rewarded; does NOT re-create the old
                                # flattening (k_survival=0.5 not 2.0, per-step progress
                                # keeps returns positive). k_crash_speed=12 unchanged.
                                # single good step (3.6), which flattened episode
                                # returns to ~-187 -> PPO had no variance to learn
                                # from (EV~0, std stuck at 0.88). Now crash@6=152,
                                # crash@8=176 — still >> progress farmable in a short
                                # episode (12 steps * 3.6 = 43), so creep-then-crash
                                # stays unprofitable, but no longer dominates the
                                # return. Idle penalty + speed cap still guard creep.
    k_crash_speed=12.0,         # +12 per (m/s) of speed at crash (eased 25->12).
                                # At 6 m/s a crash costs 152; at 8 m/s, 176 — more
                                # than any progress farmable in a short episode.
    # --- DENSE forward-obstacle / headway BRAKE shaping (the "make it BRAKE"
    # term). The collision_penalty above is TERMINAL + SPARSE — it only fires
    # AFTER the crash, so the policy gets zero gradient while APPROACHING a lead
    # vehicle and never learns "car ahead -> brake" until it has rear-ended many
    # of them. This per-step term closes that gap: within headway_warn m of a
    # tall in-lane obstacle AND closing -> strongly negative, scaled so a fast
    # approach to a close car dominates progress (-> the policy BRAKES). The
    # absence of the penalty when the way is clear IS the reward for headway.
    headway_warn=10.0,          # m: start shaping once a forward obstacle is within this
    k_headway=0.45,             # per-m-of-gap: closeness weight (gap = warn - dist)
    k_close=1.0,                # closing-speed multiplier: approaching fast -> brake HARDER
    # --- Emergency SLAM shield (training-safe last-resort brake). The full
    # supervisor stays OFF during training (the constrained-RL trap), but a
    # <1.7 m imminent-collision SLAM is on during training too -- the "OBJECT
    # <1.7 m -> SLAM THE BREAKS" rule. To keep it from being a free ride (the
    # trap), emergency_shield_penalty fires every time it does, so the policy
    # is PUNISHED for needing it -> learns to brake earlier (the dense headway
    # reward above rewards that) and the shield fires less and less. NOTE: at
    # speed 1.7 m is too late to FULLY stop (v^2/2a ~ 3.6 m @ 6 m/s), so this is
    # the damage-reducer + the "we tried" line; the headway reward + R1 (5 m,
    # demo) are the real prevention. Independent of safety_supervisor.
    emergency_brake_shield=True,  # ON during training (narrow + penalised, not the trap)
    emergency_slam_dist=1.3,      # m: a tall in-lane obstacle closer than this -> brake=1.0.
                                   # LOWERED 1.7->1.3 (2026-10-16): at a red the car
                                   # must close to <1.5 m behind the lead (user spec);
                                   # 1.7 fired first -> it could never get below 1.7.
                                   # Safe: at creep speed (<=1.5 m/s) the stopping
                                   # distance is v^2/2a ~ 0.28 m, so 1.3 m still fully
                                   # arrests a creep. Approach safety is unchanged --
                                   # it's governed by the headway shaping (10 m) + the
                                   # tc red brake (50 m), not this last-resort line.
    tc_stop_gap=1.2,              # m: when stopped at a red behind a lead car, creep
                                   # forward to close to THIS gap (user: <1.5 m), then
                                   # hold brake. < emergency_slam_dist so the SLAM is
                                   # the backstop, the creep controller is the target.
    emergency_shield_penalty=15.0, # reward cost each time the shield fires (no free ride)
    # --- Hardcoded turn signals (blinkers). Legally required; pure
    # deterministic steer -> indicator mapping (no learning impact: lights
    # don't feed back into control/dynamics, so zero trap risk). Left blinker
    # when steering left, right when steering right, both off when straight /
    # stopped. Brake light tracks brake>0.1.
    blinker_steer_thresh=0.12,    # |applied steer| above this -> blinker on
    # --- Lane-departure-prevention nudge (narrow + penalised, like the brake
    # shield). NOT a continuous lane-centrer -- that would be the supervisor
    # trap in its worst form (it would do ALL the steering and the policy would
    # never learn). This only fires at the lane EDGE (|lateral| > threshold) as
    # a last-resort corrective steer toward centre, + a penalty so the policy
    # can't free-ride. The reward's k_lane_dev=2.0/m + centering_term already
    # do the continuous teaching; this is just the "don't leave the road" net.
    lane_keep_shield=True,        # ON during training (edge-only + penalised)
    lane_keep_threshold=0.45,      # m: |lateral offset| beyond this -> corrective
                                   # nudge. LOWERED 1.0->0.45 (2026-10-16): the 1.0
                                   # threshold let the car DRIFT to |lat| 1.0-2.9 m
                                   # before the shield caught it (live diag:
                                   # mean|lat|=1.51 when lk fires, max 2.89), then
                                   # the correction SNAPPED (cap 0.8 saturated nearly
                                   # every fire) -> overcorrect -> oscillation =
                                   # the "still swerving" the user sees. The 2026-10-14
                                   # attempt to lower 0.6->1.0(!) backfired because it
                                   # paired a low threshold with a HIGH gain + the 1.6
                                   # cap. The fix is the FULL smooth-controller triplet:
                                   # fire EARLY (0.45, before momentum builds), LOW gain
                                   # (k_lat 0.25), SOFT cap (0.4) so corrections are
                                   # gentle + continuous, not a reactive bang-bang snap.
                                   # This makes the shield a proportional PD lane-tracker
                                   # in the 0.45-1.6 m band (where most drift lives),
                                   # capping only at extreme excursions.
    lane_keep_k_lat=0.20,         # steer gain per m of lateral offset. (LOWERED
                                   # 0.25->0.20 2026-10-17: independent review found
                                   # the 0.30 RAISE was WRONG DIRECTION -- it pushed the
                                   # shield saturation point (cap/k_lat) to 1.33m,
                                   # exactly the observed |lat|1.3m drift band -> the
                                   # shield yanked AT THE CAP through the whole band ->
                                   # bang-bang (resembles the 2026-10-14 low-thresh+
                                   # high-gain snap backfire). 0.20 moves saturation to
                                   # 2.0m so the correction stays PROPORTIONAL through
                                   # the drift band (gentle pull, no yank); authority at
                                   # the cap unchanged (0.20*2.0=0.4). Paired with the
                                   # stronger proactive centering reward (k_centering
                                   # 2.0, k_lane_dev 3.5) so drift is prevented at the
                                   # source + the shield only needs to be gentle, not
                                   # aggressive). Was LOWERED
                                   # 0.6->0.25 (2026-10-16): at lat=1.0 the old 0.6
                                   # gain + 0.8 cap slammed -0.6 (saturating near
                                   # the cap) -> bang-bang yaw. 0.25 keeps the
                                   # correction proportional (lat 1.0 -> -0.25) in
                                   # the operating band and only reaches the now-soft
                                   # 0.4 cap at extreme drift -> no reactive snap.
    lane_keep_k_head=1.0,         # steer gain per rad of heading error. LOWERED
                                   # 1.8->1.0 to match the gentler lateral gain.
    lane_keep_penalty=5.0,        # reward cost each time the nudge fires (no free ride)
    lk_junction_override=1.3,     # m: even at a junction (lane-keep normally OFF to
                                 # allow turns), |lateral|>this still fires the nudge.
                                 # LOWERED 2.0->1.3 (2026-11-07, user "lane shield"):
                                 # crash-window audit showed ep6 drift to lat -1.90 AT
                                 # a junction -> crash, JUST UNDER the old 2.0 gate ->
                                 # lane-keep never fired -> unchecked drift into a wall.
                                 # 1.3 catches it earlier. Safe because lat = offset
                                 # from the WAYPOINT PATH (not lane centre): a correct
                                 # route-follow turn tracks the waypoints -> lat stays
                                 # <0.5m, so 1.3 only fires on actual path-departure
                                 # (swerving/off-roading), not on legit turns. And the
                                 # corr is capped +-0.4 (gentle nudge, not a fight).
                                 # Paired w/ junction_steer_cap (0.35) the drift can't
                                 # get extreme in the first place; this is the belt-and-
                                 # suspenders that pulls it back if it does. Old: caught
                                 # the 68.76M junction swerve (lat 3.36) that ran reds
                                 # (latch needs a facing ego). Real turns stay <1.3m.
    # --- Traffic-control hard-stop shield (red lights + stop signs). The
    # "IF YOLO/GT sees red OR STOP -> MUST stop, look, if clear go" rule. Fires
    # during training (independent of the full supervisor, which stays OFF in
    # training). Penalty-backed so the policy is punished for NEEDING it ->
    # learns to stop at the line on its own before the shield fires (not the
    # supervisor trap). Replaces the crash-termination of running a red / blowing
    # a stop with a controlled stop -> should LENGTHEN episodes, not collapse.
    # Sources OR'd (strictly safer): GT latched focus light (_tl_focus_red) OR
    # COCO vision red (_yolo_tl_red) for reds; GT stop sign (_near_stop_dist) OR
    # YOLO stop (_yolo_stop_dist) for stops.
    traffic_control_shield=True,  # ON during training (penalty-backed, not the trap)
    tc_red_zone=50.0,            # m: a red light closer than this (our light, facing us) -> gradual brake to a halt over the approach. (2026-10-14: was 8.0 -- but the stop line sits BEFORE the light actor and the latch drops as the car turns into the junction, so 8 m never engaged -> the car ran the red and T-boned cross-traffic. Widened to 50 so braking starts the moment a red is latched, well before the stop line / junction entry. The brake is proportional to proximity so 50 m isn't a hard stop 46 m short.)
    tc_creep=1.5,                 # m/s: below this at a red = "stopped" (hold a light brake, not a fire)
    tc_brake_decel=7.0,           # m/s^2 of deceleration per full brake unit (a_max). brake = required_decel / a_max.
    tc_brake_comfort=2.5,         # m/s^2 target cruise deceleration once the stop zone is entered (comfortable, not a SLAM).
    tc_min_stop_d=6.5,            # m: floor on the stop zone so SLOW cars (<=5 m/s) only begin braking within ~6-7 m of the line (user 2026-10-17: "stop within 6-7 metres"), instead of braking gently far out and halting 30 m short. Fast cars (>5 m/s) get v^2/(2*comfort) ~= 29 m -- gradual over the approach.
    tc_red_facing_dot=0.30,       # LOOSENED -0.25 -> +0.30 (2026-10-21, red-running fix): on Town10HD's ANGLED non-orthogonal junctions the controlling red sits at dot~-0.1 (not <=-0.25), so the strict facing gate REJECTED it before the route-proximity fallback could confirm it's on-route -> NO latch -> the car RAN THE RED ("its RUNNING REDDDDS"). +0.30 accepts angled-junction reds (dot in [-1,+0.3]). Cross-street PERPENDICULAR reds (dot~=0) now pass facing too, BUT route-proximity (tc_route_proximity_m, on-route check) rejects them, and any false latch is released by the STALE_RED denylist after 18.75s. Loosening is SAFE now that the denylist self-heals mislatches -- better to over-latch (false 18.75s stop, then proceed) than under-latch (T-bone cross-traffic). Was -0.25.
    tc_red_slow_scale=0.25,       # ANTI-REWARD-HACK (2026-10-10): scale slow_penalty by this when stopped_at_red (was ZEROED = 0 -> +k_survival made sitting-at-red net +3.49/step, a farmable well). 0.25 -> slow=1.5 at speed 0 -> sitting is +0.49/step (survives > crash, but driving +2-3 > sitting -> agent GOES on green). NOT 1.0 (would re-introduce crash-cycling: sitting -4.01 < crashing-early +48).
    tc_stale_red_steps=375,       # ANTI-DEADLOCK backstop (2026-10-10): if the tc shield holds at a latched red for more than this many consecutive steps -> drop the focus + let the PPO proceed. User spec: "if red anywhere else continue go forward". NOTE: at fixed_delta 0.05 this is 375*0.05 = 18.75 s sim (NOT 75 s -- the old comment mis-stated the delta). Town10HD red phases routinely exceed 18.75 s -> the backstop was tripping on LEGIT reds (car stops, waits, then gets released THROUGH the red = "STILL running reds"). Fixed not by raising the backstop (would deadlock on true mislatches) but by SHORTENING the TL cycle (tc_shorten_cycle) so a real red is ~tc_short_red_s (160 steps << 375) -> the car waits it out + the backstop only catches genuine broken/mislatched lights.
    tc_shorten_cycle=True,        # SHORTEN TL CYCLES (2026-10-19, Town10HD red-running fix): set each light's green/red/yellow phase duration to short sim seconds so a legit red is ~tc_short_red_s (160 steps << tc_stale_red_steps=375) -> the tc_shield waits it out + goes on green, instead of the stale-red backstop releasing the car through a still-red light. Sim-world TIMING change only (durations), NOT an obs/state change -> PPO-safe + no-rollback-safe (no checkpoint shape mismatch).
    tc_short_green_s=8.0,        # s sim green phase
    tc_short_red_s=8.0,          # s sim red phase (160 steps at 0.05 delta, well under the 375-step backstop)
    tc_short_yellow_s=3.0,       # s sim yellow phase
    tc_lane_assoc=True,           # ANTI-MISLATCH (2026-10-10): gate latching on the light controlling the EGO's lane (tl.get_stop_waypoints() road_id + lane_id-sign match) so oncoming (opposite sign) / cross-street (different road) / sibling-phase lights are never latched. Falls back to facing-only if a light's stop waypoints are unknown.
    tc_route_proximity_m=12.0,    # m (2026-10-21 WIDENED 6->12): ROUTE-PROXIMITY mislatch fix -- when a light's stop_waypoints are unknown (Town10HD), only latch it if within this many m of a planned-route waypoint (on our path). 6m was TOO TIGHT -- light POLES sit 5-10m back from the route centerline/stop line, so legit on-route reds were rejected -> ran the red. 12m catches them; off-route cross-street reds still rejected (the real mislatch guard now that facing is loosened). Only active with use_route + a non-empty _route (falls back to facing-only otherwise).
    tc_stop_zone=12.0,            # m: a stop sign closer than this -> due to stop
    tc_stop_dwell_s=1.5,          # s: hold brake after a confirmed stop before looking
    tc_stop_clear_m=6.0,          # m: after dwell, only proceed if the forward path is clear beyond this (all-way-stop give-way)
    tc_stop_clear_past_m=8.0,     # m (2026-10-18): STICKY stop-sign latch. Once served, only reset _tc_stop_served when the ego has DRIVEN PAST the served location by this much -- so a flaky stop_sign_dist that flickers across tc_stop_zone at a direct-on sign can't reset+re-brake the car into a permanent stop. (Bugs: the flicker reset at the old line 1435; same class as the dead steer-jitter + dead-red bugs -- a latch that resets on a noisy signal.)
    tc_shield_penalty=3.0,        # reward cost each fire-step (no free ride -> learn to stop solo)
    # --- Smart obstacle AVOIDANCE shield (steer around, don't dead-stop).
    # Fires after the SLAM + tc shields, only when a tall in-lane obstacle is
    # within avoid_trigger_m at driving speed AND a clear adjacent lane
    # exists. Picks the side away from the obstacle's signed lateral offset
    # (dead-centre -> lidar-clearer side); boxed both sides -> falls through
    # to the slam/stop. Overrides steer toward the gap + eases throttle so it
    # moves PAST the obstacle instead of queueing behind it forever. ON
    # during ExpertDriver demo recording too -> BC demos internalise the
    # dodge (learnable, not a permanent inference crutch).
    obstacle_avoid_shield=True,
    avoid_trigger_m=12.0,         # m: start dodging when a tall in-lane obstacle is closer than this (must be > emergency_slam_dist so the SLAM still wins <1.7m)
    avoid_inlane_y=1.6,           # m: dodge obstacles whose |lateral y|<this (in-path, incl. when the ego has drifted toward it at a junction). Widened 0.8->1.6: the old 0.8 guard bailed on obstacles 0.8-1.5 m off-centre, but at a junction lane-keep is OFF so the ego drifts right (lat~0.8) toward an obstacle that IS in its path -> R1 dead-stop with av=0 (the recurring junction deadlock). |y|>1.6 ~ a true corner pole beyond the R1 cone (±1.8) -> leave to lane-keep/slam. The _dodge_side_clear lidar check is the real cross-traffic gate either way.
    avoid_steer_k=0.55,           # dodge steer magnitude (signed: +/- away from obstacle)
    # --- Route-following shield (pure-pursuit the route waypoint at junctions).
    # The BC'd command column is weak (norm ~0.014), so the policy under-steers
    # junctions and lane-follows straight through. This shield GUARANTEES the
    # turn at inference by pure-pursuit-ing _target_wp when a turn is commanded
    # at a junction -- mirrors expert_driver.py's turn branch so BC labels stay
    # consistent (the policy imitates the SAME steer -> column strengthens over
    # future re-BCs; the shield is the bridge until then).
    route_follow_shield=True,
    route_follow_k=1.6,           # pure-pursuit gain (matches ExpertDriver.k_pursuit)
    route_follow_clear_gate_m=8.0, # m (2026-10-25 red-release right-swerve crash
                                   # fix): at a junction where the route commands a
                                   # turn, YIELD (full brake + hold nose) until the
                                   # forward path is clear beyond this, THEN commit
                                   # the turn. Prevents turning into oncoming/cross
                                   # traffic at cruise speed when the red (or the
                                   # stale-red backstop) releases -- R1 catches that
                                   # too late (live: obs_d 3.3-4.0 m @ 4.2-4.95 m/s =
                                   # 0.67 s to impact -> crash). 8 m @ ~5 m/s = 1.6 s
                                   # yield window; tunable. R1 still hard-stops <1.7 m.
    # --- Weather randomization (domain randomization). FREE per-step: a single
    # world.set_weather() call on episode reset, no extra camera/sensor cost
    # (unlike FLIR). Makes the RGB branch robust to rain / overcast / sunset /
    # night (the lidar BEV is largely unaffected by CARLA weather -- rain is
    # mostly visual; CARLA weather doesn't reduce tire friction by default, so
    # dynamics are stable). Strengthens the "drives in varied conditions" pitch.
    # NOTE: CARLA has no distinct "thunder" preset (no lightning mechanic) --
    # HardRain/MidRain cover the storm feel.
    weather_randomize=True,       # ON: pick a random preset each episode
    weather_presets=None,         # None -> the built-in spread below (clear/cloudy/wet/rain x noon/sunset/night)
    k_lane_dev=3.5,             # PROGRESSIVE lane-departure penalty: -3.5 per metre
                                # (RAISED 2.0->3.5 2026-10-17: at |lat|1.3m the old
                                # 2.0 cost only 1.8/step — too cheap, so the policy
                                # tolerated wide drift -> shield snap -> oscillation.
                                # 3.5 makes wide drift costly so the policy holds
                                # centre proactively; symmetric about centre so no
                                # overcorrect risk).
                                # of lat_offset beyond lane_dev_free from centre. A
                                # continuous "stay between the lanes" push that turns
                                # on BEFORE the offroad cliff — minus points the
                                # moment the car drifts out of its lane, growing
                                # the further out it gets.
    lane_dev_free=0.3,          # metres from centre within which no departure (LOWERED
                                # 0.4->0.3 2026-10-17: penalty turns on earlier so
                                # drift is caught sooner, before momentum builds to
                                # the |lat|1.3m band where the shield snaps).
                                # penalty (tight "between the lanes" band; beyond
                                # 0.4 m it starts costing reward).
    offroad_penalty=100.0,      # DOUBLED from 50 — going off-track is costlier, per
                                # the stricter lane-keeping requirement.
    k_curb=3.0,                 # PER-STEP curb/sidewalk penalty: -3.0 each step the
                                # ego is on a non-Driving lane (curb/sidewalk/shoulder/
                                # parking). offroad_penalty (100) is a ONE-TIME terminal
                                # cost (fires only on the lane_invasion crossing event);
                                # this fills the gap so BEING on the curb costs every
                                # step. 3.0/step ~ k_straight_swerve; 50 steps ~ -150
                                # ~ a crash. Detected via get_waypoint(LaneType.Any).
    goal_reward=20.0,
    # --- Traffic-light / red-light reward -------------------------------
    # The agent ran reds freely: with num_vehicles=0 no cross-traffic crashes
    # it, and the slow_penalty PUSHED it to run reds (stopping cost ~6/step).
    # FIRST attempt (k_red_creep=4 + 120 cliff + hard-terminate) COLLAPSED
    # reward 437->132: the policy had never learned to stop, so every red-run
    # ate -120 + episode-end and it couldn't adapt fast enough at lr=3e-5.
    # This SOFT version pulls rather than crushes:
    #  (a) waive slow_penalty when correctly stopped at a red (waiting = neutral),
    #  (b) small BONUS for correctly stopping at a red (pulls toward stopping),
    #  (c) gentle per-step creep penalty for moving while at/past a red,
    #  (d) NO hard terminate / NO cliff — a state-machine extends detection past
    #      the stop line (is_at_traffic_light() goes False in the junction) so
    #      the per-step penalty keeps applying through the actual run.
    k_red_creep=4.0,            # -4.0 per (m/s) of speed while at/past a red.
                                # 6.0->4.0: was tuned while the red penalty was
                                # DEAD (is_at_traffic_light never fired), so
                                # -36/step@6m/s never actually applied. Now the
                                # latched red makes it fire for real -> -36/step
                                # spikes blew up value_loss (14k->20k) and stalled
                                # ep_len at 142. -24/step@6 is a gentler spike the
                                # value net can fit while still clearly beating
                                # stopping (+1.5) vs running (-24-12=-36).
    k_red_run=12.0,             # extra -12.0/step ONCE a red-run is confirmed
                                # (running_red). More than DOUBLED 5->12 per
                                # "disobeying red lights". Per-step (no cliff): a
                                # confirmed run@5 now costs ~-42/step, clearly worse
                                # than creeping, yet still per-step so the 120-cliff
                                # collapse (no signal + end every red) does NOT recur.
    k_red_stop_bonus=1.5,       # +1.5/step when correctly stopped at a red
                                # (speed<1, gated on red). TRIPLED 0.5->1.5 so
                                # waiting clearly beats creeping and the policy is
                                # strongly PULLED to stop. Can't be farmed (gated).
    red_run_dist=5.0,           # metres of forward progress past the red entry
                                # point while still red => confirms a run (the
                                # trigger box ends at the stop line; this catches
                                # the run through the junction). Per-step cost
                                # only — no terminate (the cliff caused collapse).
    red_stop_zone=25.0,         # metres: once the latched red light is closer
                                # than this, the agent should be slowing / stopped
                                # (creep penalty + stop bonus fire here). Approaching
                                # at 60 m out is NOT penalized -- only inside 25 m.
                                # Replaces the dead is_at_traffic_light() trigger-box
                                # gate (which rarely fired -> agent never stopped).
    # --- Traffic-SIGN obedience (stop / speed-limit) --------------------
    # User (2026-08-18): "punish it for not reading signs." The policy READS
    # sign meaning from the 12-d state one-hots; these terms make IGNORING a
    # read sign costly. Mirrors the red-light SOFT approach (NO cliff/terminate
    # -- the cliff collapses a fresh policy that hasn't learned to stop).
    # _traffic_sign_obs stashes the nearest stop / speed-limit sign geometry
    # onto self each step (it runs before _evaluate in step()), so _evaluate
    # reads the CURRENT step's sign state with no lag.
    stop_trigger_dist=12.0,      # metres: a stop sign closer than this is "at"
                                # the sign (approach zone where stopping is due).
    k_stop_creep=3.0,           # -3.0 per (m/s) of speed while at/past a stop
                                # sign moving >0.5 m/s (mirrors k_red_creep).
    k_stop_run=5.0,             # extra -5.0/step once a stop-sign RUN is
                                # confirmed (passed stop_run_dist beyond the
                                # sign without stopping). Per-step, no cliff.
    k_stop_stop_bonus=0.5,      # +0.5/step when correctly stopped at a stop sign
                                # (speed<1, gated on stop_ahead). Pull toward stop.
    stop_run_dist=5.0,          # metres of forward progress past the stop-sign
                                # entry latch while still not stopped => confirms
                                # a run (the car blew through without stopping).
    k_speedlim_excess=2.0,     # -2.0 per (m/s) of speed above the limit shown
                                # on the nearest speed-limit sign (with a 1 m/s
                                # slack). The limit latches from the last sign
                                # seen and persists until updated.
    speedlim_slack=1.0,         # m/s over the posted limit before the excess
                                # penalty kicks in (grace for control noise).

    # --- Intersection slow-down -----------------------------------------
    # "intersection = SLOW DOWN." Detect junctions via waypoint.is_junction
    # (current wp inside a junction) OR a 10m lookahead landing in a junction
    # (approaching the mouth). Penalize speed above a cautious creep cap so
    # the car can't blow through junctions at cruise (6 m/s) -- the dominant
    # crash mode is entering a junction too fast and T-boning cross traffic
    # or missing the turn geometry. REWARD-ONLY (not in the 12-state obs, so
    # the loaded PPO policy's state MLP stays compatible on --resume).
    junction_speed_cap=3.0,     # m/s cautious creep allowed AT/approaching a
                                # junction. 3 m/s = slow enough to react + turn,
                                # not a dead stop (still makes progress on green).
    junction_lookahead_secs=2.5, # seconds: junction-detection lookahead distance =
                                # max(10m, speed_ms * this). Was a fixed 10m (speed-
                                # blind) -> at 8.85 m/s only 1.13s warning, can't brake
                                # to cap in time -> mode-D T-bone crashes (19/143).
                                # 2.5s gives the junction_speed_shield's 2s braking
                                # distance room to exist. Set =0 to revert to fixed 10m.
    k_junction_fast=1.0,        # -1.0 per (m/s) of speed above junction_speed_cap
                                # while at/approaching a junction. (2026-11-26: was
                                # 3.0 -- the reward audit proved 3.0 makes junction
                                # driving NET NEGATIVE: at 4 m/s near a junction,
                                # progress +2.4 - slow 2.0 + centering 1.0 - jfast
                                # 3.0 = -1.61/step vs +1.39 on a straight. The
                                # policy rationally STOPPED at every junction ->
                                # flat 87% crash rate. 1.0 -> same speed nets
                                # +0.4/step, junction driving positive, the policy
                                # can earn route_complete_bonus by traversing. The
                                # honest -132 crash penalty under shields-off still
                                # punishes blow-throughs, so the cautious intent is
                                # preserved without making junctions unprofitable.)
    junction_speed_shield=True,  # ACTION-side brake to enforce junction_speed_cap
                                 # (the reward alone is too slow to bite: at 6 m/s
                                 # the 10 m lookahead gives ~1.7 s warning, not
                                 # enough to brake cruise->3 m/s; the 17 straight-
                                 # through junction crashes hit 4-7 m/s at nj=1
                                 # with av/R1 too late). 2026-10-26. Toggle=off to
                                 # revert (one-variable rollback).
    junction_steer_cap=0.35,     # m: when _near_junction, the global steer cap
                                 # tightens from steer_global_cap (0.6) to THIS.
                                 # The junction-speed-shield caps SPEED at nj=1 but
                                 # deliberately leaves steer to route-follow/policy
                                 # (line ~1703) -> full-lock -1.0 intent -> 0.6 applied
                                 # at 3 m/s yaws hard enough to depart the lane into a
                                 # wall/cross-traffic = the "swerves then crashes" mode.
                                 # Crash-window audit 2026-11-07 (PPO 75666000): ep4/5
                                 # full-lock -1.0 at nj=1, ep6 lat-1.9 drift past the
                                 # lk_junction_override(2.0) threshold. 0.35 (~20 deg)
                                 # at 3 m/s still turns (radius ~6.6m, a 90-deg arc ~10m
                                 # in ~3.5s) but can't snap-depart in the ~1.7s junction
                                 # window. Non-junction keeps 0.6 (curves need it). Set
                                 # =0.6 (== steer_global_cap) to revert (one-variable).
    straight_steer_cap=0.30,     # m: when NOT _near_junction (nj=0), the global steer
                                 # cap tightens from steer_global_cap (0.6) to THIS.
                                 # Crash census 2026-11-07: 7/143 straight full-LEFT
                                 # swerves (-1.00 -> crash), 5/7 w/ av=1 (obstacle-avoid
                                 # dodge); + policy emits -0.87 raw on clears (ep3).
                                 # 0.30 (~17deg) at cruise ~9 m/s = gentle drift lane-
                                 # keep recovers, not a depart-yaw. Applied at the FINAL
                                 # gate so it bounds BOTH policy raw + avoid-shield dodge
                                 # regardless of source (policy_steer_cap 0.45 clips
                                 # earlier but tightening IT would also clip shield turns/
                                 # dodges -- route-follow/avoid run BEFORE it; the L~1791
                                 # comment claiming the opposite is WRONG). Set =0.6 to
                                 # revert (one-variable). Pair w/ junction_steer_cap 0.35.

    # --- Safety supervisor (AI-independent hard veto layer) ---------------
    # Rule-based safety net that can ONLY veto the driver's proposed action
    # (brake / cut-throttle / force-stop); it never proposes. Independent of
    # the PPO policy so a policy glitch cannot cause an unsafe action. This is
    # the candidate code for a later AUTOSAR Adaptive + MISRA C++ port (see
    # safety_supervisor.py + SAFETY_CASE.md). Toggle OFF during PPO training so
    # the reward's crash-avoidance signal stays honest; ON for eval/demo.
    safety_supervisor=True,
    safety_d_brake=5.0,          # m: forward obstacle closer than this => R1 hard brake
    safety_ttc_min=1.5,         # s: time-to-collision below this => R1 hard brake
    safety_obstacle_height_m=0.9,  # m above GROUND: a "real" obstacle must be at
                                   # least this tall. The lidar BEV's ground-plane
                                   # filter (lidar_z_filter) removes flat road,
                                   # but a HILL CREST's rising road surface still
                                   # passes it and false-triggers R1 (car stalls
                                   # at the uphill and won't climb). Requiring a
                                   # tall vertical extent (car body / wall / ped
                                   # torso, NOT a road ramp) kills the false fire.
                                   # Tunable for Town03's grade. Sensor-frame z =
                                   # height - 1.4 (lidar mount). 0.9m => z > -0.5.
    safety_obstacle_cone_y=1.5,    # m: |lateral y| within this in the forward cone
                                   # counts as "in the ego's path" for R1. A real
                                   # in-lane lead vehicle's lidar returns sit within
                                   # ~+/-0.9m of centre (car half-width), so 1.5
                                   # catches them while excluding adjacent-lane /
                                   # junction-corner structure (poles, buildings at
                                   # ~+/-1.8m) that would otherwise false-trigger R1
                                   # and deadlock the car at every junction mouth.
    safety_obstacle_clear_m=3.0,   # m: ignore forward points closer than this --
                                   # the ego's OWN hood/bumper (~0.9m tall, ~1.5m
                                   # ahead of the roof-mounted lidar) would otherwise
                                   # pass the height test and read as a permanent
                                   # "obstacle" -> R1 hard-brakes forever -> car
                                   # won't move. 3m clears the ego body; real
                                   # obstacles engage from 3-5m (still within d_brake).
    safety_diag=True,              # log veto+speed+obstacle every 20 steps (trace
                                   # "not moving" symptoms to their real cause)
    safety_stop_zone=8.0,       # m: stop sign within this => R2 force stop
    safety_stop_dwell=1.0,      # s: hold brake after a confirmed stop before releasing
    safety_stop_sticky_s=5.0,   # s (2026-10-18): STICKY R2 latch window -- after serving a stop, keep _stop_served sticky this long so a flickering stop_sign_dist can't reset+re-brake the car into a permanent stop (direct-on signs are noisy at close range).
    safety_red_zone=15.0,       # m: red light within this => R3 force stop
    safety_red_creep=1.0,      # m/s: creep allowed while held at red (not a dead stop)
    safety_stale_red_s=30.0,   # s: held stopped at a red longer than this => treat the
                               # signal as malfunctioning and degrade to all-way-stop
                               # (release brake, let the driver proceed; R1 guards fwd).
                               # Bounds the deadlock a stuck/pre-trigger CARLA light
                               # would otherwise hold for 10+ min. 30s >> a normal
                               # Town03 red phase (~12s observed); raise if legit reds
                               # get blown, lower if deadlocks still waste episodes.
    safety_speedlim_slack=0.5,  # m/s over the posted limit before R4 cuts throttle
    safety_bump_cap=3.0,        # m/s: speed-bump rule caps speed to this (R5, stub)
    safety_yield_dist=10.0,     # m: yield + obstacle within this => R6 ease/brake
    safety_perception_timeout=0.5,  # s: no fresh perception past this => R8 fail-safe stop

    # --- YOLO26x sign-reader perception (vision-based, AI-independent from the
    # driver's ground-truth sign slots). Talks to sign_reader_server.py (sign_detect
    # venv, own torch) over localhost HTTP via sign_reader.SignReader. Acts as a
    # DEFENSE-IN-DEPTH secondary channel for the supervisor: union/conservative
    # with ground-truth for stop/yield (brake if EITHER sees it), and is the
    # ONLY source for R5 speed-bump (no ground-truth bump actor). Does NOT touch
    # the driver's 12-state obs slots (kept on ground-truth so PPO training
    # distribution is undisturbed). Default OFF; enable for eval/demo.
    sign_reader_yolo=False,
    sign_reader_host="127.0.0.1",
    sign_reader_port=8100,
    sign_cam_width=640,          # perception camera res (obs camera stays 160x80)
    # --- COCO pre-trained YOLO perception (vision-based "read from pixels",
    # the honest Level-4-candidate front-end vs CARLA ground-truth). Detects
    # EVERYTHING from pre-trained weights (cars/peds/trucks/buses/traffic
    # lights/stop signs -- NO custom training). For traffic lights it also
    # READS the lit colour (red/yellow/green/off) by cropping the box + HSV.
    # Talks to coco_perception_server.py (sign_detect venv) over localhost HTTP
    # via coco_perception.CocoPerception. Stashes _yolo_tl_dets for the live-
    # feed overlay (vision boxes vs ground-truth side by side). Default OFF
    # (GPU cost); ON for view_policy/demo + the Chrysler pitch feed.
    coco_perception=False,
    coco_host="127.0.0.1",
    coco_port=8101,
    percept_cam_width=640,       # 2:1 wide -> matches obs-cam framing (fov+mount)
    percept_cam_height=320,      #   so vision boxes align with the display feed
    percept_cam_fov=90.0,        #   exactly (same mount x=2.0,z=1.4 as obs cam)
    # Phase-2: feed the vision-read traffic-light STATE into the obs TL slot
    # (replacing ground-truth) so the policy acts on PIXEL-READ lights. Default
    # OFF; ON only for view_policy/demo (an obs-distribution shift -> needs a
    # retrain before it's a training default).
    coco_tl_obs=False,
    # --- FAKE FLIR / thermal camera (for the Chrysler Level-4-candidate pitch)
    # -- the standard sim 'cheat' for missing real thermal hardware: a
    # semantic-segmentation camera gives per-pixel object CLASS; we map each
    # class to a thermal intensity (vehicles+pedestrians HOT, road/sky COOL)
    # and apply an IR colormap. Rendered to a separate /thermal feed (display
    # only -- does NOT touch the policy obs). Default ON: it's a render-only
    # camera + cheap CPU colormap, no perception service, no training cost.
    fake_flir=True,
    flir_cam_width=640,
    flir_cam_height=320,
    flir_cam_fov=90.0,          # mount + fov match the obs cam -> aligns 1:1

    sign_cam_height=480,         # higher res so signs are >5px for the detector
    sign_cam_fov=90.0,           # matches obs cam; drives the pinhole dist heuristic
    sign_height_m=0.60,          # real sign height for the pinhole distance estimate
)


class CarlaRLEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, **overrides: Any) -> None:
        if carla is None:
            raise ImportError(
                "carla not found — run `bash setup.sh` then activate the venv."
            )
        super().__init__()
        self.cfg = {**DEFAULTS, **overrides}
        self._rng = random.Random(self.cfg["seed"])

        # --- spaces --------------------------------------------------------
        H, W = self.cfg["obs_height"], self.cfg["obs_width"]
        G = self.cfg["lidar_grid"]
        obs = {
            "camera": spaces.Box(
                low=0, high=255, shape=(self.cfg["frame_stack"], H, W, 3), dtype=np.uint8
            ),
            "state": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(13 if self.cfg["use_route"] else 12,), dtype=np.float32,
            ),
        }
        if self.cfg["use_lidar"]:
            # uint8 0..255 (same convention as the camera) so SB3's
            # is_image_space() -> True -> CombinedExtractor runs a NatureCNN on
            # it (its own CNN branch, normalized /255 internally -> 0..1) rather
            # than flattening 27k raw values into an MLP. float32 occupancy
            # would fail is_image_space and get flattened (no spatial conv).
            obs["lidar"] = spaces.Box(
                low=0, high=255,
                shape=(self.cfg["frame_stack"], G, G), dtype=np.uint8,
            )
        self.observation_space = spaces.Dict(obs)
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # --- connection (lazy until first reset) ---------------------------
        self._client = None
        self._world = None
        self._tm = None
        self._ego = None
        self._traffic: list = []
        self._walkers: list = []
        self._obstacles: list = []
        self._sensors: SensorManager | None = None
        self._cam_buf: deque = deque(maxlen=self.cfg["frame_stack"])
        self._lidar_buf: deque = deque(maxlen=self.cfg["frame_stack"])
        self._tl_actors: list = []   # cached traffic-light actors (set at reset)
        self._sign_actors: list = []  # cached traffic-SIGN actors (set at reset)
        self._last_steer = 0.0
        self._last_applied_steer = 0.0  # for the steer_rate actuator limiter
        # Reward-only steer history (PREVIOUS actions). _last_steer is set to
        # action[0] BEFORE _evaluate (it feeds the observation state[3] the 61M
        # checkpoint learned on, so its semantics must NOT change). Using it for
        # the jitter term made steer_jitter = |a - a| = 0 always -- a dead no-op
        # the whole run (the swerving root cause). These track the genuinely
        # previous actions for the jitter + jerk reward terms, updated AFTER
        # _evaluate so they see the pre-current state.
        self._prev_steer_a = 0.0
        self._prev2_steer_a = 0.0
        self._idle_steps = 0          # idle-terminator: consecutive low-speed
        self._idle_terminated = False  # non-red/stop steps (reset on move/red/stop)
        self._step_count = 0
        self._total_env_steps = 0     # cumulative across episodes (~= PPO num_timesteps; for the durable episode log)
        self._distance = 0.0
        self._prev_loc = None
        # route-following state (L4 mission layer; all inert unless use_route).
        self._grp = None              # GlobalRoutePlanner (lazy-built on first use_route reset)
        self._grp_map_id = id(None)   # identity of the map _grp was built for (rebuild on map change)
        self._route: list = []        # list of (carla.Waypoint, RoadOption)
        self._route_idx = 0           # index into _route (advances as ego passes wps)
        self._route_command = 0.0     # signed scalar turn command (the 13th state slot)
        self._target_wp = None        # lookahead waypoint the expert aims at
        self._route_completed = False
        self._route_advance_reward = 0.0  # dense per-waypoint bonus (set in route update, consumed in _evaluate)
        self._route_file = None     # premade A->B route JSON (set via reset options)
        # live route switch (set by view_policy /drive button; honored next reset)
        self._pending_route_file = None
        self._pending_spawn_idx = None
        # red-light run state machine: is_at_traffic_light() is True only in
        # the approach trigger box (before the stop line); once the car enters
        # the junction it leaves the box and the check goes False, so a naive
        # penalty would never fire on the actual run. We latch "saw red while
        # moving" on entry and track forward progress past the entry point to
        # catch the run through the intersection.
        self._red_pending = False
        self._red_entry_loc = None
        # Latched focus traffic light: instead of re-selecting the "nearest
        # light ahead" every step (which FLICKERS between the ego's light and
        # cross-street lights through a junction -> the one-hot red/green
        # blinks on/off, AND makes the red reward signal unreliable), we
        # latch onto ONE light by actor id and track it until it clears
        # (green) or the ego passes it. _traffic_light_obs sets these;
        # _evaluate reads them (no lag: _get_obs runs before _evaluate in
        # step()). _tl_focus_red replaces the dead is_at_traffic_light() API
        # as the red signal for the penalty (that API returns False unless
        # the ego is exactly in the right trigger box -> red penalty never
        # fired -> agent never learned to stop at reds).
        self._tl_focus = None          # actor id of the tracked light (None=none)
        self._tl_focus_red = False     # is the focus light currently red?
        self._tl_focus_dist = 0.0      # metres to the focus light
        self._tl_focus_passed = False  # ego has gone past the focus light
        self._tl_stop_lanes = {}       # {tl.id: set((road_id, lane_id_sign)) | None}
        self._tc_red_hold_steps = 0   # consecutive steps held at a latched red (stale-red backstop)
        self._tl_dropped = set()      # actor ids of lights dropped by the STALE_RED backstop this
                                     # episode -> never re-latched (kills the latch->wait->drop->
                                     # RE-LATCH-same-light permanent-stop loop on Town10HD cross-
                                     # street / sibling-phase lights that face ego but never green).
        self._red_stop_bonus_served = False  # one-time stop-bonus latch (anti-farm)
        self._stop_stop_bonus_served = False  # one-time STOP-SIGN bonus latch (2026-11-26 anti-farm: was per-step unlatched -> +0.49/step forever farmable)
        # stop-sign run state machine (mirrors _red_pending): latch on
        # approaching a stop sign while moving, track forward progress past the
        # entry point to catch a blow-through even after the sign leaves the
        # ahead cone. Plus sign-obs stashes set fresh by _traffic_sign_obs.
        self._stop_pending = False
        self._stop_entry_loc = None
        self._near_stop_loc = None        # nearest stop sign ahead (location)
        self._near_stop_dist = None       # its distance (m)
        self._near_speedlim_val = None    # nearest speed-limit sign value (m/s)
        self._near_speedlim_loc = None
        self._near_speedlim_dist = None
        self._active_speedlim = None      # latched posted limit (m/s); persists

        # --- Safety supervisor (AI-independent hard veto layer) ---------------
        # Pure (no CARLA deps), built from the same cfg thresholds. check() is
        # called at the top of step() to veto the driver's proposed action -- it
        # can only brake / cut-throttle / force-stop / hold-steer, never
        # propose. Candidate for a later AUTOSAR Adaptive + MISRA C++ port
        # (see safety_supervisor.py + SAFETY_CASE.md). OFF for PPO training so
        # the reward's crash-avoidance signal stays honest (cfg flag).
        self._safety = SafetySupervisor(SafetyConfig.from_cfg(self.cfg))
        self._perception_last_ts = time.time()
        self._latest_bev = None           # stashed by _get_obs for the next step
        self._near_junction = False       # stashed by _get_obs (R7 / R8)
        self._last_applied_action = np.zeros(3, dtype=np.float32)  # BC label (steer/throttle/brake applied)
        self._last_yield_sign = False     # stashed by _get_obs (R6)
        self._last_safety_veto = None     # rule_id of the last veto (info/debug)
        self._last_fwd_obs_y = 99.0       # |y| of nearest fwd obstacle (diag: in-lane vs corner)
        self._last_fwd_obs_z = 99.0       # z (sensor height) of nearest fwd obstacle (diag)

        # --- YOLO26x sign-reader (vision-based perception for the supervisor) -
        # defense-in-depth: union/conservative with ground-truth for stop/yield,
        # the SOLE source for R5 speed-bump. See sign_reader.py + the cfg block.
        self._sign_reader = None
        self._yolo_stop_dist = None      # m, from bbox pinhole (None = none seen)
        self._yolo_yield = False
        self._bump_ahead = False         # R5 lights when YOLO sees a speed bump
        if self.cfg.get("sign_reader_yolo"):
            self._sign_reader = SignReader(
                host=self.cfg["sign_reader_host"],
                port=self.cfg["sign_reader_port"],
                cam_h_px=self.cfg["sign_cam_height"],
                fov_deg=self.cfg["sign_cam_fov"],
                sign_height_m=self.cfg["sign_height_m"],
            )

        # --- COCO pre-trained YOLO perception (vision-based "read from
        # pixels"). Detects everything from pre-trained weights; for traffic
        # lights it reads the lit colour. Stashes _yolo_tl_dets for the live
        # feed overlay; with coco_tl_obs it also feeds the obs TL slot. See
        # coco_perception.py + coco_perception_server.py.
        self._coco = None
        self._yolo_tl_dets = []      # [{bbox,state,cls,conf}] for the feed overlay
        self._yolo_tl_red = False    # vision-read red light (Phase-2 obs feed)
        self._yolo_tl_dist = 0.0     # dist to the vision-read red light (m)
        if self.cfg.get("coco_perception"):
            self._coco = CocoPerception(
                host=self.cfg["coco_host"],
                port=self.cfg["coco_port"],
                cam_h_px=self.cfg["percept_cam_height"],
                fov_deg=self.cfg["percept_cam_fov"],
            )

        # FAKE FLIR: latest semantic-class-id frame (HxW uint8) for the thermal
        # render. None until the seg cam delivers; the wrapper renders it.
        self._latest_seg = None

    # ------------------------------------------------------------------ #
    # connection + world config
    # ------------------------------------------------------------------ #
    def _connect(self) -> None:
        self._client = carla.Client(self.cfg["host"], self.cfg["port"])  # type: ignore[attr-defined]
        # Map loading (load_world) streams an entire town on first call and is
        # much slower than a tick — give it a generous timeout and retry, since
        # the very first load after server boot can exceed a short timeout.
        self._client.set_timeout(60.0)
        self._world = self._load_world_retries(self.cfg["map_name"], tries=4)
        # Tighten back up for per-tick calls.
        self._client.set_timeout(30.0)
        self._tm = self._client.get_trafficmanager(self.cfg["tm_port"])

    def _load_world_retries(self, name: str, tries: int = 4) -> Any:
        import time
        last_err: Exception | None = None
        for i in range(1, tries + 1):
            try:
                return load_map(self._client, name)
            except RuntimeError as e:
                last_err = e
                print(f"  [carla_env] load_world('{name}') attempt {i}/{tries} failed: {e}; retrying in 5s")
                time.sleep(5.0)
        raise RuntimeError(f"Could not load map '{name}' after {tries} tries: {last_err}")

    def _configure_world(self) -> None:
        """Apply sync mode + fixed timestep. This is the timestep configuration."""
        settings = self._world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
        settings.no_rendering_mode = self.cfg["no_rendering_mode"]
        if self.cfg["quality_level"]:
            # quality is a server launch flag; ignore here if unsupported.
            pass
        self._world.apply_settings(settings)
        self._tm.set_synchronous_mode(True)
        self._tm.set_global_distance_to_leading_vehicle(2.5)
        # 0.9.16 renames global_percentage_speed_mode -> global_percentage_speed_difference
        # (0.0 = NPCs drive at the speed limit; the old 100.0 meant "100% of limit").
        self._tm.global_percentage_speed_difference(0.0)

    def _restore_async(self) -> None:
        """Set world back to async so a crashed client doesn't hang the server.

        Must run BEFORE actors are destroyed: calling apply_settings on a world
        whose actors are mid-teardown can throw a C++ 'destroyed actor'
        runtime_error that escapes Boost.Python -> std::terminate (uncatchable).
        Catch broadly as defence-in-depth.
        """
        if self._world is None:
            return
        try:
            settings = self._world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            self._world.apply_settings(settings)
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # --- Weather randomization (domain randomization, free) ---------------
    # Built-in spread: clear / cloudy / wet / soft-rain / mid-rain / hard-rain
    # across noon / sunset / night. CARLA's carla.WeatherParameters presets.
    _WEATHER_PRESETS = None  # lazily built (carla import may be deferred)

    def _weather_presets(self):
        if self._WEATHER_PRESETS is not None:
            return self._WEATHER_PRESETS
        # Introspect at runtime: CARLA 0.9.16's preset names are INCONSISTENT
        # (HardRainNoon/SoftRainNoon have no 'y', but MidRainyNoon/MidRainyNight
        # do, and MidRainSunset has none) -> hardcoding is a crash trap. The
        # presets are WeatherParameters *instances* exposed as class attrs, so
        # filter dir() to actual instances. Robust across CARLA versions.
        try:
            W = carla.WeatherParameters  # type: ignore[attr-defined]
            presets = []
            for _n in dir(W):
                if _n.startswith('_') or not _n[0].isupper():
                    continue
                try:
                    _v = getattr(W, _n)
                except Exception:
                    continue
                if isinstance(_v, carla.WeatherParameters):  # type: ignore[arg-type]
                    presets.append(_v)
            CarlaRLEnv._WEATHER_PRESETS = presets
        except Exception:
            CarlaRLEnv._WEATHER_PRESETS = []
        return CarlaRLEnv._WEATHER_PRESETS

    def _set_random_weather(self):
        if not self.cfg.get("weather_randomize", False):
            return
        # weather is a robustness bonus -> NEVER a run-killer. The whole thing
        # (list build included) is guarded, so any CARLA weather quirk degrades
        # to "no weather change" instead of crashing reset -> crashing PPO.
        try:
            presets = self.cfg.get("weather_presets") or self._weather_presets()
            if presets:
                self._world.set_weather(self._rng.choice(list(presets)))
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = random.Random(seed)
            self.cfg["seed"] = seed

        # A->B mission replay (point A + a premade route to B). Set per-episode
        # via options={"spawn_idx": int, "route_file": <path>}; None -> random
        # spawn + a freshly-planned route (the training default).
        # LIVE switch (view_policy 4-panel "/drive" button): if an external
        # caller set _pending_route_file + _pending_spawn_idx (e.g. the user
        # clicked A->B on the top-down map + hit "drive"), honor those on the
        # NEXT reset + clear them so it plays once (deterministic A->B replay).
        if getattr(self, "_pending_route_file", None):
            if options is None:
                options = {}
            options = {**options,
                       "route_file": self._pending_route_file,
                       "spawn_idx": self._pending_spawn_idx}
            self._pending_route_file = None
            self._pending_spawn_idx = None
        self._route_file = (options or {}).get("route_file") if options else None
        self._spawn_idx_req = (options or {}).get("spawn_idx") if options else None

        if self._client is None:
            self._connect()
        self._configure_world()
        # randomize weather per episode (free domain randomization: rain/wet/
        # overcast/sunset/night -> robust RGB branch + a credible demo). Set
        # before actor/sensor spawn (independent of actors; just needs _world).
        self._set_random_weather()

        # tear down any previous episode actors
        self._cleanup_actors()

        # Spawn ego -> traffic -> walkers -> sensors. If any step fails, clean up
        # everything created so far before re-raising, so a mid-reset exception
        # can never strand live actors/sensors in the simulation (which would
        # later surface as "operate on a destroyed actor" aborts).
        try:
            # ego. A spawn point can be momentarily occupied by an NPC -> CARLA
            # raises "Spawn failed because of collision at spawn position", which
            # used to kill the whole training run (-> watchdog restart -> the
            # StopOnCrashRate false-stop). Retry a few different spawn points
            # instead of dying on the first occupied one.
            spawn_points = self._world.get_map().get_spawn_points()
            self._ego = None
            for _ in range(8):
                # honor an explicit point A (spawn_idx) for A->B replay;
                # else random (training default).
                sp = (self._spawn_idx_req if (
                        getattr(self, "_spawn_idx_req", None) is not None
                        and 0 <= self._spawn_idx_req < len(spawn_points))
                      else self._rng.randint(0, len(spawn_points) - 1))
                try:
                    self._ego = spawn_ego(self._world, sp)
                    break
                except RuntimeError as e:
                    if "collision" not in str(e).lower():
                        raise  # different problem — don't mask it
                    self._ego = None
            if self._ego is None:
                raise RuntimeError(
                    "ego spawn failed: 8 random spawn points were all occupied"
                )
            # CAPTURE the spawn transform: in sync mode the ego actor's
            # get_location() returns (0,0,0) until the next world.tick(), so any
            # traffic/obstacle placement keyed off get_location() lands at the
            # map origin (5.6km from the real ego on Town12). The spawn-point
            # transform IS the ego's real pose -- use it directly.
            ego_spawn_tf = spawn_points[sp]

            # route-following: plan spawn->destination (only if use_route;
            # fully defensive -- a planner failure falls back to lane-follow,
            # never kills the reset).
            if self.cfg.get("use_route"):
                self._plan_route(spawn_points)

            # traffic -- spawn on the EGO's ACTUAL forward road, not the planned
            # route. The routecbc policy lane-follows and diverges from the
            # planner route at the first junction, so route-placed traffic ends
            # up 4km from the ego (verified: nearest prop 4317m ahead on Town12).
            # Instead, walk wp.next(d) from the ego's current waypoint to get the
            # real road it's on RIGHT NOW -- the first ~200m are guaranteed on
            # the ego's driven path. Falls back to the planned route then to
            # map-wide spawn points if the ego-forward walk fails.
            _route_tfs = None
            try:
                _ewp = self._world.get_map().get_waypoint(
                    ego_spawn_tf.location, project_to_road=True,
                    lane_type=carla.LaneType.Driving,
                )
                if _ewp is not None:
                    _fwd = []
                    _w = _ewp
                    for _ in range(200):  # 200 * ~5m = ~1km of forward road
                        _nxt = _w.next(5.0)
                        if not _nxt:
                            break  # lane ended (merge/drop/dead-end)
                        _w = _nxt[0]
                        _fwd.append(_w.transform)
                    if len(_fwd) >= 10:
                        _route_tfs = _fwd
            except Exception as _e:
                print(f"[spawn] ego-forward waypoint build failed ({_e}); "
                      f"falling back to planned route / map-wide")
            if _route_tfs is None:
                _route_tfs = ([wp.transform for wp, _ in self._route]
                              if self.cfg.get("use_route") and self._route else None)
                _tf_src = "planned-route"
            else:
                _tf_src = "ego-forward"
            # DIAG 2026-10-18: where did the spawn transforms actually land?
            # (on Town12 a 5.6km cluster appeared 5.6km from the ego -- wp.next
            # may be jumping tiles. Log first/last/centroid + ego pos.)
            if _route_tfs:
                _el = ego_spawn_tf.location
                _fx, _fy = _route_tfs[0].location.x, _route_tfs[0].location.y
                _lx, _ly = _route_tfs[-1].location.x, _route_tfs[-1].location.y
                import statistics as _st
                _cx = _st.fmean(t.location.x for t in _route_tfs)
                _cy = _st.fmean(t.location.y for t in _route_tfs)
                _d0 = ((_fx-_el.x)**2+(_fy-_el.y)**2)**0.5
                _dL = ((_lx-_el.x)**2+(_ly-_el.y)**2)**0.5
                print(f"[spawn-diag] src={_tf_src} n={len(_route_tfs)} "
                      f"ego=({_el.x:.0f},{_el.y:.0f}) "
                      f"first=({_fx:.0f},{_fy:.0f} d={_d0:.0f}m) "
                      f"last=({_lx:.0f},{_ly:.0f} d={_dL:.0f}m) "
                      f"centroid=({_cx:.0f},{_cy:.0f})")
            _rsr = float(self.cfg.get("route_spawn_radius", 30.0))
            self._traffic = spawn_vehicles(
                self._world, self._tm, self.cfg["num_vehicles"], self.cfg["tm_port"], self._rng,
                route_tfs=_route_tfs, route_spawn_radius=_rsr,
            )
            self._walkers = spawn_walkers(
                self._world, self.cfg["num_walkers"], self._rng,
                route_tfs=_route_tfs, route_spawn_radius=_rsr,
            )
            self._obstacles = spawn_obstacles(
                self._world, self.cfg["num_obstacles"], self._rng,
                route_tfs=_route_tfs, route_spawn_radius=_rsr,
            )

            # sensors
            self._sensors = SensorManager()
            self._sensors.add_rgb_camera(
                self._world, self._ego, self.cfg["obs_width"], self.cfg["obs_height"], self.cfg["fov"]
            )
            # higher-res perception camera for the YOLO sign-reader (kept OFF
            # the obs pipeline; only the supervisor reads it). The 160x80 obs
            # cam is too small for sign detection (~5px signs).
            if self.cfg.get("sign_reader_yolo"):
                self._sensors.add_rgb_camera(
                    self._world, self._ego,
                    self.cfg["sign_cam_width"], self.cfg["sign_cam_height"],
                    self.cfg["sign_cam_fov"], name="sign_cam",
                )
            # COCO perception camera: 2:1 wide @ fov 90, mount x=2.0/z=1.4
            # (matches the obs cam exactly -> vision boxes align with the
            # display feed). Higher res than the 80x160 obs so lights are
            # >5px for the detector.
            if self.cfg.get("coco_perception"):
                self._sensors.add_rgb_camera(
                    self._world, self._ego,
                    self.cfg["percept_cam_width"],
                    self.cfg["percept_cam_height"],
                    self.cfg["percept_cam_fov"], name="percept_cam",
                )
            # FAKE FLIR: semantic-seg cam -> thermal colormap (display feed)
            if self.cfg.get("fake_flir"):
                self._sensors.add_semantic_camera(
                    self._world, self._ego,
                    self.cfg["flir_cam_width"], self.cfg["flir_cam_height"],
                    self.cfg["flir_cam_fov"], name="flir_cam",
                )
            self._sensors.add_collision(self._world, self._ego)
            self._sensors.add_lane_invasion(self._world, self._ego)
            self._sensors.add_gnss(self._world, self._ego)
            self._sensors.add_imu(self._world, self._ego)
            if self.cfg["use_lidar"]:
                self._sensors.add_lidar(self._world, self._ego)
            # cache traffic-light actors once per world (cheap lookup each
            # step; avoids a per-step get_actors().filter() RPC). Town01's
            # lights are persistent, so handles stay valid across an episode.
            try:
                self._tl_actors = list(
                    self._world.get_actors().filter("traffic.traffic_light*")
                )
            except Exception:
                self._tl_actors = []
            # cache each light's controlled lanes (road_id, lane_id-sign) ONCE
            # per world for the lane-association latch gate (tc_lane_assoc): so
            # we only latch lights that control the EGO's own lane, rejecting
            # oncoming (opposite lane_id sign) / cross-street (different road)
            # / sibling-phase lights that pass the facing-dot check but never
            # go green for our direction. None = stop-waypoints unknown ->
            # fall back to facing-only (don't break latching on API failure).
            self._tl_stop_lanes = {}
            for _tl in self._tl_actors:
                try:
                    _swps = _tl.get_stop_waypoints()
                    self._tl_stop_lanes[_tl.id] = {
                        (w.road_id, (1 if w.lane_id > 0 else (-1 if w.lane_id < 0 else 0)))
                        for w in _swps
                    } or None
                except Exception:
                    self._tl_stop_lanes[_tl.id] = None
            # SHORTEN TL CYCLES (cfg tc_shorten_cycle): set each light's
            # green/red/yellow phase duration to short sim seconds so a legit
            # red is ~tc_short_red_s (160 steps << tc_stale_red_steps=375) ->
            # the tc_shield waits it out + releases on green, instead of the
            # stale-red backstop firing on a real long red and releasing the
            # car THROUGH it ("STILL running reds" fix, 2026-10-19). CARLA
            # applies the new durations on the next phase transition. Wrapped
            # per-light so one bad actor can't break the whole cache build.
            if self.cfg.get("tc_shorten_cycle", True):
                _gs = float(self.cfg.get("tc_short_green_s", 8.0))
                _rs = float(self.cfg.get("tc_short_red_s", 8.0))
                _ys = float(self.cfg.get("tc_short_yellow_s", 3.0))
                for _tl in self._tl_actors:
                    try:
                        _tl.set_green_time(_gs)
                        _tl.set_red_time(_rs)
                        _tl.set_yellow_time(_ys)
                    except Exception:
                        pass
                # VERIFY (one line per reset): read back one light's red_time
                # to confirm the CARLA API actually applied the shorten. If
                # get_red_time() != _rs here, set_red_time is a no-op on this
                # map (group controller override) and the stale-red backstop
                # will keep firing on legit long reds -> red-running persists.
                try:
                    _probe = self._tl_actors[0]
                    print(f"[tc] shorten_cycle probe: "
                          f"red_time={_probe.get_red_time():.1f}s "
                          f"green_time={_probe.get_green_time():.1f}s "
                          f"(target red={_rs:.1f} green={_gs:.1f})", flush=True)
                except Exception:
                    pass
            # cache traffic-SIGN actors (stop / yield / speed-limit / unknown).
            # CARLA 0.9.16 sign type_ids are "traffic.stop", "traffic.speed_limit.*",
            # "traffic.yield", "traffic.unknown" -- NOT "traffic.traffic_sign*"
            # (that filter returns nothing). Persistent across an episode, so
            # caching avoids a per-step RPC.
            try:
                signs = []
                for pat in ("traffic.stop", "traffic.speed_limit*",
                            "traffic.yield*", "traffic.unknown"):
                    try:
                        signs.extend(self._world.get_actors().filter(pat))
                    except Exception:
                        pass
                self._sign_actors = signs
            except Exception:
                self._sign_actors = []
        except Exception:
            self._cleanup_actors()
            raise

        # settle physics for a couple ticks before reading sensors
        for _ in range(2):
            self._world.tick()
        self._sensors.reset()

        # prime the camera stack with the first frame
        first = self._latest_camera_frame()
        for _ in range(self.cfg["frame_stack"]):
            self._cam_buf.append(first)

        # prime the lidar BEV stack with zeros (no sweep yet at t=0; the first
        # real BEV lands on step 1 and shifts into the stack normally).
        if self.cfg["use_lidar"]:
            self._lidar_buf.clear()
            _zg = (self.cfg["lidar_grid"], self.cfg["lidar_grid"])
            for _ in range(self.cfg["frame_stack"]):
                self._lidar_buf.append(np.zeros(_zg, dtype=np.uint8))

        self._last_steer = 0.0
        self._last_applied_steer = 0.0  # reset the actuator limiter each episode
        self._prev_steer_a = 0.0    # reward steer history (prev / prev-prev action)
        self._prev2_steer_a = 0.0
        self._idle_steps = 0          # idle-terminator counter (per-episode reset)
        self._idle_terminated = False
        self._step_count = 0
        self._distance = 0.0
        self._prev_loc = self._ego.get_location()
        self._red_pending = False
        self._red_entry_loc = None
        self._tl_focus = None
        self._tl_focus_red = False
        self._tl_focus_dist = 0.0
        self._tl_focus_passed = False
        self._tc_red_hold_steps = 0
        self._tl_dropped = set()      # clear the STALE_RED denylist each episode
        self._red_stop_bonus_served = False
        self._stop_stop_bonus_served = False  # reset stop-sign bonus latch per episode
        self._stop_pending = False
        self._stop_entry_loc = None
        self._near_stop_loc = None
        self._near_stop_dist = None
        self._near_speedlim_val = None
        self._near_speedlim_loc = None
        self._near_speedlim_dist = None
        self._active_speedlim = None
        # reset the safety supervisor's internal latches/timers for the new ep
        self._safety.reset()
        self._perception_last_ts = time.time()
        self._latest_bev = None
        self._near_junction = False
        self._last_yield_sign = False
        # YOLO sign-reader per-episode stashes
        self._yolo_stop_dist = None
        self._yolo_yield = False
        self._bump_ahead = False
        # COCO perception per-episode stashes
        self._yolo_tl_dets = []
        self._yolo_tl_red = False
        self._yolo_tl_dist = 0.0
        self._latest_seg = None
        self._last_safety_veto = None
        self._last_fwd_obs_y = 99.0
        self._last_fwd_obs_y_signed = 0.0   # signed lateral offset of nearest fwd obstacle (+right/-left); the avoid shield's dodge-side input
        self._last_fwd_obs_z = 99.0
        self._prev_fwd_d = float("inf")  # headway closing-rate baseline (reset per ep)
        self._shield_fired = False
        self._avoid_fired = False        # smart obstacle-avoidance shield fired this step (diag + future reward cost)
        self._route_follow_fired = False  # route-follow pure-pursuit shield fired this step (diag)
        self._lane_keep_fired = False
        self._tc_shield_fired = False
        self._tc_stop_served = False  # latched a confirmed stop at a stop sign
        self._tc_stop_dwell_ts = 0.0 # wall time the dwell started
        self._tc_stop_served_loc = None  # ego Location when served (sticky latch)
        self._lateral = 0.0
        self._heading_err = 0.0
        self._last_applied_action = np.zeros(3, dtype=np.float32)  # BC label reset per episode
        # clear blinkers on respawn so a fresh episode doesn't inherit the last
        try:
            self._ego.set_light_state(carla.VehicleLightState.Position)  # type: ignore[attr-defined]
        except Exception:
            pass

        return self._get_obs(), self._get_info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32),
                         self.action_space.low, self.action_space.high)
        # --- Safety supervisor (AI-independent hard veto) -------------------
        # Runs BEFORE the steer rate-limit / control build so a vetoed
        # brake/throttle is the value actually written to VehicleControl. Can
        # only veto (brake / cut-throttle / force-stop / hold-steer), never
        # propose. Independent of the PPO policy so a policy glitch cannot
        # cause an unsafe action. OFF during PPO training (cfg flag) so the
        # reward's crash-avoidance signal stays honest. See safety_supervisor.py
        # + SAFETY_CASE.md.
        # capture the driver's PRE-veto intent ALWAYS (not just when the
        # supervisor is on) so the diag can distinguish "a shield/supervisor is
        # holding the brake" from "the policy itself under-throttles" -- the key
        # question for the reward-hack vs latch-bug diagnosis.
        _pre_t = float(action[1])
        _pre_b = float(action[2])
        if self.cfg.get("safety_supervisor"):
            sa = self._safety_check(action)
            self._last_safety_veto = sa.rule_id if sa.vetoed else None
            if sa.vetoed:
                action[1] = sa.throttle
                action[2] = sa.brake
                if sa.override_steer:
                    action[0] = sa.steer
        # DIAG: log speed + action (applied + pre-veto) + obstacle + tc-shield
        # state every 20 steps. Moved OUT of the safety_supervisor gate
        # (2026-10-10) so it fires DURING PPO training (supervisor off) -- the
        # tc_shield (which IS on during training) and the reward-hack both
        # surface as "car not moving", and without this print they're invisible
        # (the blind spot that caused the false "WE ARE DEAD" alarms). If the
        # policy's OWN pre=[throttle,brake] shows throttle~0 / brake>0 while
        # stopped, that's the reward-hack (policy chose to sit); if pre shows
        # throttle>0 but act shows brake, a shield is overriding (the bug).
        if self.cfg.get("safety_diag") and self._step_count % 20 == 0:
            try:
                _v = self._ego.get_velocity()
                _sp = math.sqrt(_v.x ** 2 + _v.y ** 2 + _v.z ** 2)
                print(f"[diag] step={self._step_count} speed={_sp:.2f} "
                      f"act=[{float(action[0]):+.2f},{float(action[1]):.2f},"
                      f"{float(action[2]):.2f}] "
                      f"pre=[{_pre_t:.2f},{_pre_b:.2f}] "
                      f"veto={getattr(self, '_last_safety_veto', None)} "
                      f"obs_d={self._forward_obstacle_distance():.1f} "
                      f"obs_y={self._last_fwd_obs_y:.1f} "
                      f"obs_z={self._last_fwd_obs_z:.1f} "
                      f"nj={int(bool(self._near_junction))} "
                      f"stop_d={self._near_stop_dist} "
                      f"red={int(bool(self._tl_focus_red))} "
                      f"rdist={self._tl_focus_dist:.0f} "
                      f"tc={int(bool(self._tc_shield_fired))} "
                      f"hold={self._tc_red_hold_steps} "
                      f"lat={getattr(self,'_lateral',0.0):+.2f} "
                      f"lk={int(bool(getattr(self,'_lane_keep_fired',False)))} "
                      f"lkcorr={getattr(self,'_lk_corr',0.0):+.2f} "
                      f"av={int(bool(getattr(self,'_avoid_fired',False)))} "
                      f"rf={int(bool(getattr(self,'_route_follow_fired',False)))} "
                      f"rcmd={float(getattr(self,'_route_command',0.0)):+.2f}",
                      flush=True)
            except Exception:
                pass
        # --- Emergency SLAM shield (narrow, ON during training; independent of
        # the full supervisor above). If a tall in-lane obstacle is within
        # emergency_slam_dist, SLAM brake=1.0 / throttle=0 regardless of the
        # policy -- the "OBJECT <1.7 m -> SLAM THE BREAKS" rule. A reward
        # penalty (emergency_shield_penalty) fires on each use so the policy is
        # punished for NEEDING it (-> learns to brake earlier; not the
        # supervisor trap, which masks everything for free). _shield_fired is
        # read by _compute_reward below.
        self._shield_fired = False
        if self.cfg.get("emergency_brake_shield", True):
            _e = self._forward_obstacle_distance()
            if _e < self.cfg.get("emergency_slam_dist", 1.7):
                action[1] = 0.0      # throttle off
                action[2] = 1.0      # SLAM the brakes
                self._shield_fired = True
        # --- Traffic-control hard-stop shield (red lights + stop signs). ----
        # The "IF YOLO/GT sees red OR STOP -> MUST stop, look, if clear go"
        # rule. Fires during training (independent of the full supervisor).
        # Penalty-backed (tc_shield_penalty) so the policy is punished for
        # NEEDING it -> learns to stop at the line solo before the shield fires
        # (not the supervisor trap). Replaces red-run/stop-blow crash
        # terminations with a controlled stop -> should LENGTHEN episodes.
        # Priority: the emergency brake shield (<1.7 m SLAM) wins if it fired;
        # this only acts when that didn't. Sources OR'd (strictly safer): GT
        # latched focus light OR COCO vision red; GT stop sign OR YOLO stop.
        self._tc_shield_fired = False
        if self.cfg.get("traffic_control_shield", True) and not self._shield_fired:
            try:
                _v = self._ego.get_velocity()
                _spd = math.sqrt(_v.x ** 2 + _v.y ** 2 + _v.z ** 2)
            except Exception:
                _spd = getattr(self, "_speed_ms", 0.0)
            # ---- RED LIGHT: gradual brake to a halt at OUR light ----
            # (user 2026-10-09: "IF TRAFFIC LIGHT -- make sure it's a traffic
            # light; if trafficlight=red brake over distance of 3 meters then
            # come to a halt gradual brake, but if red anywhere else continue go
            # forward".) Only the GT latched focus light triggers a stop, and
            # _traffic_light_obs only latches a light that FACES the ego, so a
            # cross-street red (perpendicular, never green for us) is never
            # latched -> no deadlock at a red that isn't ours. When our red
            # clears / we pass it, the guard falls through (GO). R1/brake shield
            # still hard-stops anything <1.7 m during the approach.
            _red_seen = bool(self._tl_focus_red)
            _red_dist = float(self._tl_focus_dist) if _red_seen else float("inf")
            if (_red_seen and not self._tl_focus_passed
                    and _red_dist < self.cfg.get("tc_red_zone", 50.0)):
                self._tc_red_hold_steps += 1
                # STALE-RED BACKSTOP (user 2026-10-10: "if red anywhere else
                # continue go forward"): if we've held at this latched red
                # longer than any legitimate Town03 phase (~75 s sim, vs the
                # ~60 s worst-case 5-way red), the red "isn't ours" -- a
                # mislatch / broken light / wrong-phase light that never goes
                # green for our direction. Drop the focus and let the PPO's own
                # action flow (proceed). Mark passed so the reward treats it as
                # a proceed, not a red-run penalty. Bounded by the supervisor's
                # 600 s auto-recycle for true hard deadlocks.
                if self._tc_red_hold_steps > self.cfg.get("tc_stale_red_steps", 375):
                    # 2026-10-20 (mislatch re-latch fix): remember the light id
                    # being dropped so the latch selection below never re-latches
                    # it THIS episode. Without this, the car dropped the focus
                    # then re-latched the SAME never-green cross-street light
                    # next step -> hold counter reset -> another 375-step wait ->
                    # permanent stop loop (latch->wait->drop->re-latch forever).
                    # SAFE because the TL-cycle-shorten (tc_short_red_s=8 s =
                    # 160 steps << 375 backstop) means a LEGIT ego red never
                    # reaches the backstop -> any light that hits 375 steps is
                    # genuinely a never-green mislatch -> denylisting it can't
                    # cause a red-run.
                    if self._tl_focus is not None:
                        self._tl_dropped.add(self._tl_focus)
                    self._tl_focus = None
                    self._tl_focus_red = False
                    self._tl_focus_passed = True
                    self._tc_red_hold_steps = 0
                    self._tc_shield_fired = True   # skip stop-sign block below
                    print(f"[tc] STALE_RED step={self._step_count} "
                          f"dist={_red_dist:.1f} spd={_spd:.1f} -> drop focus, "
                          f"proceed (red not ours / never green)",
                          flush=True)
                else:
                    if _spd > self.cfg.get("tc_creep", 1.5):
                        # GRADUAL STOP (user 2026-10-17: "not an instant 90-0
                        # stop; gradual; if red >=10 m and speed >5 m/s stop
                        # gradually over the approach; if <=5 m/s stop within
                        # 6-7 m"). The OLD code ramped brake linearly in
                        # DISTANCE (0.10 far -> 1.00 at line) ignoring speed, so
                        # a fast car coasted at speed then got SLAMMED in the
                        # last few metres -- the "instant 90-0" the user saw.
                        # NEW: speed-aware constant-deceleration profile.
                        #   stop_zone = max(min_stop_d, v^2 / (2*a_comfort))
                        #     fast (>5 m/s): v=12 -> 29 m -> brake early, gradual
                        #       over the whole approach.
                        #     slow (<=5 m/s): floored at 6.5 m -> coast until
                        #       ~6-7 m out, then brake gently to a halt at the
                        #       line ("stop within 6-7 metres").
                        #   once engaged, brake = (v^2/(2d)) / a_max -- the decel
                        #   needed to stop exactly at the line. During the stop
                        #   v^2 shrinks in step with d, so brake self-regulates
                        #   to a near-CONSTANT comfortable value (no coast-then-
                        #   SLAM). Clamped 0.12..1.0 (floor so it never coasts
                        #   through at the last instant; 1.0 if physics demands
                        #   a hard stop because we got too close too fast).
                        _a_max = float(self.cfg.get("tc_brake_decel", 7.0))
                        # Constant-deceleration brake over the WHOLE red_zone
                        # approach (2026-10-25 stop-too-far fix): the old code
                        # gated the brake on _red_dist <= stop_zone and COASTED
                        # (0 brake) outside it, so drag-only decel bled speed far
                        # too slowly and the car fell below tc_creep (1.5 m/s)
                        # while still ~29 m from the light -> stopped dead 29 m
                        # short of the stop line ("stops too far to categorise as
                        # a stop"; live: step=1320 rdist=41 v=7.66 -> step=1400
                        # v=0.00 rdist=29). _req_a = v^2/(2*d) is the EXACT decel
                        # to bring the car to rest at the light; applying it from
                        # the moment red is latched (not just the last few m)
                        # decelerates gently over the whole 50 m approach and
                        # arrives at the line (v=7.66,d=41 -> _req_a=0.72, floor
                        # 0.12 -> decel 0.84 -> stops ~6 m short = at stop line).
                        # Floor 0.12 (0.84 m/s^2) backstops a coast-through at the
                        # last instant; R1 hard-stops <1.7 m regardless.
                        _req_a = (_spd * _spd) / (2.0 * max(_red_dist, 1.0))
                        action[1] = 0.0
                        action[2] = min(1.0, max(0.12, _req_a / _a_max))
                    else:
                        # stopped at a red. If a forward car is present but
                        # beyond tc_stop_gap, ease forward to close the gap
                        # (user 2026-10-16: stop <1.5 m behind the car ahead at
                        # a red, not a big conservative gap). CARLA needs
                        # throttle to roll (no auto-creep), so a small throttle
                        # inches the car forward at <tc_creep; once within
                        # tc_stop_gap, hold a light brake. No forward car / past
                        # the light -> just hold brake (the old behaviour).
                        # emergency_slam_dist (1.3 m) is the backstop; at creep
                        # speed the car stops in <0.3 m so this can't rear-end.
                        _fwd = self._forward_obstacle_distance()
                        _gap_tgt = float(self.cfg.get("tc_stop_gap", 1.2))
                        if (_fwd < 6.0 and _fwd > _gap_tgt
                                and not self._tl_focus_passed):
                            action[1] = 0.15   # gentle creep throttle
                            action[2] = 0.0
                        else:
                            action[1] = 0.0
                            action[2] = 0.35
                    self._tc_shield_fired = True
            else:
                self._tc_red_hold_steps = 0   # not held at a red -> reset
            # else: red cleared / green / passed, OR the red is "anywhere else"
            # (not a light facing us) -> continue forward (no shield action).
            # ---- STOP SIGN: stop -> dwell -> look -> if clear, go ----------
            # only if the red block didn't already act this step.
            if not self._tc_shield_fired:
                _gt_stop = (self._near_stop_dist
                            if self._near_stop_dist is not None else float("inf"))
                _y_stop = (self._yolo_stop_dist
                           if self._yolo_stop_dist is not None else float("inf"))
                _stop_dist = min(_gt_stop, _y_stop)
                if _stop_dist < self.cfg.get("tc_stop_zone", 12.0):
                    if not self._tc_stop_served:
                        if _spd > 0.5:
                            action[1] = 0.0
                            action[2] = 0.8
                            self._tc_shield_fired = True
                        else:
                            # reached a stop: latch served + start the dwell
                            self._tc_stop_served = True
                            self._tc_stop_dwell_ts = time.time()
                            # STICKY (2026-10-18): capture where we stopped so the
                            # reset gate below can tell a FLICKER (still at the sign)
                            # from a genuine "drove past" (moved clear of it).
                            try:
                                self._tc_stop_served_loc = self._ego.get_location()
                            except Exception:
                                self._tc_stop_served_loc = None
                    else:
                        # served: hold through dwell, then look -> if the
                        # forward path is clear beyond tc_stop_clear_m, release
                        # (proceed); if something's within it, keep waiting
                        # (all-way-stop give-way).
                        _dwell = time.time() - self._tc_stop_dwell_ts
                        if _dwell < self.cfg.get("tc_stop_dwell_s", 1.5):
                            action[1] = 0.0
                            action[2] = 0.35
                        elif self._forward_obstacle_distance() < self.cfg.get("tc_stop_clear_m", 6.0):
                            action[1] = 0.0
                            action[2] = 0.35
                        # else clear -> fall through (proceed)
                else:
                    # STICKY (2026-10-18): only reset once the ego has actually
                    # DRIVEN PAST the served stop line (moved >= tc_stop_clear_past_m
                    # from where it served). A direct-on stop sign's stop_sign_dist
                    # flickers across tc_stop_zone as the car creeps / the detection
                    # angle changes; the OLD unconditional reset here let that flicker
                    # reset _tc_stop_served, so the next in-zone frame re-fired the
                    # brake (-> latch -> reset -> re-brake ... = permanent stop).
                    if self._tc_stop_served:
                        _past = True
                        if self._tc_stop_served_loc is not None:
                            try:
                                _moved = self._ego.get_location().distance(
                                    self._tc_stop_served_loc)
                            except Exception:
                                _moved = float("inf")
                            _past = _moved >= self.cfg.get("tc_stop_clear_past_m", 8.0)
                        if _past:
                            self._tc_stop_served = False
                            self._tc_stop_served_loc = None
                        # else: still at the sign -> keep served (sticky); the
                        # served+dwell-passed branch above falls through to proceed.
        # --- Smart obstacle AVOIDANCE shield (steer around, don't dead-stop).
        # Fires only when neither the SLAM (<1.7m) nor a tc red/stop hold is
        # active (never dodge through a red/slam), AND a tall in-lane obstacle
        # is within avoid_trigger_m at driving speed. Picks the clear side
        # away from the obstacle's signed lateral offset (dead-centre -> the
        # lidar-clearer side) and overrides steer toward the gap + eases
        # throttle so it moves PAST the obstacle. Both sides boxed -> falls
        # through to the slam/stop below (lane-keep). Fires during ExpertDriver
        # demo recording too -> BC demos internalise the dodge (learnable).
        # --- Junction approach speed cap (2026-10-26) -----------------------
        # ACTION-side complement to the reward-side junction_speed_cap
        # (line ~3139). The reward is correct but too SLOW to bite: junction
        # detection (waypoint.is_junction OR a 10 m lookahead landing in one)
        # gives ~1.7 s warning at 6 m/s -- not enough for the policy to brake
        # from cruise to 3 m/s. The 17 straight-through junction crashes
        # (crash audit [[carla-crash-mode-audit]]) all hit at 4-7 m/s at nj=1
        # with av/R1 firing too late. This shield proactively brakes to bring
        # speed down to junction_speed_cap (default 3 m/s) over a 2-s lookahead
        # distance as the car approaches the mouth, giving av/R1 ~2x reaction
        # time (3 m / 3 m/s = 1.0 s vs 0.5 s at 6 m/s). Only touches throttle/
        # brake (action[1]/[2]) -- leaves steer to avoid/route-follow so the
        # turn still commits + av still dodges. Skipped when the emergency-slam
        # or a tc red/stop hold already fired (those win). Toggle off via
        # junction_speed_shield=False to revert (one-variable rollback).
        if (not self._shield_fired and not self._tc_shield_fired
                and self.cfg.get("junction_speed_shield", True)
                and getattr(self, "_near_junction", False)):
            try:
                _v = self._ego.get_velocity()
                _jspd = math.sqrt(_v.x ** 2 + _v.y ** 2 + _v.z ** 2)
            except Exception:
                _jspd = getattr(self, "_speed_ms", 0.0)
            _jcap = float(self.cfg.get("junction_speed_cap", 3.0))
            if _jspd > _jcap:
                # decel needed to reach _jcap over a 2-s lookahead distance
                # (u^2 - v^2 = 2 a s  ->  a = (u^2 - v^2) / (2 s), u=_jspd, v=_jcap).
                # floor the distance at 6 m so a slow-but-over-cap car still
                # eases off; clamp brake 0.12..1.0 (0.12 floor so it never
                # coasts through at the last instant; 1.0 if physics demands a
                # hard slow). Same a_max as the tc red-light shield.
                _ja_max = float(self.cfg.get("tc_brake_decel", 7.0))
                _j_dist = max(_jspd * 2.0, 6.0)
                _j_req_a = (_jspd * _jspd - _jcap * _jcap) / (2.0 * _j_dist)
                action[1] = 0.0
                action[2] = min(1.0, max(0.12, _j_req_a / _ja_max))
        self._avoid_fired = False
        if not self._shield_fired and not self._tc_shield_fired:
            self._obstacle_avoid(action)
        # --- Route-following shield: pure-pursuit the route waypoint at a
        # junction turn so the car takes the correct exit toward B (the BC'd
        # command column is too weak to steer the turn solo). Same guard as
        # avoidance: never fires when a slam or tc red/stop hold is active.
        self._route_follow_fired = False
        if not self._shield_fired and not self._tc_shield_fired \
                and not self._avoid_fired:
            # defer the turn if avoidance is actively dodging an obstacle --
            # don't let a route pure-pursuit steer overwrite the dodge steer
            # and drive the car back into the debris it's going around.
            if self.cfg.get("route_follow_shield", True):
                self._route_follow_shield(action)
        # --- Lane-departure-prevention nudge (narrow, edge-only, penalised).
        # NOT a continuous lane-centrer -- only fires when |lateral| is already
        # past lane_keep_threshold (near the lane edge) as a last-resort
        # corrective steer toward centre: steer = -k_lat*lateral - k_head*head.
        # blended into action[0]. A penalty fires on each use (no free ride ->
        # not the supervisor trap; the reward's k_lane_dev does the continuous
        # teaching). One-step-stale lateral/heading_err (stashed in _get_obs).
        self._lane_keep_fired = False
        self._lk_corr = 0.0          # last lane-keep correction (for the diag)
        # Micro-swerve deadband: zero the policy's sub-threshold steer chatter
        # BEFORE the lane-keep shield adds its (genuine) correction. The live
        # diag showed the policy MEAN wobbles ±0.04-0.08 with lk=0; this zeros
        # the <deadband portion that's pure chatter, not a real turn. The
        # shield's correction (added next) is unaffected (it's >> deadband).
        _db = float(self.cfg.get("steer_deadband", 0.0))
        if _db > 0.0 and abs(float(action[0])) < _db:
            action[0] = 0.0
        # Steer sanity cap on the POLICY's own output (2026-10-21, anti-swerve):
        # the frozen BC policy sometimes emits full-lock (-1.00) left while
        # stopped at a junction with NO obstacle/red/route-turn firing (av=0
        # rf=0 lk=0) -- a pathology that yaws the car off-lane ("MASSIVE swerve
        # to the left"). Cap the raw policy steer to +-policy_steer_cap so its
        # spurious full-lock becomes a gentle nudge. Shields that SET steer
        # (route-follow pure-pursuit, obstacle-avoid dodge) run AFTER this and
        # OVERWRITE action[0] with their own value -> legit sharp turns + dodges
        # still reach full lock when a shield commands them; lane-keep ADDS its
        # +-0.4 corr to the capped value (a real drift recovery, justified).
        _pcap = float(self.cfg.get("policy_steer_cap", 0.45))
        if _pcap > 0.0:
            action[0] = float(np.clip(action[0], -_pcap, _pcap))
        # Gated OFF at junctions/roundabouts: there the car MUST be free to
        # change lanes / follow the curve (signalled by the blinker below).
        # Holding the lane there would fight legitimate turns and lane changes
        # -> "stay in one lane EXCEPT roundabouts/junctions". On a normal road
        # segment the nudge keeps it pinned to its current lane. One-step-stale
        # _near_junction (stashed in _get_obs) is fine for a hard nudge.
        # EXCEPTION (2026-10-14): a junction nudge is still fired for EXTREME
        # lateral offset (>lk_junction_override, default 2.0 m). The 68.76M
        # policy swerves badly AT junctions (lat 3.36 m observed) and the full
        # junction gate let it swerve unchecked -> it left the lane, the red
        # latch (needs a facing ego) never locked, and it RAN reds. A real turn
        # / lane change stays <2 m off the waypoint path; >2 m at a junction is
        # swerving/off-roading, not a turn -> correct it. Lets the shield fix
        # the swerve AND the red-run-without-latch class.
        lat = getattr(self, "_lateral", 0.0)
        head = getattr(self, "_heading_err", 0.0)
        _nj = getattr(self, "_near_junction", False)
        _override = abs(lat) > self.cfg.get("lk_junction_override", 2.0)
        # 2026-10-20 (audit fix): gate OFF when the obstacle-avoid shield
        # fired this step -- a fired dodge steer (side*k, +/-0.55) would be
        # cancelled by a lane-keep +/-0.4 correction toward centre, leaving
        # a weakened net steer that can't clear the debris in time -> the
        # car drifts back into it -> R1 re-slams -> effective dead-stop.
        # _avoid_fired is set True by _obstacle_avoid (above, line ~1622)
        # which runs BEFORE lane-keep, so this reads the correct in-step
        # flag (it's reset to False at line 1620 each step before avoid).
        if (self.cfg.get("lane_keep_shield", True)
                and (not _nj or _override)
                and not self._avoid_fired):
            if abs(lat) > self.cfg.get("lane_keep_threshold", 1.2):
                # heading term sign: heading_err = -theta (atan2 of cross/dot),
                # so heading RIGHT (toward right wall) -> head<0, heading LEFT
                # -> head>0. To DAMP heading error (steer away from the wall the
                # nose points at), the heading gain must be +k_head*head: head<0
                # (nose right) -> steer left (neg), head>0 (nose left) -> steer
                # right (pos). The earlier `-k_head*head` was INVERTED -- it
                # pushed the car INTO the wall it was angled toward ("sometimes
                # swerves into wall"). Lateral term -k_lat*lat is correct: lat>0
                # (right of centre) -> steer left.
                corr = (-(self.cfg.get("lane_keep_k_lat", 0.35) * lat)
                        + (self.cfg.get("lane_keep_k_head", 0.9) * head))
                # clip cap LOWERED [-0.8,0.8]->[-0.4,0.4] (2026-10-16): the live
                # diag showed lkcorr saturating at 0.8 on ~every fire (max 0.80,
                # mean 0.757) -- i.e. the shield was BANG-BANG, not proportional.
                # A saturated 0.8 correction yaws the car hard one way, the
                # policy + rate-limiter yank it back -> the oscillation-swerve the
                # user reports. Pairing the soft 0.4 cap with the lowered k_lat
                # (0.25) + early threshold (0.45) makes the correction stay
                # proportional in the 0.45-1.6 m drift band (corr -0.11..-0.4) and
                # only saturate at extreme excursions -> gentle continuous nudges,
                # no reactive snap. Still overcomes the policy's ~0.12-0.18 mean
                # raw steer (net -0.07..-0.28); the rare saturated ±1.0 policy
                # action is a separate policy issue no cap could fully fix.
                corr = float(np.clip(corr, -0.4, 0.4))
                action[0] = float(np.clip(action[0] + corr, -1.0, 1.0))
                self._lane_keep_fired = True
                self._lk_corr = corr
        # Steer ACTUATOR rate-limit: cap |Δsteer| applied per control step to
        # cfg["steer_rate"]. The policy's raw action[0] (still recorded in
        # _last_steer for the k_steer_jitter reward) is the INTENT; the vehicle
        # only moves its wheels as fast as a real steering actuator can. This
        # kills the violent full-lock-left ↔ full-lock-right oscillation a
        # saturated-std policy emits, without hiding the noise from the reward
        # (the policy still pays k_steer_jitter for the intent it expressed).
        rate = self.cfg["steer_rate"]
        raw_steer = float(action[0])
        if getattr(self, "_avoid_fired", False):
            # 2026-10-20 (audit fix): a fired dodge steer (side*k, +/-0.55)
            # must reach the wheels THIS step, not be ramped by the rate-
            # limit (which caps the first step to +/-0.30) and then halved
            # again by the low-pass IIR (down to ~0.15). A ramped dodge at
            # crawl speed can't point the nose into the gap before R1 (<5 m)
            # re-brakes next step -> brake/crawl/brake oscillation -> dead-
            # stop behind debris the car could have passed. Bypass BOTH the
            # rate cap and the IIR so the full dodge steer is applied now.
            rl_target = raw_steer
            _alpha = 1.0
        else:
            # rate-limit (cap |Δ|), THEN low-pass smooth toward that target:
            # the rate-limit only caps BIG swings; a sign-flipping micro-
            # wiggle (Δ<rate) passes it untouched. The IIR averages that
            # chatter toward ~0 (amplitude ×(1-alpha) each step) while a
            # sustained turn converges in a few steps.
            rl_target = self._last_applied_steer + float(np.clip(
                raw_steer - self._last_applied_steer, -rate, rate))
            _alpha = float(self.cfg.get("steer_smooth", 1.0))  # 1.0 = off (legacy)
        applied_steer = self._last_applied_steer + _alpha * (rl_target - self._last_applied_steer)
        # GLOBAL ANTI-SWERVE BACKSTOP (2026-10-21): bound the final steer sent
        # to the wheels to +-steer_global_cap (0.6) regardless of source. The
        # route-follow pure-pursuit (gain 1.6) and the frozen policy both
        # saturate to full-lock (-1.0) at junctions -> the "MASSIVE swerve to
        # the left" + up to 9.4 m off-lane departures. 0.6 (~35 deg) is still a
        # solid junction turn at ~3 m/s but not a violent yaw that flings the
        # car off-lane. The obstacle-avoid +-0.55 dodge (now lat-guarded) still
        # passes under 0.6; lane-keep drift-recovery clips to 0.6 (still
        # strong). This is the final gate before the VehicleControl.
        _gcap = float(self.cfg.get("steer_global_cap", 0.6))
        # JUNCTION STEER CAP (2026-11-07): at nj=1 tighten the final gate from
        # steer_global_cap (0.6) to junction_steer_cap (0.35). The junction-speed-
        # shield caps SPEED but leaves steer unbounded -> full-lock yaw departs the
        # lane at 3 m/s = the "swerves left/right then crashes" mode (crash-window
        # audit: ep4/5 steer -1.0 at nj=1). This is the LAST gate before VehicleControl
        # so nothing downstream (lane-keep/route-follow/policy) can punch through it.
        # 0.35 still turns at 3 m/s but can't snap-depart. Non-junction keeps 0.6.
        if getattr(self, "_near_junction", False):
            _jgcap = float(self.cfg.get("junction_steer_cap", 0.35))
            if _jgcap > 0.0 and _jgcap < _gcap:
                _gcap = _jgcap
        else:
            # STRAIGHT STEER CAP (2026-11-07): mirror junction_steer_cap for nj=0.
            # Crash census (143 crashes): 7 straight full-LEFT swerves (-1.00) ->
            # crash, 5/7 coincided with av=1 (obstacle-avoid shield firing the
            # hard-left dodge). The policy ALSO emits -0.87 raw on clears (ep3,
            # policy_steer_cap 0.45 clips it to -0.45 sustained -> yaw off-lane).
            # The final-gate bound is the only thing that catches BOTH sources
            # (policy raw + obstacle-avoid dodge) regardless of who set steer,
            # because it's the LAST gate before VehicleControl. 0.30 (~17deg)
            # sustained at cruise ~9 m/s is a gentle drift lane-keep recovers,
            # not a lane-departure yaw. policy_steer_cap (0.45) alone was the
            # weakest gate but tightening IT would also clip shield-commanded
            # dodges/turns (route-follow/avoid run BEFORE it -- the comment at
            # ~L1791 claiming the opposite is WRONG); this final-gate cap avoids
            # that side effect. Set =0.6 (== steer_global_cap) to revert.
            _sgcap = float(self.cfg.get("straight_steer_cap", 0.30))
            if _sgcap > 0.0 and _sgcap < _gcap:
                _gcap = _sgcap
        if _gcap > 0.0:
            applied_steer = float(np.clip(applied_steer, -_gcap, _gcap))
        self._last_applied_steer = applied_steer
        # BC target: the action ACTUALLY applied after all shields + rate-limit.
        # A behavior-cloning recorder reads this as the imitation label so the
        # policy internalises the shielded behaviour (lane-keep / red-stop /
        # don't-crash) instead of depending on the shields at inference. This is
        # steer actually sent to wheels + post-shield throttle/brake.
        self._last_applied_action = np.array(
            [applied_steer, float(action[1]), float(action[2])], dtype=np.float32)
        # Companion to the raw-policy [diag] line above: prints the steer ACTUALLY
        # sent to wheels (post-deadband + post-low-pass) on the same %20 cadence.
        # Pair raw act[0] (first diag) vs applied (here) to verify micro-swerve
        # suppression: |raw|<deadband → applied drifts toward 0 (zeroed+smoothed);
        # small survivors are halved each step by the IIR (×(1-alpha)).
        if self.cfg.get("safety_diag") and self._step_count % 20 == 0:
            print(f"[diag-app] step={self._step_count} "
                  f"applied={applied_steer:+.3f} "
                  f"alpha={_alpha:.2f}")
        ctrl = carla.VehicleControl(  # type: ignore[attr-defined]
            steer=applied_steer,
            throttle=float(action[1]),
            brake=float(action[2]),
        )
        self._ego.apply_control(ctrl)

        # --- Hardcoded turn signals (blinkers, legally required). Pure
        # deterministic steer -> indicator: left when steering left, right when
        # steering right, both off when straight/stopped; brake light tracks
        # brake. Lights don't feed back into control -> zero learning/trap risk.
        try:
            ls = carla.VehicleLightState  # type: ignore[attr-defined]
            flags = ls.Position  # position lights always on (legal: lights on)
            if applied_steer < -self.cfg["blinker_steer_thresh"]:
                flags |= ls.LeftBlinker
            elif applied_steer > self.cfg["blinker_steer_thresh"]:
                flags |= ls.RightBlinker
            if float(action[2]) > 0.1:
                flags |= ls.Brake
            self._ego.set_light_state(flags)
        except Exception:
            pass

        # --- the timestep engine: action-repeat across frame_skip ticks --- #
        for _ in range(self.cfg["frame_skip"]):
            self._world.tick()

        self._step_count += 1
        self._total_env_steps += 1   # cumulative across episodes (durable log key)
        self._last_steer = float(action[0])

        obs = self._get_obs()
        reward, terminated, crashed = self._evaluate(action)
        # advance the reward-only steer history AFTER _evaluate so the jitter/jerk
        # terms above see the pre-current (prev / prev-prev) actions.
        self._prev2_steer_a = self._prev_steer_a
        self._prev_steer_a = float(action[0])
        truncated = self._step_count >= self.cfg["max_steps"]
        info = self._get_info()
        if crashed:
            info["crash"] = True
        if self.cfg.get("use_route") and self._route_completed:
            reward += self.cfg["route_complete_bonus"]
            terminated = True
            info["success"] = True
        # 2026-11-27: goal_reward block removed -- goal_distance=200000 (200km)
        # is UNREACHABLE in max_steps=4000 (max ~9.6km), so this never fired and
        # goal_reward=20 was dead config. route_complete_bonus (50, reachable via
        # use_route) + route_advance_bonus (8/waypoint) already cover the success
        # signal. Block left intentionally inert (distance check skipped).
        info["sim_dt"] = FIXED_DELTA_SECONDS * self.cfg["frame_skip"]
        if terminated or truncated:
            # Durable episode-termination log (2026-11-18): survives /tmp
            # truncation + PPO recycles so the "zero crashes over 200M" claim
            # is auditable end-to-end. Collisions previously terminated
            # SILENTLY -- only [idle] TERM printed -- so crashes were invisible.
            try:
                if crashed:
                    _reason = "crash"
                elif info.get("success"):
                    _reason = "success"
                elif getattr(self, "_idle_terminated", False):
                    _reason = "idle"
                elif truncated:
                    _reason = "max_steps"
                else:
                    _reason = "other"
                self._log_episode(_reason, float(reward), terminated, truncated)
            except Exception:
                pass   # logging must NEVER crash the env / disturb training
        return obs, float(reward), bool(terminated), bool(truncated), info

    def seed_total_env_steps(self, n: int):
        """Seed _total_env_steps from the loaded PPO checkpoint's num_timesteps
        so episode_log.jsonl's num_timesteps field is the GLOBAL step (not a
        per-PPO-instance counter that resets to 0 every recycle). Called by
        train_sb3 after PPO.load. 2026-11-27 audit fix."""
        try:
            self._total_env_steps = int(n)
        except Exception:
            pass

    def _log_episode(self, reason: str, reward: float,
                     terminated: bool, truncated: bool):
        """Append one JSONL line per episode end to cfg['episode_log_path'].

        Durable (project dir, not /tmp) -> survives PPO recycles + log
        truncation. Records the cumulative num_timesteps so a crash at, say,
        step 99.4M is locatable in the 200M run. Collisions are 'crash';
        offroad lane-invasion is also 'crash' (crashed=True covers both).
        """
        import json, os, datetime
        path = self.cfg.get("episode_log_path", "")
        if not path:
            return
        loc = self._ego.get_location() if self._ego else None
        vel = self._ego.get_velocity() if self._ego else None
        spd = (vel.x ** 2 + vel.y ** 2 + vel.z ** 2) ** 0.5 if vel else 0.0
        rec = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "reason": reason,
            "num_timesteps": int(self._total_env_steps),
            "ep_step": int(self._step_count),
            "reward": round(float(reward), 3),
            "speed_ms": round(float(spd), 3),
            "near_junction": bool(getattr(self, "_near_junction", False)),
            "x": round(float(loc.x), 2) if loc else None,
            "y": round(float(loc.y), 2) if loc else None,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except Exception:
                pass

    # ------------------------------------------------------------------ #
    # vehicle-class B/W overlay (ground-truth actor projection)
    # ------------------------------------------------------------------ #
    # CARLA vehicle type_id -> coarse class group. Used by the /seg feed to
    # render a per-class B/W silhouette panel (white=vehicle, black=road) with
    # each class a distinct gray + label, so the user can read the vehicle mix
    # (car/truck/van/bus/motorcycle) at a glance. Ground-truth from CARLA's own
    # actor list + type_id -- no YOLO, no extra camera (the obs cam intrinsics
    # are reused for the 3D->2D projection), so ZERO per-step render cost
    # beyond iterating the ~8-20 actors in the world.
    _VEH_CLASS = {
        "truck": "truck", "firetruck": "truck", "van": "van", "sprinter": "van",
        "bus": "bus", "motorcycle": "motorcycle", "harley": "motorcycle",
        "bicycle": "bicycle", "cyclist": "bicycle",
    }

    @staticmethod
    def _classify_vehicle(type_id: str) -> str:
        t = (type_id or "").lower()
        for k, v in CarlaRLEnv._VEH_CLASS.items():
            if k in t:
                return v
        # type_id is "vehicle.<brand>.<model>" -- if not truck/van/bus/etc,
        # treat as a normal car (the vast majority of CARLA vehicles).
        return "car"

    # per-class B/W gray level (255=white). car brightest; bigger/rarer darker.
    _CLASS_GRAY = {
        "car": 255, "van": 210, "truck": 170, "bus": 130,
        "motorcycle": 95, "bicycle": 80,
    }

    def _render_vehicle_seg(self, W: int = 320, H: int = 160) -> "np.ndarray | None":
        """Render a B/W per-class vehicle-silhouette image from the actor list.

        Reuses the obs camera intrinsics (mount x=2.0/z=1.4, FOV from cfg,
        pitch 0) to project each vehicle's 3D bounding box to a 2D screen
        rect, then fills it with the class's gray level on a black canvas.
        Ground-truth (CARLA actors), zero extra camera, ~O(N_actors) per call.
        Returns a (H, W) uint8 B/W image, or None if the world/ego isn't ready.
        """
        import numpy as np, math
        if self._world is None or self._ego is None:
            return None
        try:
            etf = self._ego.get_transform()
            fwd = etf.get_forward_vector()
            right = etf.get_right_vector()
            up = etf.get_up_vector()
            eloc = etf.location
            # camera mount: ego + (2.0 forward, 0 right, 1.4 up), pitch 0
            cam_loc = carla.Location(
                x=eloc.x + fwd.x * 2.0 + up.x * 1.4,
                y=eloc.y + fwd.y * 2.0 + up.y * 1.4,
                z=eloc.z + fwd.z * 2.0 + up.z * 1.4,
            )
            fov = float(self.cfg.get("fov", 90.0))
            fx = (W / 2.0) / math.tan(math.radians(fov) / 2.0)
            cx_p, cy_p = W / 2.0, H / 2.0
            canvas = np.zeros((H, W), dtype=np.uint8)
            label_img = np.zeros((H, W, 3), dtype=np.uint8)  # BGR for labels

            actors = self._world.get_actors()
            vehs = actors.filter("vehicle.*")
            for v in vehs:
                if v.id == self._ego.id:
                    continue
                vt = v.get_transform()
                ext = v.bounding_box.extent
                # 8 bbox corners in actor-local frame -> world
                corners_loc = []
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            vl = vt.location
                            corners_loc.append(carla.Location(
                                x=vl.x + vt.get_forward_vector().x * ext.x * sx
                                  + vt.get_right_vector().x * ext.y * sy
                                  + vt.get_up_vector().x * ext.z * sz,
                                y=vl.y + vt.get_forward_vector().y * ext.x * sx
                                  + vt.get_right_vector().y * ext.y * sy
                                  + vt.get_up_vector().y * ext.z * sz,
                                z=vl.z + vt.get_forward_vector().z * ext.x * sx
                                  + vt.get_right_vector().z * ext.y * sy
                                  + vt.get_up_vector().z * ext.z * sz,
                            ))
                # world -> camera space
                us = []
                vs_ = []
                in_front = False
                for cl in corners_loc:
                    rx, ry, rz = cl.x - cam_loc.x, cl.y - cam_loc.y, cl.z - cam_loc.z
                    depth = rx * fwd.x + ry * fwd.y + rz * fwd.z
                    if depth > 0.3:
                        in_front = True
                        cr = rx * right.x + ry * right.y + rz * right.z
                        cu = rx * up.x + ry * up.y + rz * up.z
                        us.append(fx * cr / depth + cx_p)
                        vs_.append(-fx * cu / depth + cy_p)
                if not in_front:
                    continue
                x0 = int(max(0, min(us) - 1)); x1 = int(min(W - 1, max(us) + 1))
                y0 = int(max(0, min(vs_) - 1)); y1 = int(min(H - 1, max(vs_) + 1))
                if x1 <= x0 or y1 <= y0:
                    continue
                cls = self._classify_vehicle(v.type_id)
                canvas[y0:y1 + 1, x0:x1 + 1] = self._CLASS_GRAY.get(cls, 255)
            return canvas
        except Exception:
            return None

    # ------------------------------------------------------------------ #
    # observation / info
    # ------------------------------------------------------------------ #
    def _latest_camera_frame(self) -> np.ndarray:
        img = self._sensors.drain("camera")
        if img is None:
            H, W = self.cfg["obs_height"], self.cfg["obs_width"]
            return np.zeros((H, W, 3), dtype=np.uint8)
        # carla.Image raw is BGRA -> RGB
        arr = np.frombuffer(img.raw_data, dtype=np.uint8)
        arr = arr.reshape((img.height, img.width, 4))
        arr = arr[:, :, [2, 1, 0]]  # BGRA -> RGB
        return arr.astype(np.uint8, copy=True)

    def _get_obs(self) -> dict:
        frame = self._latest_camera_frame()
        self._cam_buf.append(frame)
        stacked = np.stack(list(self._cam_buf), axis=0)  # (frame_stack, H, W, 3)

        # lidar BEV stack (the PRIMARY geometric observation)
        stacked_lidar = None
        if self.cfg["use_lidar"]:
            bev = self._latest_lidar_bev()
            self._lidar_buf.append(bev)
            stacked_lidar = np.stack(list(self._lidar_buf), axis=0)  # (S, G, G)
            self._latest_bev = bev  # stash for the safety supervisor's next
                                    # top-of-step obstacle-distance scan (the
                                    # supervisor runs BEFORE _get_obs in step)

        tf = self._ego.get_transform()
        vel = self._ego.get_velocity()
        forward = tf.get_forward_vector()
        speed_ms = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
        forward_speed_ms = vel.x * forward.x + vel.y * forward.y + vel.z * forward.z

        wp = self._world.get_map().get_waypoint(
            tf.location, project_to_road=True, lane_type=carla.LaneType.Driving  # type: ignore[attr-defined]
        )
        lane_tf = wp.transform
        lane_forward = lane_tf.get_forward_vector()
        # heading error between ego forward and lane forward (radians, signed)
        heading_err = math.atan2(
            forward.x * lane_forward.y - forward.y * lane_forward.x,
            forward.x * lane_forward.x + forward.y * lane_forward.y,
        )
        # signed lateral offset (metres, + = right of lane centre)
        right = carla.Vector3D(  # type: ignore[attr-defined]
            x=-forward.y, y=forward.x
        )
        delta = carla.Vector3D(  # type: ignore[attr-defined]
            x=tf.location.x - lane_tf.location.x,
            y=tf.location.y - lane_tf.location.y,
            z=0.0,
        )
        lateral = delta.x * right.x + delta.y * right.y
        # stash for the lane-departure-prevention nudge in step() (read at the
        # top of the NEXT step, one-step-stale -- fine for an edge-veto).
        self._lateral = lateral
        self._heading_err = heading_err

        # traffic-light state: the policy READS the sign directly (one-hot
        # red/yellow/green + distance to the nearest light ahead), so stopping
        # at reds is conditionable from step 0 instead of having to be learned
        # from 80x160 pixels first.
        red, yellow, green, tl_dist = self._traffic_light_obs(forward, wp)
        # SHIELDS-OFF stale-red backstop (2026-11-27): the tc-block backstop is
        # gated by traffic_control_shield (OFF in shields-off) -> never fires -> a
        # mislatched never-green red holds the focus forever -> stopped_at_red
        # stays True -> idle terminator exempt -> 4000-step stuck episode. This
        # runs in the OBS path (always executed) so it works in shields-off.
        # Guarded by `not traffic_control_shield` to avoid double-counting with
        # the tc block (which handles it in shields-on mode).
        if not self.cfg.get("traffic_control_shield", True):
            if (self._tl_focus_red and not self._tl_focus_passed
                    and self._tl_focus_dist < self.cfg.get("tc_red_zone", 50.0)):
                self._tc_red_hold_steps += 1
                if self._tc_red_hold_steps > self.cfg.get("tc_stale_red_steps", 375):
                    if self._tl_focus is not None:
                        self._tl_dropped.add(self._tl_focus)
                    self._tl_focus = None
                    self._tl_focus_red = False
                    self._tl_focus_passed = True
                    self._tc_red_hold_steps = 0
                    red = False  # focus dropped -> no longer "our red"
            else:
                self._tc_red_hold_steps = 0
        stop_sign, yield_sign, speedlim_sign, sign_dist = self._traffic_sign_obs(forward)
        # stash for the safety supervisor (R6 yield, R7/R8 junction) -- read at
        # the TOP of the next step (one-step-stale, fine for a hard veto).
        self._last_yield_sign = bool(yield_sign)
        # refresh the perception heartbeat so R8 fail-safe only fires on a real
        # perception gap, not the normal per-step cadence.
        self._perception_last_ts = time.time()

        # --- YOLO26x sign-reader: vision-based perception for the supervisor.
        # Defense-in-depth with ground-truth for stop/yield (brake if EITHER
        # sees it -> take the MIN, most cautious distance), and the SOLE source
        # for R5 speed-bump. Does NOT touch the driver's obs slots above.
        if self._sign_reader is not None:
            self._yolo_stop_dist = None
            self._yolo_yield = False
            self._bump_ahead = False
            sc = self._sensors.drain("sign_cam")
            if sc is not None:
                arr = np.frombuffer(sc.raw_data, dtype=np.uint8)
                arr = arr.reshape((sc.height, sc.width, 4))[:, :, [2, 1, 0]]
                dets = self._sign_reader.detect(arr)
                best_stop = None  # nearest stop sign (m)
                for d in dets:
                    if d.cls == "stop":
                        if best_stop is None or d.dist_m < best_stop:
                            best_stop = d.dist_m
                    elif d.cls == "yield":
                        self._yolo_yield = True
                    elif d.cls == "speed_bump":
                        self._bump_ahead = True
                if best_stop is not None:
                    self._yolo_stop_dist = best_stop

        # --- COCO pre-trained YOLO perception (vision "read from pixels") ---
        # Detects everything; for traffic lights reads the lit colour. Stashes
        # _yolo_tl_dets for the live-feed overlay (vision boxes vs ground-truth
        # side by side). With coco_tl_obs, the nearest red light also feeds the
        # obs TL slot (Phase-2 honest read-from-pixels deploy). Server down ->
        # [] -> falls back to ground-truth (fails safe, never breaks the loop).
        if self._coco is not None:
            # throttle the vision inference: re-run the COCO server every Nth
            # obs only (GPU cost), keep the last boxes for the overlay between
            # refreshes so the feed doesn't flicker. N=4 -> ~1.25 Hz refresh.
            self._coco_step = getattr(self, "_coco_step", 0) + 1
            if self._coco_step % max(1, int(self.cfg.get("coco_detect_every", 4))) == 1:
                pc = self._sensors.drain("percept_cam")
                if pc is not None:
                    arr = np.frombuffer(pc.raw_data, dtype=np.uint8)
                    arr = arr.reshape((pc.height, pc.width, 4))[:, :, [2, 1, 0]]
                    dets = self._coco.detect(arr)
                    # scale boxes from percept_cam (W,H) -> the 640x320 display
                    # so the overlay aligns (both 2:1, fov 90, same mount).
                    sx = 640.0 / max(1, pc.width)
                    sy = 320.0 / max(1, pc.height)
                    new_dets = []
                    best_red_d = None
                    for d in dets:
                        bx = [d.bbox[0] * sx, d.bbox[1] * sy,
                              d.bbox[2] * sx, d.bbox[3] * sy]
                        new_dets.append({
                            "bbox": bx, "state": d.state, "cls": d.cls,
                            "conf": d.conf, "dist": d.dist_m,
                        })
                        if (d.class_id == COCO_TL_CLASS
                                and d.state == "red"
                                and (best_red_d is None or d.dist_m < best_red_d)):
                            best_red_d = d.dist_m
                    self._yolo_tl_dets = new_dets
                    self._yolo_tl_red = best_red_d is not None
                    self._yolo_tl_dist = float(best_red_d) if best_red_d else 0.0

        # --- FAKE FLIR: drain the semantic-seg cam + convert to raw class ids.
        # After ColorConverter.Raw the tag id (CityObjectLabel) sits in one of
        # the BGR channels (version-dependent); take the MAX across BGR so it's
        # robust whether the tag is in R, B, or replicated to all three. Stash
        # the HxW uint8 class-id frame; the wrapper renders the thermal colormap.
        # Cheap (1 render + a reshape per step), no perception service.
        if self.cfg.get("fake_flir"):
            sg = self._sensors.drain("flir_cam")
            if sg is not None:
                try:
                    # CARLA semantic_segmentation: raw_data is BGRA and the tag
                    # (CityObjectLabel) already sits in the R channel (idx 2),
                    # with G/B usually zero; versions that replicate the tag to
                    # all channels are handled by max() across B,G,R. Read
                    # sg.raw_data DIRECTLY -- .convert(ColorConverter.Raw) can
                    # remap the buffer and was silently failing the reshape.
                    arr = np.frombuffer(sg.raw_data, dtype=np.uint8)
                    n = sg.height * sg.width * 4
                    if len(arr) >= n:
                        arr = arr[:n].reshape((sg.height, sg.width, 4))
                        self._latest_seg = arr[:, :, :3].max(axis=2).copy()
                    elif not getattr(self, "_seg_warn", False):
                        self._seg_warn = True
                        print(f"[flir] seg raw_data short: {len(arr)} vs {n}")
                except Exception as e:
                    if not getattr(self, "_seg_warn", False):
                        self._seg_warn = True
                        print(f"[flir] seg drain failed: {e!r}")

        # --- Intersection slow-down signal (REWARD-ONLY, not in the obs) ---
        # wp.is_junction is True when the ego is INSIDE a junction. A 10m
        # lookahead catches the APPROACH (car still on the approach lane but a
        # waypoint 10m ahead is already inside the junction mouth). next() can
        # branch at junction entries (one waypoint per possible exit lane); any
        # branch being a junction counts as "junction ahead".
        at_junction = wp.is_junction
        junction_ahead = False
        if not at_junction:
            # SPEED-PROPORTIONAL LOOKAHEAD (2026-11-07): was a fixed 10.0 m ->
            # speed-blind. Crash census mode D (19/143): car enters junction at
            # 9-10 m/s and T-bones cross traffic. At 8.85 m/s the fixed 10m gives
            # only 1.13s warning, but braking 8.85->3 (junction_speed_cap) needs
            # ~1.7s -> the junction_speed_shield fires ~0.6s too late AND then
            # computes its brake over a 2s following distance (17.7m) that doesn't
            # exist at first detection (only ~10m to the mouth) -> brakes ~1.8x
            # too gently -> enters at ~6.6 m/s. A speed-proportional lookahead
            # (~2.5s at any speed) gives the shield's 2s braking-distance
            # assumption room to actually exist. At 6 m/s (design) -> 15m (vs 10m,
            # a touch earlier, harmless); at 8.85 -> 22m / 2.5s. Floored at 10m so
            # a crawling car doesn't lose detection granularity. One-variable; set
            # junction_lookahead_secs=0 to revert to fixed 10m.
            _lj_s = float(self.cfg.get("junction_lookahead_secs", 2.5))
            _spd = getattr(self, "_speed_ms", 0.0)
            _lh = 10.0 if _lj_s <= 0.0 else max(10.0, _spd * _lj_s)
            nxt = wp.next(_lh)
            if nxt:
                junction_ahead = any(n.is_junction for n in nxt)
        near_junction = at_junction or junction_ahead
        self._near_junction = bool(near_junction)  # stash for the supervisor

        # route-following (L4 mission): advance the route index + derive the
        # turn command (the 13th state slot). Inert unless use_route.
        if self.cfg.get("use_route") and self._route:
            self._update_route(tf.location)

        _state_vals = [
            speed_ms * 3.6, heading_err, lateral, self._last_steer,
            red, yellow, green, tl_dist,
            stop_sign, yield_sign, speedlim_sign, sign_dist,
        ]
        if self.cfg.get("use_route"):
            _state_vals.append(self._route_command)
        state = np.array(_state_vals, dtype=np.float32)
        obs = {"camera": stacked, "state": state}
        if stacked_lidar is not None:
            obs["lidar"] = stacked_lidar
        return obs

    # ------------------------------------------------------------------ #
    # route-following (L4 mission layer) -- all inert unless use_route
    # ------------------------------------------------------------------ #
    def _build_route_planner(self) -> None:
        """Lazily build the GlobalRoutePlanner for the current map. Cached
        per map (rebuilt only when the map object identity changes). Only
        called when use_route. Imports route_planner lazily so the default
        12-state path never imports it (no networkx dependency for the PPO)."""
        from route_planner import GlobalRoutePlanner, GlobalRoutePlannerDAO
        wmap = self._world.get_map()
        if self._grp is None or self._grp_map_id != id(wmap):
            dao = GlobalRoutePlannerDAO(wmap, float(self.cfg["route_sampling_resolution"]))
            self._grp = GlobalRoutePlanner(dao)
            self._grp.setup()
            self._grp_map_id = id(wmap)

    def _plan_route(self, spawn_points: list) -> None:
        """Pick a destination whose straight-line distance from the ego is in
        [route_dest_min_m, route_dest_max_m] and trace a planned route to it.
        Fully defensive: any planner failure -> empty route, lane-follow only.

        Deterministic A->B replay: if self._route_file is set (from
        options={"route_file": <path>} on reset), load that premade route
        verbatim instead of planning a fresh one -- lets the policy FOLLOW a
        specific A->B route produced by route_tool.py. The route is rebuilt as
        (Waypoint, RoadOption) tuples by re-projecting each saved x,y,z onto
        the current map, so it survives a map reload. spawn_idx (point A) is
        honored by reset() before this is called."""
        # --- deterministic A->B replay: load a premade route verbatim ---
        if getattr(self, "_route_file", None):
            self._route, self._route_idx = [], 0
            self._route_command = 0.0
            self._target_wp = None
            self._route_completed = False
            try:
                import json as _json
                with open(self._route_file) as f:
                    doc = _json.load(f)
                wps = doc["waypoints"] if isinstance(doc, dict) else doc
                wmap = self._world.get_map()
                from route_planner import RoadOption as _RO
                built = []
                for w in wps:
                    loc = carla.Location(x=float(w["x"]), y=float(w["y"]), z=float(w["z"]))
                    wp = wmap.get_waypoint(loc, project_to_road=True,
                                           lane_type=carla.LaneType.Driving)
                    if wp is None:
                        continue
                    try:
                        ro = _RO[w["cmd"]]
                    except Exception:
                        ro = _RO.LANEFOLLOW
                    built.append((wp, ro))
                self._route = built
                print(f"[route] replay premade route: {len(built)} waypoints "
                      f"from {self._route_file}")
            except Exception as e:
                print(f"[route] route_file load failed ({e}); lane-follow only")
                self._route = []
            return
        if self._grp is None:
            try:
                self._build_route_planner()
            except Exception as e:
                print(f"[route] planner build failed ({e}); lane-follow only")
                self._route = []
                self._route_idx = 0
                self._route_command = 0.0
                self._target_wp = None
                self._route_completed = False
                return
        ego_loc = self._ego.get_location()
        dest_loc = None
        for _ in range(40):
            cand = self._rng.choice(spawn_points).location
            d = ego_loc.distance(cand)
            if self.cfg["route_dest_min_m"] <= d <= self.cfg["route_dest_max_m"]:
                dest_loc = cand
                break
        if dest_loc is None:  # fallback: farthest spawn point
            best, bd = None, -1.0
            for sp in spawn_points:
                d = ego_loc.distance(sp.location)
                if d > bd:
                    bd, best = d, sp.location
            dest_loc = best
        try:
            self._route = self._grp.trace_route(ego_loc, dest_loc)
        except Exception as e:
            print(f"[route] trace_route failed ({e}); lane-follow only")
            self._route = []
        self._route_idx = 0
        self._route_command = 0.0
        self._target_wp = None
        self._route_completed = False

    def _encode_route_command(self) -> float:
        """One signed scalar turn command for the 13th state slot, scanned
        forward from the current route index (next non-lane-follow maneuver):
        0 straight/lanefollow, -1/+1 LEFT/RIGHT, +/-0.25 changelane."""
        from route_planner import RoadOption
        horizon = min(self._route_idx + 20, len(self._route))
        for i in range(self._route_idx, horizon):
            opt = self._route[i][1]
            if opt == RoadOption.LEFT:
                return -1.0
            if opt == RoadOption.RIGHT:
                return 1.0
            if opt == RoadOption.CHANGELANELEFT:
                return -0.25
            if opt == RoadOption.CHANGELANERIGHT:
                return 0.25
            # STRAIGHT / LANEFOLLOW / VOID -> keep scanning for the next real turn
        return 0.0

    def _update_route(self, ego_loc) -> None:
        """Per-step: advance the route index as the ego passes waypoints,
        set the lookahead target, and derive the turn command. Defensive --
        any error leaves the command at 0.0 (lane-follow), never throws."""
        try:
            if not self._route:
                return
            rad = float(self.cfg["route_advance_radius"])
            _advanced = 0
            while (self._route_idx < len(self._route) - 1 and
                   ego_loc.distance(self._route[self._route_idx][0].transform.location) < rad):
                self._route_idx += 1
                _advanced += 1
            # DENSE per-waypoint route_advance_bonus (2026-11-27): route_complete_bonus
            # (50) only fires on FULL route completion -- at 87% crash, routes never
            # complete -> ZERO turn-learning signal. This fires each time _route_idx
            # advances (per waypoint passed), giving a dense +8 gradient toward
            # junction traversal/turns. With ~50-100 wps this is +400-800 cumulative.
            if _advanced > 0:
                self._route_advance_reward = float(
                    self.cfg.get("route_advance_bonus", 8.0)) * _advanced
            look = int(self.cfg["route_lookahead_m"] /
                       max(self.cfg["route_sampling_resolution"], 0.5))
            tgt_idx = min(self._route_idx + max(1, look), len(self._route) - 1)
            self._target_wp = self._route[tgt_idx][0]
            if self._route_idx >= len(self._route) - 1:
                self._route_completed = True
            self._route_command = self._encode_route_command()
        except Exception as e:
            self._route_command = 0.0
            self._target_wp = None
            print(f"[route] _update_route error ({e}); command zeroed")

    def _latest_lidar_bev(self) -> np.ndarray:
        """Bin the latest lidar sweep into a surround BEV occupancy grid.

        Returns a (G, G) uint8 0..255 map: ego at center, +x (forward) = up,
        +y (right) = right. Each cell = min(count, 5)/5 * 255 of obstacle
        points (z > lidar_z_filter, i.e. above the ground plane). Empty road =
        0; cars / walls / pedestrians = bright. uint8 (not float32) so SB3's
        is_image_space() -> True -> CombinedExtractor runs a NatureCNN on it
        (its OWN conv branch) instead of flattening 27k values into an MLP.
        """
        G = self.cfg["lidar_grid"]
        R = self.cfg["lidar_range"]
        cell = (2.0 * R) / G
        grid = np.zeros((G, G), dtype=np.uint8)
        if self._sensors is None or "lidar" not in self._sensors.queues:
            return grid
        cloud = self._sensors.drain("lidar")
        if cloud is None:
            return grid
        try:
            pts = np.frombuffer(cloud.raw_data, dtype=np.float32)
        except Exception:
            return grid
        if pts.size < 4:
            return grid
        pts = pts.reshape(-1, 4)
        # stash the forward-hemisphere points for the web forward-view. The
        # agent still gets the top-down BEV (below); this is display-only.
        try:
            _xf = pts[:, 0]
            _fm = (_xf > 0.5) & (_xf < 60.0)
            LIDAR_FWD_PTS[0] = pts[_fm]
        except Exception:
            LIDAR_FWD_PTS[0] = None
        x = pts[:, 0]; y = pts[:, 1]; z = pts[:, 2]
        zc = self.cfg["lidar_z_filter"]
        m = (z > zc) & (np.abs(x) <= R) & (np.abs(y) <= R)
        x, y = x[m], y[m]
        if x.size == 0:
            return grid
        # forward -> row (top = far ahead), right -> col (right = right)
        row = (G - 1 - ((x + R) / cell).astype(np.int64)).clip(0, G - 1)
        col = ((y + R) / cell).astype(np.int64).clip(0, G - 1)
        flat = np.zeros(G * G, dtype=np.float32)
        np.add.at(flat, row * G + col, 1.0)
        np.minimum(flat, 5.0, out=flat)
        flat *= (255.0 / 5.0)        # cap 5 hits -> 255; -> uint8
        return flat.reshape(G, G).astype(np.uint8)

    def _forward_obstacle_distance(self) -> float:
        """Nearest TALL obstacle in the ego's forward path cone (m), for R1.

        Re-scans the raw forward lidar points (stashed as LIDAR_FWD_PTS by
        _latest_lidar_bev, which runs in _get_obs before _safety_check) with a
        HEIGHT test, instead of the z-stripped BEV. The BEV's ground-plane filter
        (lidar_z_filter) removes flat road, but a HILL CREST's rising road
        surface still passes it and false-triggers R1 -> the car stalls at an
        uphill and won't climb. A real obstacle (car body / wall / pedestrian
        torso) has points well above safety_obstacle_height_m; a road ramp does
        not. So we require a tall vertical extent in the path cone.

        Sensor frame: x=forward, y=right, z=up; lidar mount at vehicle z=1.4m,
        so sensor_z = height_above_ground - 1.4. Returns inf when no lidar / no
        tall obstacle ahead.
        """
        pts = LIDAR_FWD_PTS[0]
        if pts is None or pts.size < 4:
            self._last_fwd_obs_y = 99.0
            self._last_fwd_obs_y_signed = 0.0
            self._last_fwd_obs_z = 99.0
            return float("inf")
        x = pts[:, 0]; y = pts[:, 1]; z = pts[:, 2]
        # tall-obstacle z threshold (sensor frame) + path cone (forward, in lane)
        z_thresh = self.cfg["safety_obstacle_height_m"] - 1.4
        cone_y = self.cfg["safety_obstacle_cone_y"]
        clear = self.cfg["safety_obstacle_clear_m"]
        # only count forward points BEYOND the ego's own body, in the ego's
        # lane, taller than a road ramp (a real obstacle, not a hill crest).
        m = (z > z_thresh) & (x > clear) & (x < self.cfg["lidar_range"]) & (np.abs(y) < cone_y)
        xf = x[m]
        if xf.size == 0:
            self._last_fwd_obs_y = 99.0
            self._last_fwd_obs_y_signed = 0.0
            self._last_fwd_obs_z = 99.0
            return float("inf")
        # nearest tall forward obstacle + its lateral offset / height, stashed
        # for the diag. |y|<0.5 = dead-ahead in-lane (a real lead vehicle); |y|>1.2
        # = off-centre (a junction-corner pole/building the cone caught -> the
        # car deadlocks at every junction mouth). Lets R1 false-positives be
        # told apart from real queued traffic instead of guessing.
        i = int(np.argmin(xf))
        ym = y[m]; zm = z[m]
        self._last_fwd_obs_y = float(abs(ym[i]))
        self._last_fwd_obs_y_signed = float(ym[i])   # signed (+right/-left) for the avoid shield's dodge-side pick
        self._last_fwd_obs_z = float(zm[i])
        self._last_fwd_obs_x = float(xf[i])   # forward range of the nearest tall obstacle -> scopes _dodge_side_clear's x-window
        return float(xf[i])

    def _dodge_side_clear(self, side: int) -> bool:
        """True if no TALL obstacle sits in the adjacent lane on `side`
        (-1=left, +1=right) within the IMMEDIATE dodge corridor forward ->
        there's room to dodge that way. Re-uses the forward-lidar + height
        test from _forward_obstacle_distance so a road ramp / kerb doesn't
        block us (only real tall obstacles count).
        2026-10-20 (audit fix): the OLD x-window [2.0, 10.0] was far too
        wide -- at a junction a far corner wall/building at x=6-10 m
        (irrelevant to a 3.8 m debris ahead) false-blocked the dodge side
        -> _obstacle_avoid returned False -> R1 dead-stop behind debris the
        car could have nudged past ("still not obstacle-avoiding"). Scope
        the scan to just past the nearest obstacle: x_max = min(10,
        max(4, obs_x+2.5)). Also require >=3 tall points (a cluster), not 0
        -- a single stray low hit (curb scatter / debris spray) used to
        block the whole dodge on its own."""
        pts = LIDAR_FWD_PTS[0]
        if pts is None or pts.size < 4:
            return True  # no lidar -> assume clear (don't deadlock at a stall)
        x = pts[:, 0]; y = pts[:, 1]; z = pts[:, 2]
        zt = self.cfg["safety_obstacle_height_m"] - 1.4
        _obs_x = getattr(self, "_last_fwd_obs_x", 6.0)
        _x_max = min(10.0, max(4.0, float(_obs_x) + 2.5))
        m = ((z > zt) & (x > 2.0) & (x < _x_max)
             & (np.sign(y) == side) & (np.abs(y) > 0.3) & (np.abs(y) < 4.0))
        return int(m.sum()) < 3   # <3 tall points = a clear gap, not a wall

    def _adjacent_lane_exists(self, side: int) -> bool:
        """A drivable lane borders the ego lane on `side` (-1 left, +1 right)?
        Guards against dodging off-road / into a kerb. NOTE: doesn't check
        oncoming direction -- the opposite-direction lane on an undivided
        road is still LaneType.Driving, so left-dodges there carry oncoming
        risk (acceptable for the sparse-traffic Town12 demo; refine with a
        heading-vs-lane-direction test later).
        """
        try:
            wp = self._world.get_map().get_waypoint(
                self._ego.get_location(), project_to_road=True,
                lane_type=carla.LaneType.Driving)
            if wp is None:
                return False
            adj = wp.get_left_lane() if side == -1 else wp.get_right_lane()
            return adj is not None and adj.lane_type == carla.LaneType.Driving
        except Exception:
            return False

    def _obstacle_avoid(self, action: np.ndarray) -> bool:
        """Smart obstacle avoidance: steer AROUND a tall in-path obstacle
        instead of dead-stopping behind it. The caller (step) only invokes
        this when neither the SLAM (<1.7 m) nor a tc red/stop hold is active,
        so we never dodge through a red or fight a slam. Bails only when:
          * the obstacle is off-centre (|obs_y|>avoid_inlane_y -- a junction
            corner pole, not a lead object -- leave to lane-keep/slam).
        NOTE: we NO LONGER bail at junctions or from a standstill. The old
        `_near_junction` + `speed<0.5` bails caused the "STAY THERE" deadlock:
        the safety supervisor's R1 (<5 m) brakes the car to 0 at a junction
        mouth behind a static debris prop, and with speed<0.5 + nj bails the
        avoidance shield could never restart -> the honest PPO sat forever
        behind a cone. The cross-traffic safety gate is `_dodge_side_clear`
        (lidar clearance on the dodge side) + `_adjacent_lane_exists`, NOT the
        junction flag -- a verified-clear gap is safe to take at any speed,
        including 0 (crawl throttle restarts motion). This runs AFTER the
        supervisor in step(), so a successful dodge's brake=0 / crawl throttle
        overrides the supervisor's R1 dead-stop.
        Dodge side = AWAY from the obstacle's signed lateral offset
        (obstacle right -> dodge left). Dead-centre -> the side with lidar
        clearance + an adjacent lane. Both sides boxed -> return False
        (caller falls through to the slam/stop). On success: override steer
        toward the gap, keep a crawl throttle, zero brake -> actually move
        PAST the obstacle. Fires during ExpertDriver demo recording too, so
        BC demos internalise the dodge (learnable, not a permanent crutch).
        """
        if not self.cfg.get("obstacle_avoid_shield", True):
            return False
        d = self._forward_obstacle_distance()
        if d >= self.cfg.get("avoid_trigger_m", 12.0):
            return False
        if self._last_fwd_obs_y > self.cfg.get("avoid_inlane_y", 1.6):
            return False
        sy = getattr(self, "_last_fwd_obs_y_signed", 0.0)
        if sy > 0.15:               # obstacle on our right -> must dodge left
            side, must = -1, True
        elif sy < -0.15:            # obstacle on our left -> must dodge right
            side, must = +1, True
        else:                       # dead-centre -> dodge toward a lidar-clear side
            # LIDAR-CLEARANCE ONLY (2026-10-20, Town10HD "still not obstacle-
            # avoiding" fix): the formal `_adjacent_lane_exists` check is too
            # strict on narrow one-way streets (Town10HD) where there's no
            # adjacent-lane OBJECT but there IS drivable room to squeeze past
            # a cone/box within the lane -> it returned False -> the car dead-
            # stopped behind debris it could have nudged past. The lidar BEV
            # IS the real safety gate: it sees oncoming traffic, walls, and
            # parked cars as hits, so a lidar-clear side is safe to nudge
            # toward (on a two-way street an oncoming car in the adjacent
            # lane blocks that side -> no dodge into it; on a narrow one-way
            # a lidar-clear side is the open shoulder/gap). Genuinely boxed
            # (both sides blocked) still falls through to slam/stop. This
            # subsumes the old junction-only relaxation -- lidar clearance is
            # the right gate everywhere, not just at junctions.
            left_clr = self._dodge_side_clear(-1)
            right_clr = self._dodge_side_clear(+1)
            if left_clr and right_clr:
                # 2026-11-07 (left-bias fix): was hardcoded -1 (left). Census
                # showed obstacle-avoid dodges went LEFT 75:7 -- this default
                # was the cause for dead-centre obstacles. Right is the safer
                # tie-break on right-hand traffic (same-direction shoulder, no
                # oncoming) AND counteracts the policy's learned left-pull on
                # the frames this shield fires. The lidar-clearance gate on the
                # chosen side still vetoes a boxed-in dodge either way.
                side, must = +1, False     # default right (driving-side + anti-left-bias)
            elif left_clr:
                side, must = -1, False
            elif right_clr:
                side, must = +1, False
            else:
                return False    # genuinely boxed both sides -> slam/stop
        # validate the chosen side. Both must-dodge and dead-centre use LIDAR
        # CLEARANCE ONLY (2026-10-20): the formal `_adjacent_lane_exists` gate
        # was too strict -- at a junction or on a narrow one-way (Town10HD)
        # there's no adjacent-lane object, so a must-dodge (obstacle off-centre,
        # e.g. obs_y=1.5) returned False -> av=0 -> R1 dead-stop behind debris
        # the car could have nudged past ("still not obstacle-avoiding"). The
        # lidar BEV is the real safety gate: it sees oncoming traffic, walls,
        # parked cars as hits, so a lidar-clear dodge side is safe to take
        # (on a two-way an oncoming car blocks that side -> no dodge). Dead-
        # centre: if the chosen side flipped to blocked, try the other.
        if not self._dodge_side_clear(side):
            if must:
                return False      # the only dodge side is blocked -> boxed -> stop
            side = -side
            if not self._dodge_side_clear(side):
                return False      # both sides blocked -> genuinely boxed -> stop
        k = self.cfg.get("avoid_steer_k", 0.55)
        # LAT-GUARD (2026-10-21, anti-overshoot): the dodge fires every step
        # while the obstacle is in range, so a sustained +-0.55 push drove the
        # car up to 8.9 m off-lane (lat +8.91 observed) -- "MASSIVE OFF THE LANE
        # swerve". Ease the dodge off as the car moves toward the dodge side:
        # once the car is >avoid_lat_guard (2 m) past centre toward the dodge
        # side, the obstacle is cleared and further push is off-roading -> ramp
        # k to 0. Smooth so the dodge still completes, just stops short of
        # leaving the road. side*lat > 0 means "already off toward dodge side".
        _lat = float(getattr(self, "_lateral", 0.0))
        _guard = float(self.cfg.get("avoid_lat_guard", 2.0))
        _k_eff = k * max(0.0, 1.0 - max(0.0, side * _lat) / _guard)
        action[0] = float(np.clip(side * _k_eff, -1.0, 1.0))
        # 2026-10-20 (audit fix): raised 0.20 -> 0.35. At 0.20 the car
        # crawled at ~0.09 m/s from standstill -- too slow to clear the
        # debris laterally before R1 (<5 m) re-braked next step, so a fired
        # dodge oscillated brake->crawl->brake and never completed. 0.35
        # gives enough forward creep to physically move past the obstacle
        # in the ~0.05-0.1 s the steer needs to point into the gap.
        action[1] = max(float(action[1]), 0.35)   # keep crawling past it
        action[2] = 0.0
        self._avoid_fired = True
        return True

    def _route_follow_shield(self, action: np.ndarray) -> bool:
        """Route-following shield: at a junction where the planned route
        commands a turn, pure-pursuit the route's target waypoint so the car
        takes the CORRECT exit (left/right) toward B -- instead of going
        straight (plain lane-follow). The BC'd command column is weak (norm
        ~0.014 -> command x weight ~0.007 steer, negligible vs +/-1 range),
        so the policy ALONE under-steers junctions and just lane-follows
        straight through; this shield GUARANTEES the turn at inference. At
        ExpertDriver recording time it mirrors the expert's own pure-pursuit
        turn branch (expert_driver.py:108-141), so the BC label stays
        consistent (the policy imitates the SAME pure-pursuit steer) -> the
        command column will strengthen over future re-BCs; the shield is the
        bridge until it does.

        Bails (False) when: not in route mode, no turn commanded, not at a
        junction, no target waypoint, or a red/stop/slam is holding (NEVER
        turn through a red or fight a slam). On success: override steer toward
        _target_wp, keep a light throttle, zero brake.
        """
        if not self.cfg.get("use_route", False):
            return False
        if not getattr(self, "_near_junction", False):
            return False
        if self._shield_fired or getattr(self, "_tc_shield_fired", False):
            return False  # don't turn through a red/stop or fight a slam
        route_cmd = float(getattr(self, "_route_command", 0.0) or 0.0)
        if abs(route_cmd) < 0.01:
            return False  # straight/lanefollow -> policy + lane-keep drive
        target_wp = getattr(self, "_target_wp", None)
        if target_wp is None:
            return False
        # CLEARANCE GATE (2026-10-25 red-release right-swerve crash fix):
        # once the red releases (or the stale-red backstop drops focus),
        # route-follow snaps the turn ON and -- lane-keep is OFF at
        # junctions so the turn survives -- commits the car into the
        # junction at up to cruise speed. If oncoming/cross traffic is in
        # the turn's forward path, R1 catches it too late (live: step~700
        # rcmd=+1.00, obs_d 3.3-4.0 m at 4.2-4.95 m/s = 0.67 s to impact
        # -> crash). Real-driver behaviour: YIELD until the forward path is
        # clear, THEN commit the turn. Gate on _forward_obstacle_distance;
        # if blocked, hold the nose straight + full brake and do NOT steer
        # the turn this step (route_follow_fired stays False -> diag rf=0 =
        # "yielding, not turning"). When traffic clears, the guard falls
        # through and the turn fires normally. R1 hard-stops <1.7 m anyway.
        _clear_m = float(self.cfg.get("route_follow_clear_gate_m", 8.0))
        if self._forward_obstacle_distance() < _clear_m:
            action[0] = 0.0   # hold nose straight (don't begin the turn)
            action[1] = 0.0   # no throttle
            action[2] = 1.0   # full brake = yield
            return False      # did not fire the turn this step
        try:
            tf = self._ego.get_transform()
            fwd = tf.get_forward_vector()
            loc = tf.location
            tloc = target_wp.transform.location
            dx = tloc.x - loc.x
            dy = tloc.y - loc.y
            # CARLA left-handed (x fwd, y right): head_t > 0 <=> target is to
            # the right of the nose -> steer right (+), same polarity as the
            # lane heading_err so k_pursuit reuses the expert's sign.
            head_t = math.atan2(fwd.x * dy - fwd.y * dx,
                                 fwd.x * dx + fwd.y * dy)
        except Exception:
            return False
        k_pursuit = self.cfg.get("route_follow_k", 1.6)
        gain = k_pursuit * (0.6 + 0.4 * abs(route_cmd))
        action[0] = float(np.clip(gain * head_t, -1.0, 1.0))
        action[1] = max(float(action[1]), 0.10)   # keep moving through the turn
        action[2] = 0.0
        self._route_follow_fired = True
        return True

    def _safety_check(self, action: np.ndarray):
        """Build the perception/vehicle snapshot and run the safety supervisor.

        Called at the top of step() BEFORE the steer rate-limit / control
        build, so a vetoed brake/throttle is what actually reaches the wheels.
        Returns the supervisor's SafeAction (vetoed or not).
        """
        vel = self._ego.get_velocity()
        speed_ms = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
        now = time.time()
        age = now - self._perception_last_ts if self._perception_last_ts else 0.0
        stop_dist = (self._near_stop_dist
                     if self._near_stop_dist is not None else float("inf"))
        tl_dist = self._tl_focus_dist if self._tl_focus_dist else float("inf")
        lim = self._active_speedlim  # m/s or None
        # YOLO union for stop/yield: brake if EITHER ground-truth or the vision
        # reader sees the sign -> take the MIN (most cautious) distance.
        gt_stop = (stop_dist if stop_dist != float("inf") else None)
        yolo_stop = self._yolo_stop_dist
        if gt_stop is not None and yolo_stop is not None:
            stop_dist = min(gt_stop, yolo_stop)
        elif yolo_stop is not None:
            stop_dist = yolo_stop
        vehicle = VehicleState(
            speed_ms=speed_ms,
            at_junction=self._near_junction,
            perception_age_s=age,
            has_lidar=(self._latest_bev is not None),
        )
        perception = PerceptionSnapshot(
            fwd_obstacle_dist_m=self._forward_obstacle_distance(),
            stop_sign_dist_m=stop_dist,
            red_light=bool(self._tl_focus_red),
            red_light_dist_m=tl_dist,
            red_passed=bool(self._tl_focus_passed),
            # vision-read red from the COCO YOLO traffic-light reader (the
            # honest "saw it in pixels" path). inf when no red seen so the
            # <= red_zone test can never fire on an absent detection.
            vision_red=bool(self._yolo_tl_red),
            vision_red_dist_m=(float(self._yolo_tl_dist)
                                if self._yolo_tl_red else float("inf")),
            active_speedlim_ms=(lim if lim is not None else 0.0),
            has_speedlim=(lim is not None),
            yield_sign=bool(self._last_yield_sign or self._yolo_yield),
            bump_ahead=bool(self._bump_ahead),  # R5 live via YOLO (no GT bump)
            near_junction=self._near_junction,
        )
        return self._safety.check(action, vehicle, perception)

    def _traffic_light_obs(self, forward, wp=None) -> tuple[float, float, float, float]:
        """Nearest traffic light ahead within tl_obs_range -> (red,yellow,green,dist_m).

        LATCHED: instead of re-selecting the "nearest light ahead" every step
        (which flickers between the ego's light and cross-street lights through
        a junction -- the one-hot red/green blinks on/off, AND the red reward
        signal becomes unreliable), we latch onto ONE light by actor id and
        track it until it clears (green) or the ego drives past it. This
        stabilizes BOTH the observation (no blinker) and the reward's red
        signal. Stashes _tl_focus_red / _tl_focus_dist / _tl_focus_passed for
        _evaluate (no lag: _get_obs runs before _evaluate in step()).

        Green is reported non-latched (green flicker is harmless -- green
        means "go" regardless of which green light). We only latch red/yellow
        (the states that demand a decision).
        """
        red = yellow = green = 0.0
        dist = 0.0
        # default stash (cleared each call; set only when a focus is active)
        self._tl_focus_red = False
        self._tl_focus_dist = 0.0
        self._tl_focus_passed = False
        if not self._tl_actors or self._ego is None:
            self._tl_focus = None
            return 0.0, 0.0, 0.0, 0.0
        try:
            loc = self._ego.get_location()
        except Exception:
            return 0.0, 0.0, 0.0, 0.0
        rng = self.cfg["tl_obs_range"]

        # --- existing focus: still valid? -------------------------------
        if self._tl_focus is not None:
            focus = None
            for tl in self._tl_actors:
                try:
                    if tl.id == self._tl_focus:
                        focus = tl
                        break
                except Exception:
                    continue
            if focus is not None:
                try:
                    st = focus.get_state()
                    tl_loc = focus.get_transform().location
                    dx = tl_loc.x - loc.x
                    dy = tl_loc.y - loc.y
                    d = math.hypot(dx, dy)
                    dot = dx * forward.x + dy * forward.y   # >0 ahead, <0 behind
                    is_red = (st == carla.TrafficLightState.Red)  # type: ignore[attr-defined]
                    is_yel = (st == carla.TrafficLightState.Yellow)  # type: ignore[attr-defined]
                    # keep the focus while it's still red/yellow AND not yet
                    # well behind us AND within range+hysteresis (1.5x so a
                    # brief occlusion / range edge doesn't drop it mid-run).
                    # DO NOT re-check _faces_us on the HOLD path (2026-10-15
                    # junction red-run fix): the facing-dot check is correct for
                    # ACQUIRING a new light (reject cross-street reds), but
                    # re-checking it every step on an already-latched light drops
                    # the latch the moment the ego heading rotates as it turns
                    # into the junction -- even though the light is still red
                    # and the car hasn't crossed the stop line. That drops
                    # _tl_focus_red -> tc shield (tc=0) disengages -> the PPO
                    # floors it through the red (the junction run-through bug).
                    # Hold until: green (is_red/is_yel both False -> fall
                    # through), or the ego drives past the light (dot<0 ->
                    # _tl_focus_passed=True -> shield stops), or out of range
                    # (d >= rng*1.5), or the stale-red backstop (375 steps).
                    if (is_red or is_yel) and dot > -8.0 and d < rng * 1.5:
                        if is_red:
                            red = 1.0
                        else:
                            yellow = 1.0
                        dist = d
                        self._tl_focus_red = bool(is_red)
                        self._tl_focus_dist = d
                        self._tl_focus_passed = (dot < 0.0)
                        return red, yellow, green, dist
                except Exception:
                    pass
            # focus cleared: went green, or ego drove well past / out of range
            self._tl_focus = None

        # --- find a NEW nearest-ahead red/yellow light to latch ---------
        best = None
        best_d = rng
        for tl in self._tl_actors:
            try:
                st = tl.get_state()
                if st != carla.TrafficLightState.Red and st != carla.TrafficLightState.Yellow:  # type: ignore[attr-defined]
                    continue   # only latch red/yellow (green needs no stop)
                # 2026-10-20 (mislatch re-latch fix): never re-latch a light the
                # STALE_RED backstop already dropped this episode -- it's a never-
                # green cross-street / sibling-phase light; re-latching it would
                # restart the 375-step hold -> permanent stop loop. Skip it.
                if tl.id in self._tl_dropped:
                    continue
                tl_loc = tl.get_transform().location
                dx = tl_loc.x - loc.x
                dy = tl_loc.y - loc.y
                d = math.hypot(dx, dy)
                if d >= best_d:
                    continue
                if (dx * forward.x + dy * forward.y) < 0.0:
                    continue   # only lights ahead (within +-90 deg of forward)
                # FACING CHECK (user 2026-10-09: "make sure it's a traffic
                # light; if red anywhere else, continue"): only latch a light
                # that FACES the ego (controls the ego's lane) -- its forward
                # must be roughly ANTI-aligned with the ego forward. A cross-
                # street red is physically ahead (dot>0 above) but faces
                # PERPENDICULAR (dot ~= 0) -> it never cycles green for us ->
                # latching it deadlocks the car at a red that isn't ours.
                # Reject it: that red is "anywhere else" -> continue forward.
                tl_fwd = tl.get_transform().get_forward_vector()
                if (tl_fwd.x * forward.x + tl_fwd.y * forward.y) \
                        > self.cfg.get("tc_red_facing_dot", -0.25):
                    continue   # not facing us -> not our light -> skip
                # LANE-ASSOCIATION GATE (2026-10-10): only latch a light that
                # CONTROLS the ego's own lane. A light that faces us (passes
                # the dot check) but controls the oncoming lane (opposite
                # lane_id sign), a cross-street (different road_id), or a
                # sibling turn-arrow on a different lane never goes green for
                # our direction -> latching it holds the car at a red that
                # isn't ours (the "stops and never moves" symptom). Match
                # road_id + lane_id SIGN. None = stop-waypoints unknown ->
                # fall back to facing-only (don't break latching on API fail).
                if self.cfg.get("tc_lane_assoc", True) and wp is not None:
                    _lanes = self._tl_stop_lanes.get(tl.id)
                    if _lanes is not None:
                        _ego_key = (
                            wp.road_id,
                            1 if wp.lane_id > 0 else (-1 if wp.lane_id < 0 else 0),
                        )
                        if _ego_key not in _lanes:
                            continue   # light controls a different lane -> not ours
                    else:
                        # _lanes is None: stop_waypoints unknown (e.g.
                        # Town10HD) -> the OLD behavior fell back to facing-
                        # only, which mislatched cross-street / sibling-phase
                        # lights that face us but NEVER go green for our
                        # direction -> the stale-red backstop released the car
                        # THROUGH the ego's real red ("STILL running reds").
                        # ROUTE-PROXIMITY FALLBACK (2026-10-20): only latch
                        # the light if it's within tc_route_proximity_m of a
                        # planned-route waypoint (it's ON our path -> controls
                        # our direction). Rejects off-route lights. If no
                        # route is available (lane-follow mode / Town12 grp
                        # fail -> _route empty), fall back to facing-only
                        # (unchanged) so non-route maps still latch. PPO-safe:
                        # obs/ckpt shape unchanged; PPO runs --use-route too so
                        # it learns from correctly-latched reds, not mislatches.
                        if self.cfg.get("use_route", False) and self._route:
                            _tl_loc = tl.get_transform().location
                            _prox = self.cfg.get("tc_route_proximity_m", 6.0)
                            if not any(
                                _tl_loc.distance(_rwp.transform.location) < _prox
                                for _rwp, _ in self._route
                            ):
                                continue   # light not on our route -> not ours
                best_d = d
                best = tl
            except Exception:
                continue
        if best is not None:
            self._tl_focus = best.id
            try:
                st = best.get_state()
                if st == carla.TrafficLightState.Red:  # type: ignore[attr-defined]
                    red = 1.0
                    self._tl_focus_red = True
                elif st == carla.TrafficLightState.Yellow:  # type: ignore[attr-defined]
                    yellow = 1.0
                    self._tl_focus_red = False
                dist = best_d
                self._tl_focus_dist = best_d
                self._tl_focus_passed = False
            except Exception:
                self._tl_focus = None
            return red, yellow, green, dist

        # --- no red/yellow ahead: report a green from the nearest-ahead
        # light of ANY state (non-latched; green flicker is harmless). This
        # keeps the one-hot meaningful ("green ahead" vs "no light ahead"). -
        gbest = None
        gbest_d = rng
        for tl in self._tl_actors:
            try:
                tl_loc = tl.get_transform().location
                dx = tl_loc.x - loc.x
                dy = tl_loc.y - loc.y
                d = math.hypot(dx, dy)
                if d >= gbest_d:
                    continue
                if (dx * forward.x + dy * forward.y) < 0.0:
                    continue
                gbest_d = d
                gbest = tl
            except Exception:
                continue
        if gbest is not None:
            try:
                st = gbest.get_state()
                if st == carla.TrafficLightState.Green:  # type: ignore[attr-defined]
                    green = 1.0
                elif st == carla.TrafficLightState.Red:  # type: ignore[attr-defined]
                    red = 1.0
                elif st == carla.TrafficLightState.Yellow:  # type: ignore[attr-defined]
                    yellow = 1.0
                dist = gbest_d
            except Exception:
                pass
        return red, yellow, green, dist

    def _traffic_sign_obs(self, forward) -> tuple[float, float, float, float]:
        """Nearest traffic SIGN ahead within sign_obs_range.

        Mirrors _traffic_light_obs. Returns (stop, yield, speed_limit, dist_m)
        one-hot + distance so the policy READS the sign meaning directly from
        the state (not just inferred from 80x160 pixels) and can condition on a
        stop sign from step 0. The RGB camera stays as the visual channel so
        the policy can also learn to recognise signs by appearance. (0,0,0,0)
        when no sign is ahead (or no signs exist on the map -- Town01 has a
        few stop signs; Town03 has more).

        Also stashes, for the reward (_evaluate reads these with no lag since
        _get_obs runs before _evaluate in step()): the nearest STOP sign's
        location+distance (for the stop-sign run state machine) and the nearest
        SPEED-LIMIT sign's value+location (for the speeding-excess penalty).
        Tracked independently of the one-hot return so a stop sign ahead still
        reports its geometry even when a nearer speed-limit/yield sign holds
        the one-hot slot.
        """
        # reset stashes fresh each call
        self._near_stop_loc = None
        self._near_stop_dist = None
        self._near_speedlim_val = None
        self._near_speedlim_loc = None
        self._near_speedlim_dist = None
        stop = yld = speedlim = 0.0
        dist = 0.0
        if not self._sign_actors or self._ego is None:
            return 0.0, 0.0, 0.0, 0.0
        try:
            loc = self._ego.get_location()
        except Exception:
            return 0.0, 0.0, 0.0, 0.0
        rng = self.cfg["sign_obs_range"]
        best = None; best_d = rng
        best_stop = None; best_stop_d = rng
        best_spd = None; best_spd_d = rng
        for sg in self._sign_actors:
            try:
                sl = sg.get_transform().location
                dx = sl.x - loc.x
                dy = sl.y - loc.y
                d = math.hypot(dx, dy)
                # only signs ahead of the ego (within +-60 deg of forward)
                if (dx * forward.x + dy * forward.y) < 0.0:
                    continue
                tid = sg.type_id  # e.g. "traffic.stop", "traffic.speed_limit.30"
                if d < best_d:
                    best_d = d; best = sg
                if tid == "traffic.stop" and d < best_stop_d:
                    best_stop_d = d; best_stop = sg
                elif "speed_limit" in tid and d < best_spd_d:
                    best_spd_d = d; best_spd = sg
            except Exception:
                continue
        if best is not None:
            try:
                tid = best.type_id
                if tid == "traffic.stop":
                    stop = 1.0
                elif "speed_limit" in tid:
                    speedlim = 1.0
                elif "yield" in tid or "unknown" in tid:
                    yld = 1.0
                dist = best_d
            except Exception:
                pass
        # stash stop-sign geometry for the reward
        if best_stop is not None:
            try:
                self._near_stop_loc = best_stop.get_transform().location
                self._near_stop_dist = best_stop_d
            except Exception:
                self._near_stop_loc = None
                self._near_stop_dist = None
        # stash speed-limit sign geometry + parsed value (km/h -> m/s)
        if best_spd is not None:
            try:
                self._near_speedlim_loc = best_spd.get_transform().location
                self._near_speedlim_dist = best_spd_d
                val = int(best_spd.type_id.rsplit(".", 1)[-1])  # "30" -> 30
                self._near_speedlim_val = float(val) / 3.6       # km/h -> m/s
            except Exception:
                self._near_speedlim_val = None
        return stop, yld, speedlim, dist

    def _get_info(self) -> dict:
        return {
            "step": self._step_count,
            "distance": self._distance,
            "fixed_delta_seconds": FIXED_DELTA_SECONDS,
            "frame_skip": self.cfg["frame_skip"],
        }

    # ------------------------------------------------------------------ #
    # reward + termination
    # ------------------------------------------------------------------ #
    def _evaluate(self, action) -> tuple[float, bool, bool]:
        """Return (reward, terminated, crashed).

        ``crashed`` is True ONLY for collision / genuine off-road termination —
        NOT for reaching the goal (which also sets terminated=True in step()).
        This lets the StopOnCrashRate callback count real crashes without
        miscounting successes.
        """
        cfg = self.cfg
        tf = self._ego.get_transform()
        vel = self._ego.get_velocity()
        cur = tf.location

        # Lane-relative geometry (used for centering AND progress). Computing
        # progress along the LANE forward (not the ego forward) is what kills
        # the circling / sideways path-farming exploit: a car driving in a
        # tight loop has ~0 net lane-forward displacement, so it cannot farm
        # distance or speed reward. A car going the wrong way is likewise
        # punished (lane-forward speed goes negative -> clamped to 0).
        wp = self._world.get_map().get_waypoint(
            cur, project_to_road=True, lane_type=carla.LaneType.Driving  # type: ignore[attr-defined]
        )
        lane_loc = wp.transform.location
        lane_forward = wp.transform.get_forward_vector()

        # distance travelled this step projected onto the lane forward (signed,
        # metres). max(>=0) so reversing / looping cannot accumulate distance.
        if self._prev_loc is not None:
            d = cur.x - self._prev_loc.x, cur.y - self._prev_loc.y
            step_dist = lane_forward.x * d[0] + lane_forward.y * d[1]
            self._distance += max(0.0, step_dist)
        self._prev_loc = carla.Location(x=cur.x, y=cur.y, z=cur.z)  # type: ignore[attr-defined]

        # centering: closer to lane centre is better
        lat_offset = math.hypot(cur.x - lane_loc.x, cur.y - lane_loc.y)
        half_lane = 2.0  # approx half-width for normalization
        centering = max(0.0, 1.0 - lat_offset / half_lane)

        # Road CURVATURE ahead: angle between the current lane forward and the
        # forward ~12 m ahead (wp.next). Near-parallel => straight; divergent =>
        # a real curve. Used to gate the straight-swerve penalty so the policy
        # is free to steer on curves but punished for |steer| on straights.
        # curve_amount = |1 - cos(theta)|: 0 when parallel, ~0.02 at ~11.5 deg.
        curve_amount = 0.0
        try:
            ahead = wp.next(12.0)
            if ahead:
                af = ahead[0].transform.get_forward_vector()
                curve_amount = abs(1.0 - (lane_forward.x * af.x + lane_forward.y * af.y))
        except Exception:
            curve_amount = 0.0

        # Anti-sway steer terms. _prev_steer_a is the GENUINELY previous action
        # (NOT _last_steer, which was just set to action[0] before _evaluate --
        # using that made this a no-op for the whole run: |a-a|=0). Fixed
        # 2026-10-02: jitter now fires for real, + a second-difference JERK term
        # that targets oscillation (smooth turns ≈ 0 jerk; L-R swaying = high).
        steer_jitter = abs(float(action[0]) - self._prev_steer_a)
        steer_jerk = abs(
            float(action[0]) - 2.0 * self._prev_steer_a + self._prev2_steer_a
        )

        # speed ALONG the lane (clamped >=0). Reversing, drifting sideways, or
        # spinning all have ~0 lane-forward speed -> no progress reward AND the
        # slow-penalty applies. This is the per-step quantity every term below
        # uses, so none of them can be gamed by non-forward motion.
        lane_speed = vel.x * lane_forward.x + vel.y * lane_forward.y
        speed_ms = max(0.0, lane_speed)

        # --- Traffic-light state (LATCHED — NOT the dead trigger-box API) -
        # OLD code used self._ego.is_at_traffic_light(), which is True only in
        # the approach trigger box and goes False the moment the ego enters the
        # junction -- so the red penalty almost NEVER fired and the agent never
        # learned to stop at reds ("STILL not stopping at reds"). NEW:
        # _traffic_light_obs (called by _get_obs just above _evaluate in step())
        # latched onto the nearest-ahead red/yellow light by actor id and stashed
        # _tl_focus_red / _tl_focus_dist / _tl_focus_passed. We drive the penalty
        # from THOSE -- reliable from first sight (60 m out) through the full
        # run-through. The latch also kills the cross-street flicker (the
        # "blinker" effect on the one-hot observation).
        red = bool(self._tl_focus_red)
        red_dist = float(self._tl_focus_dist)
        passed = bool(self._tl_focus_passed)
        # "stop zone": close enough that the agent should be slowing / stopped,
        # not cruising. Approaching at 60 m out is fine (no penalty); inside
        # red_stop_zone (25 m) and still moving -> creep; stopped inside 25 m
        # -> bonus. This is the reliable replacement for is_at_traffic_light().
        red_stop_zone = cfg["red_stop_zone"]
        red_close = red and (not passed) and (0.0 < red_dist < red_stop_zone)
        stopped_at_red = red_close and speed_ms < 1.0
        # IDLE-EXEMPT red stop: the tc SHIELD stops the car at up to tc_red_zone
        # (50 m) from the light (proportional brake), but stopped_at_red above
        # only counts inside red_stop_zone (25 m) -- so a shield-forced stop at
        # 40 m was NOT seen as "at a red" -> the idle-terminator counted it and
        # killed the episode at 150 steps, cutting a legitimate red-stop short
        # (and, under RL, teaching the agent to NOT stop at reds to avoid the
        # term). stopped_near_red drops the distance gate so ANY latched-red
        # (red and not passed) stop is idle-exempt. Bounded by the shield's
        # stale-red backstop (375 held steps -> drops the latch -> red=False ->
        # idle resumes). Used ONLY for the idle-exempt, NOT for the
        # stop-bonus / slow-scale (those stay dist-gated to reward stopping
        # NEAR the line, not 40 m back).
        stopped_near_red = red and (not passed) and speed_ms < 1.0
        # running a red = the latched red light is now BEHIND the ego (the ego
        # drove past it) while it stayed red. Reliable across the full junction
        # (no trigger-box dependence). _red_pending kept as a sticky latch so a
        # brief frame where the focus drops mid-junction doesn't forgive the run.
        if red and passed and speed_ms > 0.5:
            self._red_pending = True
        elif (not red) or stopped_at_red:
            self._red_pending = False
        running_red = bool(self._red_pending) and red and passed and speed_ms > 0.5

        # centering only counts above 3 m/s so a stationary/creeping car can't
        # farm it (the parked-car exploit). The slow-penalty below is smooth
        # and proportional, so there's no threshold for the policy to sit just
        # above (the creep-then-crash exploit).
        moving = speed_ms > 3.0
        centering_term = cfg["k_centering"] * centering * (1.0 if moving else 0.0)
        slow_penalty = cfg["k_idle"] * max(0.0, cfg["target_speed"] - speed_ms)

        # Straight-road swerve penalty: punish |steer| magnitude ONLY when the
        # road ahead is straight (curve gate), the car is centered (centering
        # gate), and it's moving. Gates multiply smoothly to 0 on curves /
        # off-centre / slow, so steering for an actual turn or to re-centre is
        # never penalized — only pointless steering on a straight, centered,
        # moving stretch. This is the direct "don't swerve if straight; steer
        # only for the turn" shaping the user asked for.
        curve_gate = max(0.0, 1.0 - curve_amount / 0.02)   # 1 straight, 0 curve
        straight_swerve_penalty = (
            cfg["k_straight_swerve"] * abs(float(action[0]))
            * curve_gate * centering * (1.0 if moving else 0.0)
        )
        # ANTI-REWARD-HACK (2026-10-10): the old `slow_penalty = 0.0` at a red
        # made sitting-at-red net +3.49/step (+k_survival 2.0 + k_red_stop_bonus
        # 1.5, slow zeroed) -> a farmable well; the policy learned to STOP and
        # never move (the "0.0 m/s, never moving" symptom). Now SCALE
        # slow_penalty (not zero) so sitting is only +0.49/step (survives >
        # crash, but driving +2-3/step > sitting -> the agent GOES on green).
        # NOT 1.0: full slow 6.0 -> sitting -4.01/step < crashing-early +48 ->
        # re-introduces crash-cycling (the 2026-10-05 failure mode).
        if stopped_at_red:
            slow_penalty *= self.cfg.get("tc_red_slow_scale", 0.25)

        # SOFT red-light nudge: bonus for correctly stopping -- ONE-TIME per
        # stop (latched _red_stop_bonus_served) so it rewards the ACT of
        # stopping, not every step spent sitting (the per-step +1.5 was the
        # other half of the +3.49/step well). Resets when the red clears / the
        # car moves / the focus drops, so each legitimate stop earns it once.
        if stopped_at_red and not self._red_stop_bonus_served:
            red_stop_bonus = cfg["k_red_stop_bonus"]
            self._red_stop_bonus_served = True
        else:
            red_stop_bonus = 0.0
            if not stopped_at_red:
                self._red_stop_bonus_served = False
        red_creep_penalty = 0.0
        # creep fires only in the STOP ZONE (inside red_stop_zone, still ahead)
        # or once running it -- NOT at 60 m approach (the agent is free to
        # approach at cruise speed and only must slow within 25 m).
        if (red_close or running_red) and speed_ms > 0.5:
            red_creep_penalty = cfg["k_red_creep"] * speed_ms
        # confirmed red-run: extra per-step cost (user 2026-08-18: harsher
        # red-light punishment). Per-step (no cliff/terminate) so it stays
        # learnable; a confirmed run@6 now totals ~-23/step.
        red_run_penalty = cfg["k_red_run"] if running_red and speed_ms > 0.5 else 0.0

        # --- Stop-sign state machine (mirrors red-light) -----------------
        # stop_ahead: the nearest stop sign ahead is within stop_trigger_dist
        # (the approach zone where stopping is due). Latch a pending run on
        # first approach while moving; track forward progress past the entry
        # point; a confirmed run = passed stop_run_dist without stopping.
        # Clear on stop (correctly waited) or once the sign is no longer ahead
        # (passed it). _near_stop_* are stashed by _traffic_sign_obs earlier in
        # the same step() -> no lag.
        stop_ahead = (self._near_stop_loc is not None
                      and self._near_stop_dist is not None
                      and self._near_stop_dist < cfg["stop_trigger_dist"])
        if stop_ahead and speed_ms > 0.5 and not self._stop_pending:
            self._stop_pending = True
            self._stop_entry_loc = carla.Location(x=cur.x, y=cur.y, z=cur.z)
        stop_run_progress = 0.0
        if self._stop_pending and self._stop_entry_loc is not None:
            stop_run_progress = math.hypot(cur.x - self._stop_entry_loc.x,
                                            cur.y - self._stop_entry_loc.y)
            if (not stop_ahead) or (speed_ms < 1.0):
                # released: passed the sign (no longer ahead) OR stopped
                # (correctly waited). Keep the latch only while still
                # approaching/at a red... while still moving toward a stop.
                self._stop_pending = False
                self._stop_entry_loc = None
        running_stop = self._stop_pending and stop_run_progress > cfg["stop_run_dist"]
        stopped_at_stop = stop_ahead and speed_ms < 1.0
        if stopped_at_stop:
            # 2026-11-27: was slow_penalty=0.0 (fully waived) -> after the latched
            # +0.5 bonus, sitting at a stop sign cost only -0.01/step (k_time) with
            # no leave-gradient. SCALE (not zero) by tc_red_slow_scale (0.25, mirrors
            # the red-light treatment) -> -1.5/step pull after the bonus, giving the
            # value net a clear "leave now" signal once the stop is served.
            slow_penalty *= float(cfg.get("tc_red_slow_scale", 0.25))
        # LATCHED (2026-11-26): was per-step unlatched -> sitting at a stop sign
        # = +0.49/step FOREVER (slow waived + 0.5/step + no idle-term since
        # _tc_stop_served never set without the shield) -> a farmable well the
        # policy would find once steer exploration is restored. Now one-time
        # per stop (mirrors _red_stop_bonus_served); resets when the car moves
        # off. Sitting long is now net-negative (just +0.5 once, then -0.01/step
        # k_time) -> not farmable.
        if stopped_at_stop and not self._stop_stop_bonus_served:
            stop_stop_bonus = cfg["k_stop_stop_bonus"]
            self._stop_stop_bonus_served = True
        else:
            stop_stop_bonus = 0.0
            if not stopped_at_stop:
                self._stop_stop_bonus_served = False
        stop_creep_penalty = 0.0
        if (stop_ahead or running_stop) and speed_ms > 0.5:
            stop_creep_penalty = cfg["k_stop_creep"] * speed_ms
        stop_run_penalty = cfg["k_stop_run"] if running_stop and speed_ms > 0.5 else 0.0

        # --- Speed-limit sign (latched, persists through the segment) ----
        # A speed-limit sign, once seen ahead, latches its value into
        # _active_speedlim and persists (a sign governs the whole segment, not
        # just while in view) until a different limit is seen or the episode
        # resets. Penalize exceeding it (with a small slack for control noise).
        if self._near_speedlim_val is not None:
            self._active_speedlim = self._near_speedlim_val
        speedlim_excess_penalty = 0.0
        if self._active_speedlim is not None:
            excess = speed_ms - (self._active_speedlim + cfg["speedlim_slack"])
            if excess > 0.0:
                speedlim_excess_penalty = cfg["k_speedlim_excess"] * excess

        # PROGRESSIVE lane-departure penalty: once the car drifts beyond
        # lane_dev_free metres from centre, it loses reward per metre — a
        # continuous "stay between the lanes" push that turns on BEFORE the
        # offroad cliff, not just a crash at the edge.
        lane_dev_penalty = cfg["k_lane_dev"] * max(
            0.0, lat_offset - cfg["lane_dev_free"]
        )

        # CAP progress at the EFFECTIVE (context-aware) speed cap and penalize
        # exceeding it. The old linear, unbounded progress term + a fixed crash
        # penalty made "drive fast into a wall" net-positive (the speed-crash
        # exploit seen at ~40k steps, ep_len 184->19 while ep_rew climbed). The
        # per-step reward peaks at the cap and falls off above it. The cap is
        # now CONTEXT-AWARE (2026-10-19): high on a clear straight (rewards
        # speed -> the policy LEARNS to go fast), dropping to cruise_floor on a
        # curve (rewards slowing for the turn). curve_gate (1 straight -> 0
        # curve) is computed above for straight_swerve_penalty; reused here.
        # Junctions are capped separately by junction_fast_penalty (3 m/s), so
        # this straight/curve axis is the only one the cap needs to model.
        _eff_cap = (cfg["cruise_floor"]
                    + (cfg["speed_cap"] - cfg["cruise_floor"]) * curve_gate)
        capped_speed = min(speed_ms, _eff_cap)
        fast_penalty = cfg["k_fast"] * max(0.0, speed_ms - _eff_cap)

        # INTERSECTION slow-down: penalize speed above the cautious creep cap
        # while AT or APPROACHING a junction. Lets the car creep through (turn,
        # yield to cross traffic) but kills the blow-through-at-cruise crash.
        junction_fast_penalty = 0.0
        if self._near_junction:
            junction_fast_penalty = cfg["k_junction_fast"] * max(
                0.0, speed_ms - cfg["junction_speed_cap"]
            )

        # DENSE headway / BRAKE shaping: continuous gradient toward braking
        # for a lead vehicle, not just the terminal crash penalty. gap>0 only
        # when a tall in-lane obstacle is within headway_warn; closing>0 only
        # when we're gaining on it this step. closeness * (1 + closing) -> a
        # fast approach to a close car is strongly negative (BRAKE), a far/slow
        # approach is ~0 (the natural "keep headway" reward by absence).
        headway_penalty = 0.0
        fwd_d = self._forward_obstacle_distance()
        prev = getattr(self, "_prev_fwd_d", float("inf"))
        if fwd_d < cfg["headway_warn"]:
            gap = cfg["headway_warn"] - fwd_d          # 0..warn, bigger = closer
            # closing = m gained on the lead this step; 0 on the first step
            # (prev=inf guard) so the penalty never blows up to inf at ep start.
            closing = (max(0.0, prev - fwd_d) if prev < float("inf") else 0.0)
            headway_penalty = (cfg["k_headway"] * gap
                                * (1.0 + cfg["k_close"] * closing))
        # When STOPPED at a red behind a lead car, the close stop is the GOAL
        # (user spec <1.5 m), not a penalty. Waived only while held at a red +
        # nearly stopped + close. 2026-11-27: was gated on _tc_red_hold_steps
        # (only set inside the tc-shield block, OFF in shields-off) -> NEVER
        # fired in shields-off -> stopping at a red behind a lead cost -3.83/step
        # headway (~-850 total) vs red-running+crash -304 -> the reward PREFERRED
        # crashing. Gate on stopped_at_red/stopped_near_red (already computed,
        # shields-off-visible) instead.
        if ((stopped_at_red or stopped_near_red)
                and fwd_d < 4.0 and speed_ms < 1.5):
            headway_penalty = 0.0
        self._prev_fwd_d = fwd_d

        # Emergency-shield penalty: if the <1.7 m SLAM fired this step, the
        # policy pays for NEEDING the last-resort brake -> no free ride off
        # the shield (the thing that made the full-supervisor trap). This is
        # what keeps the narrow training shield honest.
        shield_penalty = (cfg["emergency_shield_penalty"]
                           if getattr(self, "_shield_fired", False) else 0.0)
        # Lane-keep nudge penalty: paid when the edge-departure nudge fired.
        lane_keep_penalty = (cfg["lane_keep_penalty"]
                              if getattr(self, "_lane_keep_fired", False) else 0.0)
        # Traffic-control shield penalty: paid when the red-light / stop-sign
        # hard-stop shield had to brake the car (NOT during the stopped hold --
        # only the "you didn't stop, I had to" fire). Anti-free-ride so the
        # policy learns to stop at the line solo before the shield fires.
        tc_shield_penalty = (cfg["tc_shield_penalty"]
                             if getattr(self, "_tc_shield_fired", False) else 0.0)

        # PER-STEP curb / off-road penalty: offroad_penalty (100, terminal) fires
        # ONLY on the lane_invasion sensor event (one-shot crossing), NOT per-step
        # for BEING on the curb. This fills that gap: query the ACTUAL lane type
        # (LaneType.Any, not Driving) and penalize every step on a non-Driving
        # lane. wp_any is None only fully off-road -- treat that as curb too.
        wp_any = self._world.get_map().get_waypoint(
            cur, project_to_road=True, lane_type=carla.LaneType.Any  # type: ignore[attr-defined]
        )
        on_curb = (wp_any is None
                   or wp_any.lane_type != carla.LaneType.Driving)  # type: ignore[attr-defined]
        curb_penalty = cfg["k_curb"] if on_curb else 0.0

        # --- DCARW (EGCARL) context-aware reward weighting, gated by
        # cfg["dcarw"]. OFF (default) -> both scales = 1.0 -> reward is
        # byte-identical to the pre-DCARW reward (no disturbance to the running
        # PPO / cold-start proof). ON -> a lead-proximity density proxy (reuses
        # fwd_d computed above; 0 extra per-step cost) up-weights k_progress on
        # open road and headway_penalty with a close lead. v0 proxy; see the
        # cfg-defaults comment for the surround-density upgrade path.
        if cfg.get("dcarw", False):
            _lp = max(0.0, 1.0 - fwd_d / cfg["headway_warn"])  # 1 close lead, 0 open
            _dcarw_speed_scale = 1.0 + cfg["dcarw_speed_boost"] * (1.0 - _lp)
            _dcarw_safety_scale = 1.0 + cfg["dcarw_safety_boost"] * _lp
        else:
            _dcarw_speed_scale = 1.0
            _dcarw_safety_scale = 1.0

        reward = (
            cfg["k_progress"] * _dcarw_speed_scale * capped_speed  # capped motion up to cruise
            + centering_term
            + red_stop_bonus                           # + correctly waiting at red
            + stop_stop_bonus                           # + correctly waiting at stop
            - cfg["k_steer_jitter"] * steer_jitter
            - cfg["k_steer_jerk"] * steer_jerk           # oscillation / swerving
            - straight_swerve_penalty                    # |steer| on straights
            - cfg["k_time"]
            + cfg["k_survival"]                          # +survival bonus per step alive
            - slow_penalty
            - fast_penalty
            - lane_dev_penalty
            - red_creep_penalty
            - red_run_penalty                          # confirmed red-run (harsher)
            - stop_creep_penalty                       # moving while at/past a stop
            - stop_run_penalty                          # confirmed stop-sign blow-through
            - speedlim_excess_penalty                   # exceeding posted limit
            - junction_fast_penalty                     # intersection = SLOW DOWN
            - headway_penalty * _dcarw_safety_scale    # lead too close/closing -> BRAKE (DCARW-scaled)
            - shield_penalty                            # paid the SLAM's cost -> learn to brake earlier
            - lane_keep_penalty                         # drifted to the lane edge -> learn to hold centre
            - tc_shield_penalty                         # blew a red/stop -> shield stopped you -> learn to stop solo
            - curb_penalty                              # on curb/sidewalk -> per-step (offroad_penalty is one-shot)
        )

        terminated = False
        crashed = False   # True ONLY for collision / genuine off-road — NOT goal

        # collision -> hard terminate. The penalty SCALES with impact speed: a
        # fast crash costs more than a slow one, so the policy can never farm
        # high-speed progress and then accept a cheap fixed crash (closes the
        # speed-crash loophole alongside the capped progress term above).
        if self._sensors.drain("collision") is not None:
            reward -= cfg["collision_penalty"] + cfg["k_crash_speed"] * speed_ms
            terminated = True
            crashed = True
            print(f"[crash] TERM step={self._step_count} "
                  f"speed={speed_ms:.2f} reason=collision "
                  f"nj={int(getattr(self, '_near_junction', False))} "
                  f"num_timesteps={int(self._total_env_steps)}",
                  flush=True)

        # lane invasion: only penalize/terminate when genuinely off the
        # drivable lane (centering <= 0). Crossing a lane marking while still
        # on-road (a normal lane change) is NOT a crash and incurs no penalty.
        # 2026-11-27: added `or on_curb` -- centering<=0 needs lat>=2.0m from a
        # Driving-lane center, so a genuine curb/sidewalk departure within 2m of
        # a Driving lane fired lane_invasion but did NOT terminate (only the
        # per-step curb_penalty). on_curb (wp_any.lane_type != Driving, computed
        # above) catches genuine offroad while still sparing normal lane changes
        # (which stay on a Driving lane -> on_curb=False).
        li = self._sensors.drain("lane_invasion")
        # 2026-12-19: the `or on_curb` (2026-11-27 strict offroad) is gated on
        # strict_offroad (default True for TRAINING — teaches offroad avoidance).
        # DEMO mode (view_policy) passes strict_offroad=False to restore the
        # original centering<=0 (lat>=2m) termination -> the clean 0/105 demo
        # behavior (a curb kiss at <2m doesn't terminate the demo episode).
        if li is not None and (centering <= 0.0
                               or (on_curb and self.cfg.get("strict_offroad", True))):
            reward -= cfg["offroad_penalty"]
            terminated = True
            crashed = True
            print(f"[crash] TERM step={self._step_count} "
                  f"speed={speed_ms:.2f} reason=offroad "
                  f"nj={int(getattr(self, '_near_junction', False))} "
                  f"num_timesteps={int(self._total_env_steps)}",
                  flush=True)

        # Red-light / stop-sign running is penalized ONLY via the per-step
        # red_creep/red_run + stop_creep/stop_run terms above (extended through
        # the junction by the _red_pending / _stop_pending state machines). NO
        # hard terminate / NO cliff: the 120-cliff version collapsed reward
        # 437->132 because the policy had never learned to stop and ate the
        # cliff on every red-run. The soft per-step cost + stop-bonus pulls it
        # toward stopping instead of crushing it (now harsher per user request,
        # but still per-step -> gradient signal every step -> learnable).

        # IDLE-TERMINATOR (2026-10-10): see config idle_term_steps. +k_survival
        # makes "sit still" a stable equilibrium -- the policy banks +2.0/step
        # for staying alive while stationary, and the slow_penalty can't escape
        # it (value net adapts to the sitting return -> advantage ~0; low action
        # std never samples throttle>0.3 to discover "move -> +reward"; measured
        # 91% of early-rollout steps at speed 0.00). TERMINATE stuck episodes so
        # sitting no longer survives -- the lost future survival bonus yields a
        # negative TD error that pulls the stuck-state value down -> the policy
        # avoids it. Gated OFF during legit stops (stopped_at_red /
        # stopped_at_stop) so correct waiting at lights/signs still survives.
        # No explicit penalty: the lost survival IS the signal, and adding a
        # reward magnitude here would re-enter the crash-cycle trade-off this
        # fix exists to AVOID touching.
        # 2026-10-18: only pause idle-counting for a stop sign that has NOT
        # been served yet (legit approach/dwell). Once _tc_stop_served is
        # latched, the stop is done + the car is supposed to PROCEED; if it
        # keeps sitting (BC zero-throttle bias) that's a stuck-state, NOT a
        # legit stop -- count idle so the terminator can end the episode +
        # reset to a fresh spawn. Without this, the car sat at a served stop
        # sign for 340+ steps (veto=None, stop_d=1.83, pre=[0.00,0.00]) with
        # no escape: supervisor released correctly, but the policy never
        # re-applied throttle + the idle-terminator was paused forever.
        # 2026-11-27: was `and not _tc_stop_served` -- _tc_stop_served is only set
        # inside the tc-shield block (OFF in shields-off) -> never set -> _stop_unserved
        # always True when stopped at a stop sign -> idle terminator NEVER fired ->
        # 4000-step stuck episodes. OR in _stop_stop_bonus_served (the latch set when
        # a stop is correctly performed, shields-off-visible) so once the stop is
        # served the idle terminator can fire if the car still hasn't moved.
        _stop_unserved = (stopped_at_stop
                          and not (getattr(self, "_tc_stop_served", False)
                                   or getattr(self, "_stop_stop_bonus_served", False)))
        if speed_ms < cfg.get("idle_speed_thresh", 0.3) \
                and not stopped_at_red and not _stop_unserved \
                and not stopped_near_red:
            self._idle_steps += 1
        else:
            self._idle_steps = 0
        if self._idle_steps > cfg.get("idle_term_steps", 150):
            terminated = True
            self._idle_terminated = True
            print(f"[idle] TERM step={self._step_count} "
                  f"speed={speed_ms:.2f} idle_steps={self._idle_steps} "
                  f"red={int(stopped_at_red)} stop={int(stopped_at_stop)} "
                  f"near_red={int(stopped_near_red)}",
                  flush=True)

        # DENSE per-waypoint route_advance_bonus (2026-11-27): set in _get_obs's
        # route update when _route_idx advances; consume + reset here so each
        # waypoint passed earns +8 once. Gives a turn/traversal gradient even
        # when full route_complete_bonus (50) is unreachable.
        if self._route_advance_reward > 0.0:
            reward += self._route_advance_reward
            self._route_advance_reward = 0.0

        return reward, terminated, crashed

    # ------------------------------------------------------------------ #
    # cleanup
    # ------------------------------------------------------------------ #
    def _cleanup_actors(self) -> None:
        if self._sensors is not None:
            self._sensors.destroy()
            self._sensors = None
        destroy_actors(self._traffic)
        destroy_actors(self._walkers)
        destroy_actors(self._obstacles)
        self._traffic.clear()
        self._walkers.clear()
        self._obstacles.clear()
        if self._ego is not None:
            try:
                self._ego.destroy()
            except RuntimeError:
                pass
            self._ego = None

    def close(self) -> None:
        # Order matters: restore async mode WHILE the world + actors are still
        # healthy, THEN destroy actors. Doing it the other way around triggers a
        # C++ "trying to operate on a destroyed actor" runtime_error inside
        # apply_settings that escapes Boost.Python -> std::terminate (uncatchable
        # from Python). Restoring first also stops the server from hanging on
        # ticks once our tick-driving client is gone.
        self._restore_async()
        self._cleanup_actors()
        self._world = None
        self._client = None
