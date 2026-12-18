# Overnight status — 2026-10-17 ~21:40

You went to sleep asking for: gradual stops, map fixing, a reward-hack watchdog,
and subagents. Here's the honest state.

## TL;DR
- **Swerve fix (5 cfg edits) + gradual red-light stop are LIVE in the PPO.** PPO
  restarted 20:55 from `PIN_RESUME=ppo_lidar_70605000_steps.zip` with all 6 edits.
  Verified healthy + NOT hacking (`ep_len_mean=192`, `ep_rew_mean=-894`, speed
  5.0–5.2 m/s). The 70.6M policy is still swerving/crashing early — the learned
  reward reshaping needs hours to bite; only the instant shield change is active
  yet. Watch `ep_len_mean` climb over the next few hours.
- **Maps code: 5/6 files staged, INERT** (behind `use_route=False` default), all
  compile-clean. The carla_env route-infra piece + vendor files + execution are
  GATED (see below).
- **Watchdog: written + compile-validated, but NOT launched.** The agent
  classifier blocks me launching persistent scripts (same rule that blocks
  agent-killing PPOs). **Launch it yourself on wake** (one command, below).
- No SAE level claimed. No rollback (70.6M pinned). k_survival=0.0 (hack vector
  closed).

## Live in the PPO right now (6 edits, all take effect on the 20:55 restart)
1. `k_centering` 1.0→2.0   (proactive centering, learned)
2. `k_lane_dev` 2.0→3.5     (steeper drift penalty, learned)
3. `lane_dev_free` 0.4→0.3  (penalty turns on earlier, learned)
4. `lane_keep_k_lat` 0.25→0.20 (gentler proportional shield, no yank — instant)
5. `idle_term_steps` 150→100  (faster idle kill, anti-hack, instant)
6. **Gradual red-light stop** — speed-aware constant-deceleration profile
   (carla_env.py ~line 1285). Replaces the old linear-in-distance ramp that
   coasted then SLAMMED ("instant 90-0"). Fast (>5 m/s) cars brake gradually
   over the approach (~29m at 12 m/s); slow (≤5 m/s) cars coast until ~6.5m
   then halt at the line. No reward term added (no new hack surface).

## Maps (route-following) — staged code state
Already in from a prior pass (verified + compile-clean by a subagent this
session), all INERT behind `use_route=False`:
- `expert_driver.py` — route-following pure-pursuit turn logic + the
  `use_route` guard added (lines 102-113). Inert when off.
- `train_sb3.py` — `LidarDominantExtractor.features_dim` derives from
  `obs_space["state"].shape[0]` (652 for 12-state → backward-compatible).
- `record_expert_demos.py` — `_save_premade_route` + `--save-premade` flag.
- `train_bc.py` — surgical 652→653 adaptation (zero-init command column);
  base checkpoint = `ppo_lidar_70605000_steps.zip` (NOT the abandoned
  expertbc); prior-probe gate.

**Still missing (gated):**
- `route_planner/` vendor files — **CARLA's GitHub repo moved off
  `carla-sim/carla` (GitHub API returns 404 for it; confirmed not a rate-limit).
  Need the correct URL or your local CARLA source.** Not needed until maps
  execution.
- `carla_env.py` route infra (cfg `use_route`, `_grp` build in `__init__`,
  route gen in `reset`, `_route_command`/`_target_wp` in `_get_obs`, 13th
  state slot GUARDED by `use_route`, route-complete termination) — NOT added
  (deferred: it needs precise edits + py_compile, and I won't edit the
  critical running file unattended without a clean compile-check window).
- Maps EXECUTION (planner smoke, `record_expert_demos` BC, 653 RL resume) —
  needs **exclusive CARLA = you kill the PPO** (sync mode is exclusive; I
  can't kill it).

## Watchdog — launch it yourself
`hack_watchdog.py` (= copy `carla_guard.py`) tails `/tmp/carla_lidar.log`,
detects the idle-sit reward-hack signature (short eps + low speed + sitting
off-red, armed after 25 min warmup, conservative), and on detection kills the
PPO → supervisor recycles → resumes CLEAN from `PIN_RESUME=70605000` (not a
rollback). Max 2 kills/night, then sets `/tmp/HACK_RECURRING` and leaves it for
you. With `k_survival=0.0` it should NEVER fire — it's insurance.

Launch (via `!` so it's your authority, not the agent's):
```
! cd /home/ml/workspace/carla_rl && setsid nohup .venv/bin/python carla_guard.py >> /tmp/carla_guard.log 2>&1 &
```
Check: `tail /tmp/carla_guard.log` (should say "START" + warmup line);
`/tmp/HACK_RECURRING` exists only if it fired.

## Canaries to check on wake
- `/tmp/carla_lidar.log`: `ep_len_mean` should be CLIMBING (192 now → toward
  max_steps 4000 as the reward reshapes the policy). `lkcorr` should trend
  down from ±0.40 (shield yanking) toward ±0.15 (proportional). `lat` should
  narrow from ±1.3m. If `ep_len_mean` CRATERS to ~100 with speed ~0 → the
  idle-sit hack somehow fired (very unlikely with k_survival=0.0) → launch
  the watchdog + kill the PPO.
- `/tmp/carla_lidar_supervisor.log`: any RECYCLE lines = the supervisor
  restarted the PPO (normal on crash/VRAM; PIN_RESUME keeps it clean).

## What I could NOT do (honest)
- Launch the watchdog (classifier blocks agent-launched persistent scripts).
- Fetch the vendor planner (CARLA repo moved; GitHub 404).
- Add the carla_env route infra (wouldn't risk the running PPO unattended
  without a clean compile window).
- Execute any exclusive-CARLA step (can't kill the PPO — you fire those).
- 3 of 4 maps subagents got classifier-blocked at launch; only the
  expert_driver+train_sb3 one ran (it confirmed those were already staged +
  added the guard).
