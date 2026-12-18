#!/usr/bin/env bash
# Self-healing supervisor for the CARLA LIDAR 10M PPO run.
#
# CARLA 0.9.16 sync mode (world.tick()) freezes the server after ~14-18k steps
# of uptime -- a known degradation with NO in-process timeout (world.tick blocks
# forever on a futex). Rather than rewrite the env to async mode (risky obs
# dynamics change), this supervisor treats the freeze as an infra fault: on
# stall or PID death it kills PPO, restarts the carla-server container, waits
# for ready, finds the latest checkpoints_lidar/ppo_lidar_*.zip, and relaunches
# PPO with --resume. Checkpoints land every 5000 steps (train_sb3.py), so each
# recycle loses <= ~7 min of progress. A rapid-restart cap bails out if the box
# itself is wedged (5 recycles within 10 min -> exit, so a human is paged).
#
# Detached via `setsid nohup supervise_lidar.sh &` so it survives session cycles.
# Audit trail: /tmp/carla_lidar_supervisor.log . Current PPO stdout: /tmp/carla_lidar.log .
set -u

cd /home/ml/workspace/carla_rl || exit 1
# Pin the -maps image so a RECYCLE recreates the carla-server WITH the Town12
# Large Map baked in. run_server.sh defaults to the BASE carla-xvfb:0.9.16
# (no Large Maps) -- a recycle under that image would lose Town12 and PPO's
# env.reset() would fail to load the map. This env var makes run_server.sh
# use carla-xvfb:0.9.16-maps instead. Only set if not already overridden.
export CARLA_RUN_IMAGE="${CARLA_RUN_IMAGE:-carla-xvfb:0.9.16-maps}"
PY=/home/ml/workspace/carla_rl/.venv/bin/python
CKDIR=/home/ml/workspace/carla_rl/checkpoints_lidar_dominant
PPO_LOG=/tmp/carla_lidar.log
SUP_LOG=/tmp/carla_lidar_supervisor.log
# 2026-10-23: 600->1200. With cur_iter's checkpoint fallback, the progress
# granularity is a CheckpointCallback save every 5000 env steps. Town01+20veh
# runs ~100-150 ms/step -> 5000 steps = 500-750 s BETWEEN checkpoints. The old
# 600 s threshold could trip BETWEEN checkpoints on a slow (leak-degrading)
# cycle -> false STALLED recycle while the PPO was still healthy. 1200 s gives
# checkpoint granularity + long driving episodes (a 3880-step good episode is
# ~6-10 min) comfortable headroom, and still catches the CARLA leak (saturates
# ~30 min) well before full step-time collapse so the recycle clears it.
# 2026-10-25: 1200->2400. DEMO-AS-TRAINING on Town10HD-dense (20/10/8, frame_skip=1)
# has SLOWER rollouts than Town01: stuck-at-red (tc hold, denylist clears @375
# steps ~= 56s), frequent crash-resets on bad spawns, + 150ms dense ticks -> a
# rollout is ~10-15 min, and the first checkpoint (save_freq=2000 ~= 1 rollout)
# lands at ~10-15 min. 1200s (20min) was false-tripping on the SLOW-but-healthy
# first rollout before any total_timesteps/checkpoint landed (the 08:03 STALLED
# recycle). save_freq 5000->2000 (train_sb3.py) is the PRIMARY fix (checkpoint
# lands < 20min -> cur_iter catches it -> no false stall); 2400s is margin for a
# genuinely slow rollout. Still catches the CARLA leak (saturates ~30min ->
# steps freeze -> stall trips by ~40min, recycle clears it).
STALL_THRESHOLD=2400     # s with no new checkpoint/iteration AFTER first seen -> recycle
FIRST_ITER_GRACE=3600     # max s to wait for the first iteration after (re)launch
                           # BUMPED 1800->3600 2026-10-23: with coco_perception OFF
                           # (train_sb3 coco_perception=False) step time drops
                           # ~660 ms -> ~100 ms, but Town01+20veh still ~100-150 ms/tick
                           # and frame_skip=4 -> 4096 steps = 16384 ticks -> ~27-40 min
                           # per rollout. 1800s (30 min) was tripping before the first
                           # rollout completed (the cold-start stall-loop of 2026-10-23:
                           # every episode idle-TERM'd @105 -> no rollout; fixed by the
                           # LOG_STD_MAX -2.5->-1.0 throttle/brake exploration bump).
                           # 3600s gives the first rollout comfortable margin to land.
                           # Pre-2026-10-18 history: was 900, bumped to 1800 for the
                           # routecbc BC idle-stall bias. k_survival=0.0 (no idle-farm);
                           # k_idle slow-penalty gives RL a clean gradient to re-learn
                           # throttle-from-standstill; the stall rate should
                           # fall as RL trains, speeding rollouts back up. 1800s cushions
                           # the slow first rollouts without masking a real stall.
POLL=30                   # s between checks
RAPID_WINDOW=600          # if >= RAPID_MAX recycles happen within this many s -> bail
RAPID_MAX=5
# Fresh run: LidarDominantExtractor (features_dim 652 = 512 lidar + 128 rgb + 12 state,
# lidar ~79% of the budget). A DIFFERENT architecture from the prior checkpoints_lidar_signs/
# (CombinedExtractor, 524-dim) AND checkpoints_lidar/ (Town01, 8-dim state) -> NOT loadable,
# so this run starts fresh on Town03 with traffic (20 vehicles) + static pedestrians (10
# walkers, no AI controller -- controller.ai.walker segfaults on Town03's broken navmesh)
# + 8 random static roadwork/debris obstacles scattered on lanes (cones/barriers/debris
# -- trains the agent to read & steer around unexpected lane obstructions from the lidar)
# + 46 traffic signs + 38 lights. signs+lights read via the 12-dim state; RGB is a thin
# corroborating visual channel (the lidar BEV is the MAIN driving backbone).
# lr 3e-5 + vf_coef 1.0 for a REWARD-SHIFT RESUME: the run reached 795k steps
# under the old reward (k_red_creep 1.5, no sign/speedlim penalties); the env
# now has harsher red punishment + stop-sign + speed-limit obedience (user
# 2026-08-19). The value function must RE-FIT the new reward shape -- at the
# fresh-train lr=3e-4 that spikes value_loss / collapses EV (the post-peak
# trap). Drop lr 10x -> 3e-5 (fine-tune) and raise vf_coef 0.5->1.0 so the
# value net can fit the new sparse sign/stop signal -> EV stays meaningful ->
# advantages stay informative -> the new obedience is learned without
# forgetting how to drive. n_epochs 10->15 to help the value net converge per
# update on the sparse sign signal.
# 2026-10-24 DEMO-AS-TRAINING (user: "literally the demo but TURNED INTO A
# TRAINING NOTHING TOUCHED BUT JUST TRAINING"): run train_sb3 with the EXACT
# demo config that drove well (view_policy + routecbc on Town10HD, 20/10/8,
# use-route) + --demo-assist. --demo-assist flips the env to view_policy's
# setup (safety_supervisor ON + every env shield ON by default + coco off)
# AND wraps it with DemoAssistActionWrapper -- the verbatim port of
# view_policy's launch-crutch + crash-safe cruise (view_policy.py:408-466)
# applied between policy.sample and env.step. The crutch masks the BC
# brake-stall (floors throttle / zeros brake at low speed) = exactly what
# 2026-11-20: SHIELDS-OFF TRAINING (no --demo-assist -> train_sb3 else branch).
# The durable episode log (2026-11-18) proved --demo-assist had a FLAT 86.5%
# crash rate over 21h -- the shields mutate the action between sample + wheels
# -> executed != sampled -> decoupled gradients -> the policy NEVER learned
# crash avoidance (crash rate 88%->84%, flat). Shields-off: safety_supervisor
# + route-follow/obstacle-avoid/lane-keep/tc/emergency-slam + all steer caps
# OFF, steer_rate=2.0/steer_smooth=1.0 (rate-limit + IIR off) -> the policy's
# sampled action reaches the wheels VERBATIM -> honest gradients -> it can
# actually learn. frame_skip=1 (NOT the else-branch default 4) to avoid the
# stall-recycle that originally drove the --demo-assist switch.
# Traffic REDUCED 20->8 / 10->5 / 8->6 (curriculum-ish): the policy has NEVER
# driven solo (shields always did lane-keep/avoid/turns), so eased density
# gives it a chance to re-learn basic driving before full cross-traffic.
LAUNCH_ARGS=(--timesteps 15000000 --no-stop --ckpt-dir "$CKDIR" --ckpt-prefix ppo_lidar
             --map Town10HD --num-vehicles 8 --num-walkers 5 --num-obstacles 6
             # 2026-11-27 fine-tune: lr 3e-5->5e-5 (faster mean shift toward turns;
             # policy is stuck at 87% crash, not a peak to preserve), n_epochs 15->10
             # (SB3 default; 15 risks overfitting on an 87%-crash rollout).
             --lr 5e-5 --vf-coef 1.0 --n-epochs 10 --use-route)

# --- VRAM fail-safe: yield the GPU to co-resident workloads when VRAM is scarce.
# Each poll, query free GPU VRAM. Below VRAM_PAUSE_MIB, kill PPO + stop the
# carla-server container (freeing ~6 GB) so a co-resident workload (e.g. a 32B
# LLM) doesn't OOM. Stay paused until free VRAM recovers above VRAM_RESUME_MIB.
# The hysteresis is deliberately HIGH (>= CARLA's own footprint) so CARLA only
# comes back when there's room for it AND the other workload -> no flapping.
# Each pause loses <= one checkpoint interval (~5000 steps / ~9 min); PPO
# resumes from PIN_RESUME (no rollback). nvidia-smi unavailable => fail-open
# (keep training rather than kill on a transient driver/query hiccup).
VRAM_PAUSE_MIB=${VRAM_PAUSE_MIB:-500}
VRAM_RESUME_MIB=${VRAM_RESUME_MIB:-8000}
VRAM_PAUSED=0

log() { local ts; ts=$(date '+%F %T'); printf '[%s] %s\n' "$ts" "$*" | tee -a "$SUP_LOG"; }

latest_ckpt() {
  # Pin override: if PIN_RESUME exists, resume from the checkpoint path it
  # names -- a race-free way to force a SPECIFIC checkpoint, used to revert
  # past a broken-era policy that keeps saving checkpoints while the dying PPO
  # is still alive (those new saves would otherwise become "newest" and the
  # supervisor would re-pick the broken policy). Delete the pin file to resume
  # newest-progress again. NOTE: leaving the pin parked on an OLD checkpoint
  # (e.g. routecbc 61M) makes every recycle reset the step counter to that
  # checkpoint and throw away the run's progress -> a 61M<->61.8M sawtooth
  # with zero net accumulation (verified 2026-10-26: 118 PID_GONE recycles, all
  # resuming from routecbc, max checkpoint on disk only 61.8M). To accumulate
  # toward 200M the pin must be DELETED (or updated to the current head) so the
  # highest-step fallback below fires. This aligns with the no-rollback rule
  # ([[carla-no-rollback-policy-rule]]): highest-step = "current", never older.
  if [ -f "$CKDIR/PIN_RESUME" ]; then
    local p; p=$(cat "$CKDIR/PIN_RESUME" 2>/dev/null)
    if [ -n "$p" ] && [ -f "$p" ]; then echo "$p"; return; fi
    log "PIN_RESUME set but missing/unreadable ($p); falling back to highest-step"
  fi
  # Highest-STEP ppo_lidar_*_steps.zip, NOT newest-mtime. When PPO dies
  # mid-run the last save is both newest-mtime and highest-step, so usually
  # equivalent -- but a broken-era run that OVERWRITES old checkpoint names
  # would make newest-mtime point backward. Highest-step is no-rollback-safe:
  # always resumes from the furthest-progress checkpoint on disk.
  local f step best_f="" best_step=0
  for f in "$CKDIR"/ppo_lidar_*_steps.zip; do
    [ -f "$f" ] || continue
    step=$(echo "$f" | grep -oE 'ppo_lidar_[0-9]+_steps' | grep -oE '[0-9]+' | head -1)
    [ -n "$step" ] || continue
    if [ "$step" -gt "$best_step" ] 2>/dev/null; then best_step=$step; best_f="$f"; fi
  done
  echo "$best_f"
}

cur_iter() {
  # Progress signal. PRIMARY: SB3's "total_timesteps | N" log line (precise,
  # lands every rollout). FALLBACK: the newest CheckpointCallback save on disk
  # (ppo_lidar_<N>_steps.zip, every 5000 env steps). The fallback is essential:
  # SB3's HumanOutputFormat writes the iteration table to stdout, which is
  # BLOCK-BUFFERED under nohup -> the table can sit in the stdout buffer for the
  # entire run and never reach $PPO_LOG (verified 2026-10-23: 21 min in, 7
  # rollouts + 7 gradient updates DONE -- checkpoints 61005000/61010000/61015000
  # advancing cleanly -- yet grep found ZERO "total_timesteps |" lines). Without
  # the fallback the supervisor sees ci=0 -> first_seen never sets -> a false
  # NO_FIRST_ITER recycle at the grace deadline, which resumes from PIN_RESUME
  # (routecbc 61.0M) and throws away every cycle's progress -> the run learns
  # within a cycle but never accumulates across cycles. The checkpoint step
  # number is just a file ID for "did a new save appear" (it can even decrement
  # across a recycle that re-resumes from 61.0M); the != comparison catches any
  # new file as progress. Buffers can't hide files on disk.
  local n
  n=$(grep -oE 'total_timesteps[[:space:]]*\|[[:space:]]*[0-9]+' "$PPO_LOG" 2>/dev/null \
        | tail -1 | grep -oE '[0-9]+' | head -1)
  if [ -z "$n" ] || [ "$n" -eq 0 ] 2>/dev/null; then
    n=$(ls -t "$CKDIR"/ppo_lidar_*_steps.zip 2>/dev/null | head -1 \
          | grep -oE 'ppo_lidar_[0-9]+_steps' | grep -oE '[0-9]+' | head -1)
  fi
  echo "${n:-0}"
}

server_ready() {
  "$PY" - <<'PY' 2>/dev/null
import carla, sys
try:
    c = carla.Client("localhost", 2000); c.set_timeout(5.0); c.get_world().tick()
    print("READY")
except Exception:
    sys.exit(1)
PY
}

launch_ppo() {
  local ck resume_arg=()
  ck=$(latest_ckpt)
  if [ -n "$ck" ]; then resume_arg=(--resume "$ck"); fi
  log "launching PPO (resume=${ck:-<fresh>})"
  # no setsid shim: the supervisor is already detached, so this python child
  # inherits the session and survives session cycles. $! is the REAL python pid
  # (setsid+pgrep grabbed the transient spawner bash, which exits -> false
  # PID_GONE -> thrash). nohup so the child ignores SIGHUP.
  # PYTHONUNBUFFERED=1: SB3's HumanOutputFormat writes the per-rollout
  # iteration table to stdout, which nohup makes BLOCK-buffered (not a TTY) ->
  # the table can sit in the buffer for the whole run and never reach the log
  # (verified 2026-10-23). Unbuffered stdout flushes it per-line so the
  # total_timesteps log line lands -> the primary cur_iter path works -> AND a
  # human can actually watch ep_len_mean / ep_reward_mean trend (the real
  # "is it learning" signal) in $PPO_LOG. Belt-and-suspenders to the
  # checkpoint-based cur_iter fallback.
  PYTHONUNBUFFERED=1 nohup "$PY" train_sb3.py "${LAUNCH_ARGS[@]}" "${resume_arg[@]}" \
      > "$PPO_LOG" 2>&1 < /dev/null &
  PPO_PID=$!
  sleep 3
  if ! kill -0 "$PPO_PID" 2>/dev/null; then
    log "ERROR: PPO pid=$PPO_PID died immediately -- see $PPO_LOG"
  else
    log "PPO pid=$PPO_PID (alive)"
  fi
}

# Keep ppo_lidar_routecbc.zip (the no-rollback PIN_RESUME anchor -- NEVER
# touched) + the KEEP_NEW newest step-checkpoints; delete every other
# step-checkpoint. Runs at recycle so the dir stays lean across a long
# 200M-step run (527 stale files / 17.4 GB had accumulated by 2026-10-25;
# save_freq=2000 writes ~35 MB every ~2 min ~= 1 GB/hr otherwise). Safe at
# recycle time: the old PPO is dead (killed above) so no active writes; the
# new PPO launches AFTER. Exact-path match (grep -Fxv) so checkpoint numbers
# never substring-collide (61000000 vs 610000000).
KEEP_NEW=12
prune_ckpt() {
  local tmp n_keep n_del f
  tmp=$(mktemp)
  ls -t "$CKDIR"/ppo_lidar_*_steps.zip 2>/dev/null | head -n "$KEEP_NEW" > "$tmp"
  n_keep=$(wc -l < "$tmp" | tr -d ' ')
  if [ "$n_keep" -eq 0 ]; then rm -f "$tmp"; return 0; fi
  n_del=0
  while IFS= read -r f; do
    [ -f "$f" ] || continue
    if ! grep -Fxq "$f" "$tmp"; then
      rm -f "$f"; n_del=$((n_del+1))
    fi
  done < <(ls "$CKDIR"/ppo_lidar_*_steps.zip 2>/dev/null)
  rm -f "$tmp"
  log "PRUNE: kept routecbc + $n_keep newest step-ckpts, deleted $n_del stale ($(du -sh "$CKDIR" 2>/dev/null | awk '{print $1}'))"
}

recycle() {
  log "RECYCLE: killing pid=${PPO_PID:-?}"
  # SIGINT first so train_sb3's KeyboardInterrupt/SystemExit handler runs
  # env.close() and destroys every actor/sensor server-side (prevents the
  # stranded-actor RAM leak that caused the 6.4d->0.5h OOM collapse). Then
  # SIGTERM (train_sb3 now converts it to SystemExit -> also closes), then
  # SIGKILL only as an uncatchable last resort.
  if [ -n "${PPO_PID:-}" ]; then
    kill -INT "$PPO_PID" 2>/dev/null || true
    sleep 8
    kill -TERM "$PPO_PID" 2>/dev/null || true
    sleep 2
    kill -9 "$PPO_PID" 2>/dev/null || true
  fi
  pkill -9 -f "train_sb3.py.*ppo_lidar" 2>/dev/null || true
  prune_ckpt   # 2026-10-25: keep routecbc + newest 12, evict stale accumulation
  # Recreate the container (not `docker restart`) so the 8 GiB /dev/shm tmpfs,
  # the writable layer, and the docker JSON log are wiped each cycle. Residual
  # accumulation across restart-only cycles is what eroded headroom and caused
  # the cadence collapse. run_server.sh does `docker rm -f` + fresh `docker run`
  # (now with --memory=24g + --restart=unless-stopped + -quality=Low).
  log "RECYCLE: recreate carla-server container"
  bash "$PWD/run_server.sh" >/dev/null 2>&1 || log "WARN: run_server.sh returned nonzero (will still poll)"
  local i=0
  until server_ready | grep -q READY; do
    i=$((i+1)); sleep 2
    [ "$i" -gt 60 ] && { log "ERROR: carla-server not ready after 120s -- bailing"; exit 2; }
  done
  log "carla-server READY after $((i*2))s"
  launch_ppo
  RESTART_TS+=("$(date +%s)")
}

vram_free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]'
}

# Yield the GPU: kill PPO + STOP (not recreate) the carla container so its
# ~6 GB VRAM is released to co-resident workloads. Does NOT append to
# RESTART_TS (a VRAM yield is not a health recycle -> must not trip the
# rapid-restart bail-out). PPO resumes later from PIN_RESUME (no rollback).
vram_pause() {
  local vf; vf=$(vram_free_mib)
  log "VRAM LOW: ${vf:-?} MiB free < ${VRAM_PAUSE_MIB} -- pausing CARLA stack to yield GPU"
  if [ -n "${PPO_PID:-}" ]; then
    kill -INT "$PPO_PID" 2>/dev/null || true; sleep 8
    kill -TERM "$PPO_PID" 2>/dev/null || true; sleep 2
    kill -9 "$PPO_PID" 2>/dev/null || true
  fi
  pkill -9 -f "train_sb3.py.*ppo_lidar" 2>/dev/null || true
  docker stop carla-server >/dev/null 2>&1 || log "WARN: docker stop carla-server failed"
  PPO_PID=""
  VRAM_PAUSED=1
  log "VRAM PAUSED -- carla-server stopped + PPO killed; resumes when free >= ${VRAM_RESUME_MIB} MiB"
}

# Reclaim the GPU: recreate the carla container + relaunch PPO from PIN_RESUME.
# Only called once free VRAM is back above VRAM_RESUME_MIB (hysteresis).
vram_resume() {
  local vf i; vf=$(vram_free_mib)
  log "VRAM OK: ${vf:-?} MiB free >= ${VRAM_RESUME_MIB} -- resuming CARLA stack"
  log "VRAM-RESUME: recreate carla-server container"
  bash "$PWD/run_server.sh" >/dev/null 2>&1 || log "WARN: run_server.sh returned nonzero (will still poll)"
  i=0
  until server_ready | grep -q READY; do
    i=$((i+1)); sleep 2
    [ "$i" -gt 60 ] && { log "ERROR: carla-server not ready after 120s -- staying paused"; VRAM_PAUSED=1; return 1; }
  done
  log "carla-server READY after $((i*2))s"
  launch_ppo
  VRAM_PAUSED=0
  launched_at=$(date +%s); first_seen=0; last_iter=""; stall=0
}

# --- main loop -------------------------------------------------------------- #
log "=== supervisor start ==="
launch_ppo
RESTART_TS=()
launched_at=$(date +%s); first_seen=0; last_iter=""; stall=0

while true; do
  sleep "$POLL"
  # rapid-restart bail-out
  now=$(date +%s)
  # --- VRAM fail-safe (checked FIRST, before death/stall, so a low-VRAM
  # condition pauses cleanly instead of being misread as a stall/death recycle;
  # non-numeric/empty free-VRAM => fail-open) ---
  vf=$(vram_free_mib)
  if [[ "$vf" =~ ^[0-9]+$ ]]; then
    if [ "$VRAM_PAUSED" -eq 0 ] && [ "$vf" -lt "$VRAM_PAUSE_MIB" ]; then
      vram_pause; continue
    elif [ "$VRAM_PAUSED" -eq 1 ] && [ "$vf" -ge "$VRAM_RESUME_MIB" ]; then
      vram_resume; continue
    elif [ "$VRAM_PAUSED" -eq 1 ]; then
      log "VRAM paused: ${vf} MiB free (resume when >= ${VRAM_RESUME_MIB})"
      continue
    fi
  fi
  # 2026-11-27: disk pre-check (prune otherwise only runs at recycle -> between
  # recycles ~35MB/min accumulates -> a long healthy run could fill the disk ->
  # ENOSPC mid-checkpoint-write -> corrupt ckpt -> crash loop). If free disk <
  # DISK_MIN_GB, prune now (keeps routecbc + 12 newest) without a full recycle.
  _df_free=$(df -BG --output=avail "$CKDIR" 2>/dev/null | tail -1 | tr -dc '0-9')
  if [ -n "$_df_free" ] && [ "$_df_free" -lt "${DISK_MIN_GB:-10}" ]; then
    log "DISK low: ${_df_free}G free < ${DISK_MIN_GB:-10}G -> mid-poll prune"
    prune_ckpt
  fi
  recent=0
  # 2026-11-27: trim RESTART_TS to entries within RAPID_WINDOW (was unbounded --
  # O(N) poll growing over a months-long run). Rebuild the array each poll.
  _kept=()
  for t in "${RESTART_TS[@]:-}"; do
    [ -n "$t" ] && [ "$((now - t))" -lt "$RAPID_WINDOW" ] && _kept+=("$t") && recent=$((recent+1))
  done
  RESTART_TS=("${_kept[@]:-}")
  if [ "$recent" -ge "$RAPID_MAX" ]; then
    log "BAIL: $recent recycles within ${RAPID_WINDOW}s -- box may be wedged. PPO_PID=$PPO_PID. Exiting so a human can intervene."
    exit 3
  fi
  # process death
  if [ -z "${PPO_PID:-}" ] || ! kill -0 "$PPO_PID" 2>/dev/null; then
    log "PID_GONE: $PPO_PID"
    recycle
    launched_at=$(date +%s); first_seen=0; last_iter=""; stall=0
    continue
  fi
  ci=$(cur_iter); ci=${ci:-0}
  if [ "$first_seen" -eq 0 ]; then
    # waiting for the first iteration to print since (re)launch
    if [ "$ci" -gt 0 ]; then
      first_seen=1; last_iter="$ci"; stall=0
      log "FIRST_ITER: $ci steps -- run progressing"
    else
      age=$(( now - launched_at ))
      if [ "$age" -ge "$FIRST_ITER_GRACE" ]; then
        log "NO_FIRST_ITER after ${age}s -- recycle"
        recycle
        launched_at=$(date +%s); first_seen=0; last_iter=""; stall=0
      fi
    fi
    continue
  fi
  # steady-state stall watch
  if [ "$ci" != "$last_iter" ]; then
    if [ "$stall" -ge "$STALL_THRESHOLD" ]; then log "RESUMED: $ci after ${stall}s stall."; fi
    stall=0; last_iter="$ci"
  else
    stall=$((stall + POLL))
    if [ "$stall" -ge "$STALL_THRESHOLD" ]; then
      st=$(ps -o stat=,wchan=,pcpu= -p "$PPO_PID" 2>/dev/null || echo GONE)
      log "STALLED ${stall}s last=$ci proc=$st -- recycle"
      recycle
      launched_at=$(date +%s); first_seen=0; last_iter=""; stall=0
    fi
  fi
done
