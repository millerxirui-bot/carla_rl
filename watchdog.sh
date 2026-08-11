#!/usr/bin/env bash
# Detached, session-independent watchdog for the CARLA PPO training.
#
# Survives this Claude session ending (runs via nohup). While you sleep it:
#   * appends a compact resource snapshot to /tmp/carla_watchdog.log every ~5 min
#   * PAUSE: if RAM available < 1.5 GiB OR VRAM free < 1.5 GiB, it freezes the
#     training process (SIGSTOP) so it stops consuming CPU/GPU and stops the
#     memory from growing further. It RESUMES (SIGCONT) only once both recover
#     above 3 GiB (hysteresis to avoid flapping). The process keeps its state
#     and in-progress rollout; nothing is lost.
#     NOTE: SIGSTOP freezes allocation but does not RELEASE already-allocated
#     memory. If a *third party* is eating all the RAM/VRAM, the pause protects
#     training from worsening it and holds your work for a clean resume.
#   * if the training process actually dies (not just paused):
#       - if it finished cleanly (saved ppo_carla.zip) -> log "COMPLETE" + exit
#       - otherwise (crash) -> auto-restart from the latest checkpoint, up to
#         MAX_RESTARTS times, so overnight progress isn't lost to one fault
#
# Read the log any time:  tail -f /tmp/carla_watchdog.log
# Stop it:                kill $(cat /tmp/carla_watchdog.pid 2>/dev/null)
set -u

WLOG=/tmp/carla_watchdog.log
TRAIN_LOG=/tmp/carla_train.log
CKPT_DIR=/home/ml/workspace/carla_rl/checkpoints
MAX_RESTARTS=3
RESTARTS=0
PAUSED=0
INTERVAL=60
HEARTBEAT_EVERY=5          # snapshot every Nth check (~5 min)

# pause / resume thresholds (MiB)
RAM_PAUSE=1500            VRAM_PAUSE=1500      # under -> pause
RAM_RESUME=3000           VRAM_RESUME=3000     # above (both) -> resume

cd /home/ml/workspace/carla_rl || exit 1
ts() { date '+%Y-%m-%d %H:%M:%S'; }

latest_ckpt() {
  local f
  f=$(ls -1 "$CKPT_DIR"/ppo_carla_*_steps.zip 2>/dev/null | sort -V | tail -1)
  echo "${f:-/home/ml/workspace/carla_rl/ppo_carla.zip}"
}
training_alive() { pgrep -f 'train_sb3.py' >/dev/null 2>&1; }
training_done()  { grep -q 'saved ppo_carla.zip' "$TRAIN_LOG" 2>/dev/null; }
tpid()           { pgrep -f train_sb3.py | head -1; }

read_res() {
  # sets globals: AVAIL VUSED VTOT VFREE LOAD
  AVAIL=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo 2>/dev/null)
  local vgpu
  vgpu=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  VUSED=$(echo "$vgpu" | cut -d, -f1 | tr -d ' ')
  VTOT=$( echo "$vgpu" | cut -d, -f2 | tr -d ' ')
  VFREE=$(( ${VTOT:-0} - ${VUSED:-0} ))
  LOAD=$(awk '{print $1"/"$2"/"$3}' /proc/loadavg 2>/dev/null)
}
snapshot() {
  local trss
  trss=$(awk '/VmRSS/{print int($2/1024)}' /proc/$(tpid)/status 2>/dev/null)
  echo "ram_avail=${AVAIL}MiB vram=${VUSED}/${VTOT}MiB(free=${VFREE}) load=${LOAD} trainRSS=${trss}MiB ckpt=$(basename "$(latest_ckpt)" 2>/dev/null)"
}

pause_training() {
  local p; p=$(tpid)
  [ -z "$p" ] && return
  kill -STOP "$p" 2>/dev/null
  PAUSED=1
  echo "[$(ts)] PAUSED training (pid=$p) — reason: $1 | $(snapshot)" >> "$WLOG"
}
resume_training() {
  local p; p=$(tpid)
  [ -z "$p" ] && return
  kill -CONT "$p" 2>/dev/null
  PAUSED=0
  echo "[$(ts)] RESUMED training (pid=$p) — resources recovered | $(snapshot)" >> "$WLOG"
}

echo "[$(ts)] watchdog STARTED (pid=$$) max_restarts=$MAX_RESTARTS interval=${INTERVAL}s" >> "$WLOG"
echo "[$(ts)] thresholds: pause if ram_avail<${RAM_PAUSE}MiB OR vram_free<${VRAM_PAUSE}MiB; resume when both > ${RAM_RESUME}/${VRAM_RESUME}MiB" >> "$WLOG"
echo "$$" > /tmp/carla_watchdog.pid

i=0
while true; do
  i=$((i+1))
  if training_alive; then
    read_res
    breach=0; reason=""
    if [ "${AVAIL:-9999}" -lt "$RAM_PAUSE" ];  then breach=1; reason="RAM_LOW(avail=${AVAIL}MiB)"; fi
    if [ "${VFREE:-9999}" -lt "$VRAM_PAUSE" ]; then breach=1; reason="$reason VRAM_LOW(free=${VFREE}MiB)"; fi

    if [ "$breach" -eq 1 ]; then
      if [ "$PAUSED" -eq 0 ]; then pause_training "$reason"; fi
      # still log a heartbeat while paused so you can see state when you wake
      if [ $((i % HEARTBEAT_EVERY)) -eq 0 ]; then
        echo "[$(ts)] RESMAP PAUSED | $(snapshot)" >> "$WLOG"
      fi
    else
      if [ "$PAUSED" -eq 1 ] && [ "${AVAIL:-0}" -ge "$RAM_RESUME" ] && [ "${VFREE:-0}" -ge "$VRAM_RESUME" ]; then
        resume_training
      fi
      if [ $((i % HEARTBEAT_EVERY)) -eq 0 ]; then
        echo "[$(ts)] RESMAP ok | $(snapshot)" >> "$WLOG"
      fi
    fi
    # kernel OOM check
    if dmesg 2>/dev/null | tail -40 | grep -qiE 'out of memory|oom-killer|killed process'; then
      echo "[$(ts)] ALERT kernel OOM-killer activity | $(snapshot)" >> "$WLOG"
    fi
  else
    # training process not running
    if [ "$PAUSED" -eq 1 ]; then
      # shouldn't happen: SIGSTOP'd procs are still "alive"; treat as gone
      PAUSED=0
    fi
    if training_done; then
      echo "[$(ts)] TRAINING COMPLETE (saved ppo_carla.zip). Watchdog exiting." >> "$WLOG"
      exit 0
    fi
    echo "[$(ts)] TRAINING CRASH DETECTED (restart #$((RESTARTS+1))/$MAX_RESTARTS). Last 20 log lines:" >> "$WLOG"
    tail -20 "$TRAIN_LOG" 2>/dev/null >> "$WLOG"
    if [ "$RESTARTS" -ge "$MAX_RESTARTS" ]; then
      echo "[$(ts)] GIVING UP — reached MAX_RESTARTS=$MAX_RESTARTS. Not restarting." >> "$WLOG"
      exit 1
    fi
    RESTARTS=$((RESTARTS+1))
    CKPT=$(latest_ckpt)
    echo "[$(ts)] restarting from $CKPT ..." >> "$WLOG"
    cp -f "$TRAIN_LOG" "${TRAIN_LOG}.crash.$RESTARTS" 2>/dev/null || true
    PYTHONUNBUFFERED=1 nohup /home/ml/workspace/carla_rl/.venv/bin/python \
      /home/ml/workspace/carla_rl/train_sb3.py --timesteps 10000000 \
      --resume "$CKPT" > "$TRAIN_LOG" 2>&1 &
    echo "[$(ts)] relaunched train pid=$!" >> "$WLOG"
    sleep 30
  fi
  sleep "$INTERVAL"
done
