#!/usr/bin/env bash
# Self-healing supervisor for view_policy (:8099) -- the inference/demo feed.
#
# view_policy kept dying SILENTLY at episode reset (no traceback, carla-server
# healthy, RAM/VRAM ample -> a C-level segfault/race in the CARLA actor-spawn
# path, NOT OOM). Rather than hand-restart each time, this supervisor polls the
# view_policy python pid and recreates it (via restart_vp.sh, which does the
# pkill + fresh setsid/nohup launch + curl health check) whenever it dies. The
# feed stays up across silent crashes.
#
# Detached via `setsid nohup ./view_policy_supervisor.sh >> /tmp/vp_sup.log 2>&1 &`
# (user fires it -- the agent can't launch persistent scripts). Audit trail:
# /tmp/vp_sup.log . view_policy stdout: /tmp/view_policy_town10.log .
#
# NOT for train_sb3/PPO -- that has its own supervisor (supervise_lidar.sh).
# This only watches the demo/inference process on :8099.
set -u
cd /home/ml/workspace/carla_rl || exit 1
POLL=30                  # s between liveness checks
RAPID_WINDOW=600         # >= RAPID_MAX recreations within this many s -> bail
RAPID_MAX=8
RESTART_TS=()

log() { local ts; ts=$(date '+%F %T'); printf '[%s] %s\n' "$ts" "$*" | tee -a /tmp/vp_sup.log; }

# Is the view_policy python alive? (match the actual python child, not this
# supervisor or a transient bash wrapper.)
vp_alive() {
  pgrep -f 'python view_policy.py --model' >/dev/null 2>&1
}

vp_pid() {
  pgrep -f 'python view_policy.py --model' | head -1
}

# Is :8099 actually serving? (process alive but web thread hung = also dead
# from the user's POV -> treat as needing a recreate.)
vp_serving() {
  curl -s -m 4 http://localhost:8099/ego >/dev/null 2>&1
}

recreate() {
  log "view_policy dead (pid=$(vp_pid || echo none)) -- recreating via restart_vp.sh"
  bash "$PWD/restart_vp.sh" >> /tmp/vp_sup.log 2>&1
  RESTART_TS+=("$(date +%s)")
}

log "=== view_policy supervisor start ==="
# Ensure it's up at least once at launch.
if ! vp_alive; then
  log "view_policy not running at supervisor start -- initial recreate"
  recreate
fi

while true; do
  sleep "$POLL"
  # rapid-restart bail-out (a crashloop burning the box -> stop + page a human)
  now=$(date +%s)
  recent=0
  for t in "${RESTART_TS[@]:-}"; do [ -n "$t" ] && [ "$((now - t))" -lt "$RAPID_WINDOW" ] && recent=$((recent+1)); done
  if [ "$recent" -ge "$RAPID_MAX" ]; then
    log "BAIL: $recent recreations within ${RAPID_WINDOW}s -- possible crashloop. Stopping so a human can investigate. (view_policy left in its current state.)"
    exit 3
  fi
  # RACE GUARD (2026-10-21): don't recreate while a manual restart_vp.sh is
  # already running -- it spends ~35 s on the model load with the port NOT
  # serving, which the vp_serving() check would misread as death -> the
  # supervisor would launch a SECOND view_policy -> two CARLA sync clients
  # fighting over world.tick() -> broken feed. Skip this poll if a restart is
  # in flight; the next poll sees the freshly-loaded process serving.
  if pgrep -f 'restart_vp\.sh' >/dev/null 2>&1; then
    continue
  fi
  # liveness: process dead OR port not serving -> recreate
  if ! vp_alive || ! vp_serving; then
    recreate
    continue
  fi
done
