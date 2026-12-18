#!/usr/bin/env bash
# Restart training fresh with the strict exploit-proof reward.
# Run as: bash restart_strict.sh
# (Lives in a file so pkill -f patterns don't match this script's own shell —
#  that self-kill was the "exit 144" bug when the same logic was inlined.)
set -u
cd /home/ml/workspace/carla_rl || exit 1

echo "=== killing old run + watchdog ==="
pkill -f watchdog.sh 2>/dev/null
sleep 1
pkill -f train_sb3.py 2>/dev/null
sleep 2
if pgrep -f train_sb3.py >/dev/null; then
  echo "still alive -> SIGKILL"
  pkill -9 -f train_sb3.py
  sleep 1
else
  echo "train stopped clean"
fi
: > /tmp/carla_train.log

echo "=== relaunch fresh RUN-4 (full fix: std=-1.0/0.37, crash=80+12*speed, curriculum 0 traffic) ==="
PYTHONUNBUFFERED=1 nohup ./.venv/bin/python train_sb3.py --timesteps 10000000 --num-vehicles 0 --num-walkers 0 > /tmp/carla_train.log 2>&1 &
echo "train pid=$!"
nohup ./watchdog.sh >/dev/null 2>&1 &
echo "watchdog pid=$!"
sleep 30

echo "=== verify ==="
pgrep -f train_sb3.py >/dev/null && echo "TRAIN RUNNING (pid $(pgrep -f train_sb3.py | head -1))" || echo "TRAIN DEAD"
pgrep -f watchdog.sh >/dev/null && echo "WATCHDOG RUNNING" || echo "WATCHDOG DEAD"
tail -n 15 /tmp/carla_train.log
curl -s -o /dev/null -w ':8099 %{http_code}\n' --max-time 5 http://localhost:8099/ 2>/dev/null || echo "no :8099 yet"
