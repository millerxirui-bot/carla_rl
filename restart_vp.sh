#!/usr/bin/env bash
# Restart ONLY view_policy (:8099) to pick up the force-reset-on-set-route behavior.
# route_map (:8097) keeps running -- its /ego proxy + marker are already live.
set -u
cd /home/ml/workspace/carla_rl

echo "== stopping view_policy (:8099) =="
pkill -f "view_policy.py --model" 2>/dev/null
sleep 3

echo "== starting view_policy (:8099, Town10HD, --use-route, 30 veh / 30 ped / 15 obs) =="
# Town10HD = CARLA's small DENSE urban map (narrow one-way streets, tight
# junctions, town-sized ~like Town03 but far harder geometry). Counts:
# 30 veh / 30 walker / 15 obstacle. RESTORED 23 -> 30 (2026-10-21): the user
# wanted more traffic for the L4 demo ("too little cars"). 23 was stable
# (never crashed) but sparse. 30 was the original density that occasionally
# died silently at episode reset (no traceback, GPU+RAM ample -> NOT OOM;
# likely a CARLA actor-spawn segfault/race). So 30 is restored WITH the
# view_policy_supervisor.sh self-heal as insurance: if 30 trips the reset
# segfault, the supervisor recreates it (~40 s downtime) instead of the feed
# staying dead. If 30 crashloops (>=8 restarts/10 min) the supervisor bails
# -> dial back to 26-27. Walkers + obstacles unchanged (30 ped + 15 debris).
# Town10HD is a normal (non-Large) map so ticks are fast (~0.1s). The red-
# latch-loosening + steer-deadband + cruise-speed fixes in carla_env.py /
# view_policy.py load via this restart. Over WAN open /?lite=1 for the
# single ~5 KB stitched feed.
setsid nohup .venv/bin/python view_policy.py \
  --model checkpoints_lidar_dominant/ppo_lidar_routecbc.zip \
  --map Town10HD --use-route --no-coco \
  --num-vehicles 30 --num-walkers 30 --num-obstacles 15 \
  >> /tmp/view_policy_town10.log 2>&1 &
echo "view_policy shim pid $!"

echo "== waiting for model load + spawn (~35s) =="
sleep 35
echo "--- /ego (direct :8099) ---"
curl -s -m 6 http://localhost:8099/ego; echo
echo "--- /ego (proxy via :8097) ---"
curl -s -m 6 http://localhost:8097/ego; echo
