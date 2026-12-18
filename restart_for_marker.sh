#!/usr/bin/env bash
# Restart route_map (:8097) + view_policy (:8099) so the live car marker comes online.
set -u
cd /home/ml/workspace/carla_rl

echo "== stopping route_map (:8097) =="
pkill -f "route_map.py --port 8097" 2>/dev/null
sleep 2

echo "== stopping view_policy (:8099) =="
pkill -f "view_policy.py --model" 2>/dev/null
sleep 3

echo "== starting route_map (:8097) =="
setsid nohup .venv/bin/python route_map.py --port 8097 >> /tmp/town12_map.log 2>&1 &
echo "route_map pid $!"

echo "== starting view_policy (:8099, Town12, --use-route --heavy) =="
setsid nohup .venv/bin/python view_policy.py \
  --model checkpoints_lidar_dominant/ppo_lidar_routecbc.zip \
  --map Town12 --use-route --no-coco --heavy \
  >> /tmp/view_policy_town12.log 2>&1 &
echo "view_policy pid $!"

echo "== waiting for view_policy to load model + spawn (~35s) =="
sleep 35
echo "--- route_map log ---"; tail -4 /tmp/town12_map.log
echo "--- view_policy log ---"; tail -8 /tmp/view_policy_town12.log
echo "--- /ego proxy test (via route_map :8097) ---"
curl -s -m 6 http://localhost:8097/ego || echo "(curl failed)"
echo
