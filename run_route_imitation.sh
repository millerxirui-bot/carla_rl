#!/usr/bin/env bash
# Route-following imitation: record 13-d route demos (expert turns at junctions)
# then BC so the command column trains. Run AFTER killing view_policy (frees
# CARLA sync). Records on Town03 (GlobalRoutePlanner works there; on Town12 Large
# Map trace_route can fall back to lane-follow -> command=0 -> column won't train).
# The command->steer mapping is map-agnostic, so Town03 demos generalize to Town12.
set -u
cd /home/ml/workspace/carla_rl
EP=${1:-40}   # episodes to record; raise for more junction coverage

echo "== [1/3] backing up current (lane-only) routecbc =="
cp checkpoints_lidar_dominant/ppo_lidar_routecbc.zip \
   checkpoints_lidar_dominant/ppo_lidar_routecbc_laneonly_bak.zip 2>/dev/null \
  && echo "  backed up -> ppo_lidar_routecbc_laneonly_bak.zip" \
  || echo "  (no existing routecbc to back up — continuing)"

echo "== [2/3] recording 13-d route-following demos on Town03 (ExpertDriver turns) =="
echo "    episodes=$EP  ->  expert_shards_route/  (log: /tmp/route_record.log)"
.venv/bin/python record_expert_demos.py \
  --use-route --map Town03 --out expert_shards_route --episodes "$EP" \
  --num-vehicles 8 --num-walkers 5 --num-obstacles 0 \
  2>&1 | tee /tmp/route_record.log

echo "== sanity: state dim of a fresh shard (must be 13, not 12) =="
.venv/bin/python -I - <<'PY'
import glob, numpy as np
ps = sorted(glob.glob("expert_shards_route/*.npz"))
if not ps: print("  !! no shards produced — recording failed"); raise SystemExit
z = np.load(ps[0], allow_pickle=True)
print(f"  {ps[0]}  state={z['state'].shape}  action={z['action'].shape}")
print(f"  state col12 (command) unique: {np.unique(z['state'][:,12])[:7]}")
print(f"  steer std: {z['action'][:,0].std():.3f}  (should be > 0.15 if turns captured)")
PY

echo "== [3/3] BC: surgical 652->653 on the route demos -> new routecbc =="
echo "    (log: /tmp/route_bc.log)"
.venv/bin/python train_bc.py \
  --shards expert_shards_route \
  --out checkpoints_lidar_dominant/ppo_lidar_routecbc.zip \
  --epochs 8 \
  2>&1 | tee /tmp/route_bc.log

echo "== post-BC: command column norm (must be > 0 now) =="
.venv/bin/python -I probe_command_col.py 2>&1 | grep -E "col652|policy_net.0.weight  shape"

echo
echo "== DONE. Restart view_policy to load the new route-following routecbc: =="
echo "   bash /home/ml/workspace/carla_rl/restart_vp.sh"
echo "   (it loads ppo_lidar_routecbc.zip; car will now turn at junctions per the route)"
