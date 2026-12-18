# Sequential sim-to-real pipeline (CARLA → dashcam → ml_sim)

Three stages, one shared model (`model.DrivingNet`). Each stage's checkpoint
seeds the next. The whole point: move a policy from sim pixels → real driving →
sim-verified closed loop, the way comma/Waymo/Tesla do sim-to-real.

```
 stage 1            stage 2                stage 3
 CARLA (RL)  ──→  dashcam (IL)  ──→    ml_sim (closed loop)
 train_sb3.py       train_sequential.py   train_sequential.py
  PPO .zip          stage2                 stage3
                       ↑                        │
                       └── ml_sim logs (comma format) ←┘  (loop back: IL on sim logs)
```

## What's here

| file | role |
|---|---|
| `ml_sim/dynamics.py` | bicycle model + procedural road; 20Hz/5Hz matching `carla_env` |
| `ml_sim/renderer.py` | pinhole front-camera renderer, **domain-randomized** (sim→real lever) |
| `ml_sim/env.py` | `MLEnv` — Gymnasium env, **identical obs/action contract to `CarlaRLEnv`** |
| `ml_sim/logger.py` | dumps ml_sim episodes in **comma `processed_log` format** |
| `model.py` | shared `DrivingNet`: camera(+state) → (steer,throttle,brake), scalable |
| `data/unified_dataset.py` | one dataloader for real dashcam **and** ml_sim logs (same format) |
| `train_sequential.py` | orchestrator: `collect` / `stage2` / `stage3` |

## Run order

```bash
# 0) (stage 1) your existing PPO run in CARLA — unchanged
.venv/bin/python train_sb3.py --timesteps 10000000

# 1) (stage 2) fine-tune on real dashcam footage, seeded from the PPO policy
.venv/bin/python train_sequential.py stage2 --init checkpoints/ppo_latest.zip

# 2) (stage 3) evaluate the fine-tuned model closed-loop in ml_sim
.venv/bin/python train_sequential.py stage3 --policy checkpoints/stage2.pt

# 3) (loop back) collect ml_sim rollouts and re-IL on them too
.venv/bin/python train_sequential.py collect --policy checkpoints/stage2.pt --episodes 50
.venv/bin/python train_sequential.py stage2 --init checkpoints/stage2.pt --include-sim
```

## Why this design is honest about sim-to-real

The **domain gap** (CARLA/ml_sim pixels vs real dashcam pixels) is the whole
problem. We don't pretend otherwise:

- `MLEnv` **domain-randomizes** sky/road/lane color, brightness, fog, lead-car
  presence every reset so a policy can't memorize one look.
- Stage 2 (real dashcam) is where the model actually meets real pixels — your
  dashcam data is the most valuable asset. Sim is for coverage of cases you
  can't capture on the road.
- The `state` vector for real segments is `[speed, 0, 0, steer]` (heading_err /
  lateral_offset aren't in raw dashcam — the image encoder infers them, like
  comma's supercombo). Sim segments carry the full 4 dims.

## Scaling the model toward 2B

`DrivingNet` default is ~38k params (trains in minutes, sanity). To grow:
`width_mult=4` → ~600k; `width_mult=8, depth_mult=2` → a few M. For the real
run, swap `stem`/backbone for a pretrained ImageNet encoder (efficientnet-b3 +
a transformer head) — the `predict()`/forward interface is unchanged, so the
three-stage loop doesn't change. **Note:** 2B params needs cluster-scale
compute *and* data to be worth training from scratch; on a single GPU, a
50–150M model trained well beats a 2B model trained badly.
