# CARLA 0.9.16 — RL Environment with Appropriate Timesteps

A self-contained CARLA autonomous-driving RL environment running in Docker
on the GPU, configured for **deterministic, reproducible reinforcement learning**.

## Timestep design (the point of this repo)

| Rate | Value | Where set |
|---|---|---|
| Physics | **20 Hz** | `fixed_delta_seconds = 0.05` in `carla_env._configure_world` |
| Control / decision | **5 Hz** | `frame_skip = 4` action-repeat in `step()` |
| Mode | **Synchronous** | `settings.synchronous_mode = True` (client drives every tick) |

Why these are "appropriate":

- **Synchronous mode** makes every episode bit-reproducible: the client decides
  exactly when the world advances, so rendering, physics and sensor callbacks all
  tick on demand rather than wall-clock.
- **`fixed_delta_seconds = 0.05`** is CARLA's recommended fixed physics step (20 Hz).
  Smaller is more accurate but slower; larger is unstable. 0.05 is the standard.
- **`frame_skip = 4`** decouples the decision rate from the physics rate: the agent
  acts at 5 Hz while physics stays at a stable 20 Hz. Action-repeat across the
  skipped ticks is the conventional CARLA-RL setup (e.g. CAL2 / Learning-by-Cheating
  style benchmarks). Tune `frame_skip` to trade control frequency vs. sim speed.

Per-step simulated time = `fixed_delta_seconds × frame_skip` = **0.2 s**.

## Run order

```bash
# 1) one-time provisioning (uv, venv, deps, docker pull)
bash setup.sh

# 2) start the CARLA server (GPU + Vulkan, headless) — leave it running
bash run_server.sh

# 3) verify the full stack + timesteps
uv run --python .venv/bin/python python smoke_test.py
```

Expect: 200 steps, a `frame_0.png` written, a reward stream, and `sim_dt=0.2s`
per step in the info dict. A clean run means the server, env, sensors and
timestep config all work end to end.

## Train (optional)

```bash
uv pip install --python .venv/bin/python "stable-baselines3[extra]"
uv run --python .venv/bin/python python train_sb3.py --timesteps 20000
```

## Tuning knobs

Pass any of these as kwargs to `CarlaRLEnv(...)`:

| Knob | Default | Notes |
|---|---|---|
| `map_name` | `Town01` | e.g. `Town04`, `Town07` |
| `frame_skip` | `4` | control rate = 20/`frame_skip` Hz |
| `frame_stack` | `3` | number of stacked RGB frames in the obs |
| `obs_width/obs_height` | `160×80` | camera resolution |
| `num_vehicles` | `20` | NPC traffic count |
| `num_walkers` | `10` | pedestrian count |
| `no_rendering_mode` | `False` | `True` = faster but no camera pixels |
| `goal_distance` | `200 m` | forward progress == success |
| `max_steps` | `1000` | step budget → `truncated` |
| `k_speed`, `k_centering`, ... | see `DEFAULTS` | reward weights |

Server-side quality: `CARLA_QUALITY=Epic bash run_server.sh` (default `Low`
for faster stepping).

## Troubleshooting

- **`RuntimeError: Client ... no response`** — the server isn't ready yet.
  Wait for the server's startup banner; in `Low` quality it boots in ~15–30 s.
- **`docker: permission denied`** — run `sudo usermod -aG docker $USER` and
  re-login (the setup script prints this). Until then `run_server.sh` uses sudo.
- **Server "hangs" after the client crashes** — sync mode leaves the server
  waiting for ticks. `CarlaRLEnv.close()` restores async mode; if a crash skips
  cleanup, restart the server container.
- **Sim runs slower than real-time** — heavy traffic/weather can't hold 20 Hz in
  real time. This is *correct* for RL (still deterministic), just slower wall-clock.
  Lower `num_vehicles`, use `quality-level=Low`, or set `no_rendering_mode=True`
  if you drop the camera.
- **Vulkan errors** — confirm the NVIDIA Container Toolkit is installed
  (`nvidia-smi` + `docker info | grep runtime`) and the GPU is free.

## Files

| File | Purpose |
|---|---|
| `setup.sh` | install uv, venv, deps, pull docker image |
| `run_server.sh` | start CARLA server (GPU/Vulkan/headless) |
| `carla_env.py` | `CarlaRLEnv(gym.Env)` — timesteps, sensors, reward |
| `spawn_utils.py` | spawn helpers + `SensorManager` |
| `smoke_test.py` | end-to-end verification (random policy) |
| `train_sb3.py` | optional Stable-Baselines3 PPO |
| `requirements.txt` | client-side Python deps |
