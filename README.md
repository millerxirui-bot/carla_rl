# CARLA RL — Learned Driving Policy with a Deterministic Safety Supervisor

An autonomous-driving research prototype built on CARLA 0.9.16: a PPO driving
policy trained in simulation, gated every control step by **Aegis** — a
rule-based fail-safe supervisor that can only veto, never drive.

The central idea: deploy an imperfect learned policy under a deterministic
safety contract, so no single policy failure can produce an unsafe action
while the policy keeps maturing.

---

## Aegis — the safety supervisor

**AEGIS** — **A**utonomous **E**xecution **G**uard & **I**nterlock **S**upervisor.

Aegis (`safety_supervisor.py`) is a hard veto layer that runs every control
step between the policy's proposed action and the vehicle's actuators. The
policy proposes `(steer, throttle, brake)`; Aegis inspects it against a fixed
rule set and either passes it through or replaces it with a safe action
(brake / cut-throttle / hold-steer). **It can only refuse — it never proposes.**

Independence is the defining property. Aegis is pure deterministic logic — no
machine learning, no learned weights. A glitch, adversarial input, or
distribution shift in the policy cannot reach the wheels unchecked, because
every proposed action is filtered through rules that do not depend on the
policy being correct. This mirrors the ISO 26262 separation between a primary
(learned) function and an independent secondary safety mechanism.

### Rules (each maps to a safety requirement + an ASIL safety goal)

| Rule | Hazard averted | ASIL |
|------|----------------|------|
| R1 | Forward collision (distance or time-to-collision) | D |
| R2 | Stop-sign violation (stop, dwell, release) | D |
| R3 | Red-light violation (ground-truth **or** vision-detected) | D |
| R4 | Speed-limit violation | B |
| R5 | Speed-bump / road-hazard negotiation | A |
| R6 | Failure to yield at intersections | B |
| R7 | Unsafe junction traversal speed | B |
| R8 | Perception loss — redundant safe-stop fallback | D |

R8 is checked first: if perception is stale or missing, the other rules'
inputs are untrustworthy, so Aegis engages on a redundant path — holding the
last good steer and braking to a stop. This is the no-single-point-of-failure
fallback that fires precisely when the primary rules can't be trusted.

### Engineered for portability and certification

Aegis is written in a deliberately MISRA-portable style:

- frozen dataclasses for all inputs/outputs/config → C++ POD structs
- an explicit `if/elif` rule ladder → C++ `switch`
- no exception handling in the rule path (anomalies route to R8)
- bounded state — a few latches and one dwell timer, no unbounded collections

A candidate C++ port targeting AUTOSAR Adaptive + MISRA-C++ lives in
`cpp_port/`, with golden-test parity against the Python reference
(`test_safety_supervisor.py`). The safety-case traceability (rule →
requirement → safety goal → HARA → SOTIF) is in `SAFETY_CASE.md`.

**Aegis is a candidate, not a certified artifact.** It runs in simulation.
Certification evidence would be built on top of it, not from it.

---

## The driving stack

```
policy (PPO)  ──propose──▶  Aegis (R1–R8 veto)  ──▶  env shields  ──▶  wheels
                              │
                              └─ only refuses; never drives
```

Around Aegis sit deterministic driving shields — route-follow pure-pursuit,
lane-keep, obstacle-avoid, traffic-light/stop control — that handle the actual
driving in demo operation. Aegis is the safety net underneath all of them.

### Two operating modes

- **Training (shields-off):** the policy drives solo with honest gradients to
  learn crash avoidance. Driven solo, the policy is immature — high crash
  rate. This is the learning regime, not the deployment regime.
- **Demo (shields-on):** Aegis + the shield stack gate every action. The same
  system operates smoothly — route-following, stopping at reds, yielding —
  with crashes driven to ~0 in demo episodes.

The point is not that the policy drives well yet. The point is that the
deterministic safety stack makes safe operation possible *while it learns*.

---

## Repository layout

| Path | What it is |
|------|-----------|
| `safety_supervisor.py` | **Aegis** — the rule-based veto layer |
| `test_safety_supervisor.py` | Golden tests for the 8 rules |
| `SAFETY_CASE.md` | Safety-case traceability (rules → requirements → ASIL → HARA → SOTIF) |
| `cpp_port/` | Candidate MISRA-C++ / AUTOSAR Adaptive port |
| `carla_env.py` | The CARLA Gym environment + reward + shield pipeline |
| `train_sb3.py` | PPO training entrypoint (Stable-Baselines3) |
| `view_policy.py` | Demo driver — loads a checkpoint, drives with shields on |
| `expert_driver.py` | Pure-pursuit expert (route-follow shield reference) |
| `coco_perception.py` / `sign_reader.py` | YOLO perception clients |
| `modular/` | Modular perception→prediction→planner→controller stack scaffold |
| `supervise_lidar.sh` | Training supervisor (auto-restart, VRAM/disk fail-safe) |
| `route_planner/` | Vendored AdaCompNUS/summit route planner |
| `ODD.md` | Operational Design Domain scope |

Trained checkpoints are not committed (see `.gitignore`) — they are large and
regeneratable. The latest drivable policy is `ppo_lidar_<step>_steps.zip`,
produced by `train_sb3.py`.

---

## Run

Requires CARLA 0.9.16 (Docker), a CUDA GPU, and the Python deps in
`requirements.txt`.

```bash
# 1. CARLA server
docker run --privileged --gpus all --net=host \
  carlasim/carla:0.9.16 /bin/bash ./CarlaUE4.sh -quality=Low

# 2. Train (shields-off, honest gradients)
python train_sb3.py --map Town10HD --num-vehicles 8 --use-route --no-stop

# 3. Demo (shields-on, Aegis gating)
python view_policy.py --map Town10HD --model <checkpoint>.zip --use-route

# 4. Verify Aegis
pytest test_safety_supervisor.py
```

---

## Honest status

This is a **simulation research prototype** — no SAE automation level, not
deployed, not certified. The learned policy is still maturing; the
contribution is the deterministic safety architecture that makes safe
operation tractable during that maturation, and the candidate path toward a
certifiable C++ safety layer.
