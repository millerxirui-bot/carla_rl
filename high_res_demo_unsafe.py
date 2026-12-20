"""High-res driving demo capture — writes a 1280x640 mp4 directly (no web feed).

Reuses view_policy's driving logic (policy + Aegis + junction-yield + cruise)
but captures a separate high-res camera instead of the low-res obs feed.
"""
import time
import numpy as np
import cv2
from stable_baselines3 import PPO
from carla_env import CarlaRLEnv
from train_sb3 import _make_image_state_wrapper

CKPT = "checkpoints_lidar_dominant/ppo_lidar_routecbc.zip"
OUT = "demo_hd_unsafe.mp4"
W, H = 1280, 640

base = CarlaRLEnv(
    map_name="Town10HD",
    num_vehicles=8, num_walkers=4, num_obstacles=4,  # traffic -> shows crashes without safety
    frame_skip=1, obs_width=160, obs_height=80,
    use_route=True,
    safety_supervisor=False,        # NO AEGIS — the contrast video
    strict_offroad=False,
    coco_perception=False, sign_reader_yolo=False,
    # shields OFF (the policy drives solo — shows what happens without safety)
    route_follow_shield=False, obstacle_avoid_shield=False, lane_keep_shield=False,
    traffic_control_shield=False, emergency_brake_shield=False,
    junction_speed_shield=False,
    policy_steer_cap=0.0, steer_global_cap=0.0, steer_rate=2.0, steer_smooth=1.0,
)
env = _make_image_state_wrapper()(base)
model = PPO.load(CKPT, env=env, device="auto")
obs, _ = env.reset(seed=0)
# high-res display camera added AFTER reset (sensors + ego are lazy-init then)
base._sensors.add_rgb_camera(base._world, base._ego, W, H, 90.0, name="hd_cam")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
vw = cv2.VideoWriter(OUT, fourcc, 15, (W, H))

t_end = time.time() + 70  # ~60s clip (for a narrated 2-min demo)
try:
    while time.time() < t_end:
        action, _ = model.predict(obs, deterministic=True)
        _spd = 0.0
        try:
            _v = base._ego.get_velocity()
            _spd = (_v.x*_v.x + _v.y*_v.y + _v.z*_v.z) ** 0.5
        except Exception:
            pass
        _nj = bool(getattr(base, "_near_junction", False))
        _red = bool(getattr(base, "_tl_focus_red", False))
        try:
            _obs_d = float(base._forward_obstacle_distance())
        except Exception:
            _obs_d = float("inf")
        # (NO junction-yield — this is the no-safety contrast video)
        # launch crutch
        if _spd < 2.0:
            if float(action[2]) > 0.05 and float(action[1]) > 0.10:
                action = np.array([float(action[0]), float(action[1]), 0.0], dtype=np.float32)
            if float(action[1]) < 0.40:
                action[1] = np.float32(0.40)
        # crash-safe cruise (~4 m/s)
        _steer_abs = abs(float(action[0]))
        _curve = float(np.clip(1.0 - 2.2*_steer_abs, 0.35, 1.0))
        if (_obs_d > 20.0) and (not _nj) and (not _red):
            _tgt = 4.0 * _curve
        elif (_obs_d > 12.0) and (not _nj) and (not _red):
            _tgt = 3.0 * _curve
        else:
            _tgt = 0.0
        if _tgt > 0.0:
            _boost = float(np.clip(0.6*(_tgt - _spd), 0.0, 1.0))
            if _boost > float(action[1]):
                action[1] = np.float32(_boost)
            if _spd > 5.0 and _spd > _tgt + 1.5:
                action[1] = np.float32(0.0)
                action[2] = np.float32(max(float(action[2]), 0.5))
        # (NO junction brake — raw policy, no safety crutch)
        try:
            obs, reward, term, trunc, info = env.step(action)
        except Exception:
            break
        # capture the high-res frame (try/except: hd_cam queue may not exist
        # right after a reset until re-added below)
        try:
            hd = base._sensors.drain("hd_cam")
            if hd is not None:
                arr = np.frombuffer(hd.raw_data, dtype=np.uint8).reshape((hd.height, hd.width, 4))
                vw.write(arr[:, :, [2, 1, 0]])
        except Exception:
            pass
        if term or trunc:
            obs, _ = env.reset()
            # re-add the hd camera after reset (env recreates _sensors without it)
            try:
                base._sensors.add_rgb_camera(base._world, base._ego, W, H, 90.0, name="hd_cam")
            except Exception:
                pass
finally:
    # ALWAYS finalize the mp4 + clean up CARLA sensors (prevents the SIGABRT
    # "terminate called recursively" from sensor destructors at exit).
    try:
        vw.release()
    except Exception:
        pass
    print(f"== wrote {OUT}")
    try:
        env.close()
    except Exception:
        pass
