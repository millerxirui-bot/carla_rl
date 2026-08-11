"""Train CarlaRLEnv with Stable-Baselines3 PPO using a CNN policy.

The camera frames are the core signal for driving, so we use a conv-net
(``CnnPolicy``) over the frame-stacked RGB image rather than an MLP on
flattened pixels (the old default, which barely learns from images).

Observation layout fed to PPO (a Dict, handled by SB3's CombinedExtractor):
    "image": Box(0..255, (H, W, frame_stack*3)) uint8   # channels-last
    "state": Box(-inf..inf, (4,)) float32                # speed/heading/offset/steer

CombinedExtractor runs a NatureCNN on "image" and an MLP on "state", then
concatenates — so the policy uses BOTH the camera and the proprioceptive state.
SB3's CnnPolicy normalises uint8 images by /255 internally.

Install + run:
    uv pip install --python .venv/bin/python "stable-baselines3[extra]"
    .venv/bin/python train_sb3.py --timesteps 1000000

Checkpoints are written to ./checkpoints/ every 20k steps, so you can watch
progress (or grab the latest model) even during a long overnight run.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from carla_env import CarlaRLEnv

# BaseCallback is needed at module scope (the StopOnCrashRate class subclasses it
# at definition time). Guarded so the friendly ImportError in main() still fires
# if SB3 isn't installed.
try:
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError:  # pragma: no cover
    class BaseCallback:  # type: ignore[no-redef]
        def __init__(self, *a, **kw):
            pass

# --- live view (baked into training; no second CARLA client, no sync conflict) -
VIEW_HOST = "0.0.0.0"
VIEW_PORT = 8099

_VIEW_HTML = """<!doctype html><html><head><title>CARLA — training live</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;
display:flex;flex-direction:column;align-items:center}
h2{margin:10px;font-weight:400}
img{width:640px;max-width:96vw;border:1px solid #333;border-radius:4px;
image-rendering:auto}
.hint{color:#888;font-size:13px;margin:6px}</style></head><body>
<h2>CARLA 0.9.16 — PPO training (live)</h2>
<img src="/video.mjpg" alt="live feed">
<div class="hint">20 Hz physics / 5 Hz control &middot; trained policy driving now</div>
</body></html>"""


class _FrameBuf:
    """Latest JPEG frame, lock-guarded. Fed by the env wrapper each step."""
    def __init__(self):
        self._lock = threading.Lock()
        self._jpg = None

    def set(self, jpg: bytes):
        with self._lock:
            self._jpg = jpg

    def get(self):
        with self._lock:
            return self._jpg


FRAME_BUF = _FrameBuf()


class _ViewHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(_VIEW_HTML.encode())
        elif self.path.startswith("/video"):
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            last = None
            while True:
                jpg = FRAME_BUF.get()
                if jpg is None or jpg is last:
                    # No new frame yet — short idle yield. There is NO
                    # post-write sleep: the old time.sleep(0.05) after every
                    # frame capped the stream at 20 FPS and dropped frames
                    # (the liveview looked choppy at ~12 FPS). Now we serve
                    # every frame the env produces, at the env's own ~15 Hz
                    # step rate (the real ceiling — a frame only exists per
                    # env step).
                    time.sleep(0.01)
                    continue
                last = jpg
                try:
                    self.wfile.write(b"--FRAME\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
        else:
            self.send_error(404)


def _start_view_server(port: int) -> None:
    """Start the MJPEG HTTP server in a daemon thread (idempotent-ish)."""
    httpd = ThreadingHTTPServer((VIEW_HOST, port), _ViewHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    print(f"== live view on  http://localhost:{port}  (open in a browser)")


def _make_image_state_wrapper():
    """Build the wrapper lazily (import gymnasium at call time)."""
    import gymnasium as gym
    from gymnasium import spaces

    class CameraStateToImage(gym.ObservationWrapper):
        """Dict{camera:(S,H,W,3), state:(4,)} -> Dict{image:(H,W,S*3), state:(4,)}.

        Reshapes the frame-stacked camera into a single channels-last image so
        CnnPolicy can convolve over it, and passes the state vector through
        unchanged for the MLP branch of CombinedExtractor.
        """

        def __init__(self, env: gym.Env) -> None:
            super().__init__(env)
            cam_space = env.observation_space["camera"]   # (S, H, W, 3)
            s, h, w, c = cam_space.shape
            self._s, self._h, self._w, self._c = s, h, w, c
            state_space = env.observation_space["state"]
            self.observation_space = spaces.Dict({
                "image": spaces.Box(
                    low=0, high=255, shape=(h, w, s * c), dtype=np.uint8
                ),
                "state": state_space,
            })

        def observation(self, obs):
            cam = obs["camera"]                       # (S, H, W, 3) uint8
            # (S,H,W,3) -> (H,W,S,3) -> (H,W,S*3) channels-last, contiguous
            img = np.ascontiguousarray(
                np.transpose(cam, (1, 2, 0, 3))
            ).reshape(self._h, self._w, self._s * self._c)
            # tap the most recent RGB frame into the live-view buffer. The
            # policy input is only 80x160; serving that raw makes the web view
            # a blocky mess. Upscale with Lanczos (CPU-only, no CARLA cost ->
            # no training slowdown) to a smooth 640x320 for display. The CNN
            # still gets the real 80x160 'image' obs; only the preview is bigger.
            try:
                rgb = cam[-1]                          # (H, W, 3) RGB
                big = cv2.resize(rgb, (640, 320),
                                 interpolation=cv2.INTER_LANCZOS4)
                ok, jpg = cv2.imencode(".jpg", big[:, :, ::-1],
                                       [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    FRAME_BUF.set(jpg.tobytes())
            except Exception:
                pass
            return {"image": img, "state": obs["state"].astype(np.float32)}

    return CameraStateToImage


class StopOnCrashRate(BaseCallback):
    """Halt training once the crash rate falls to ~1 per 1000 steps.

    A "crash" = an episode that ended via real termination (collision or
    off-road), NOT truncation by the step budget. We count crashes over a
    rolling window of recent steps; once crashes/steps <= 1/1000 over the
    window AND enough steps have been trained to make the rate meaningful,
    we stop to preserve the peak policy (avoids the late-stage regression
    seen in the first run). The best model is saved as ppo_carla_best.zip.
    """

    def __init__(self, window: int = 20_000, target_rate: float = 1.0 / 1000,
                 min_steps: int = 80_000):
        super().__init__()
        self.window = window
        self.target_rate = target_rate
        self.min_steps = min_steps
        self._crash_ts: list[int] = []
        self.total_crashes = 0
        # Steps observed by THIS callback instance (not the model's running
        # total). See _on_step: a fresh process resuming past min_steps has an
        # empty crash window — without this counter it would compute rate=0
        # on step 1 and falsely fire the stop (the 480k false-stop bug).
        self._observed_steps = 0

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        ts = self.model.num_timesteps
        # Steps observed by THIS callback instance. On a fresh process —
        # incl. a watchdog --resume from a checkpoint past min_steps —
        # _crash_ts is empty. Without requiring a full window actually
        # observed here, the rate would compute to 0.0 on step 1 and falsely
        # fire the stop (the 480k false-stop bug). The model's num_timesteps
        # alone is NOT enough; the crash list is per-instance.
        self._observed_steps += len(dones)
        for done, info in zip(dones, infos):
            if done and info.get("crash", False):
                # a REAL crash (collision / off-road) — NOT a goal-success
                # termination (info["success"]) and NOT step-budget truncation.
                self.total_crashes += 1
                self._crash_ts.append(ts)
        # drop crashes that fell out of the rolling window
        cutoff = ts - self.window
        while self._crash_ts and self._crash_ts[0] < cutoff:
            self._crash_ts.pop(0)
        # Only evaluate once BOTH the model has reached min_steps AND this
        # callback instance has observed a full window of fresh steps.
        if ts >= self.min_steps and self._observed_steps >= self.window:
            rate = len(self._crash_ts) / self.window  # crashes per step
            if rate <= self.target_rate:
                print(f"\n== STOP criterion met: {len(self._crash_ts)} crashes "
                      f"in last {self.window} steps = {rate * 1000:.3f}/1000 "
                      f"(target <= {self.target_rate * 1000:.3f}/1000) at "
                      f"{ts} steps. Saving ppo_carla_best.zip and stopping.")
                self.model.save("ppo_carla_best.zip")
                self.last_rate = rate
                return False
        return True


def main() -> int:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.torch_layers import CombinedExtractor
    except ImportError:
        print("stable-baselines3 not installed. Install it first:\n"
              "    uv pip install --python .venv/bin/python 'stable-baselines3[extra]'")
        return 1

    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--map", default="Town01")
    ap.add_argument("--resume", default=None,
                    help="path to a saved .zip to resume training from")
    ap.add_argument("--no-stop", action="store_true",
                    help="disable the auto-stop callback (use on resume to "
                         "train straight through past the 1/1000 target)")
    ap.add_argument("--stop-rate", type=float, default=1.0 / 1000,
                    help="crash/step rate at which StopOnCrashRate halts "
                         "(default 1/1000). Tighten on resume to push further.")
    args = ap.parse_args()

    base = CarlaRLEnv(
        map_name=args.map, num_vehicles=15, num_walkers=5, frame_skip=4,
    )
    Wrap = _make_image_state_wrapper()
    env = Wrap(base)

    # MultiInputPolicy is SB3's policy for Dict observations: it uses
    # CombinedExtractor, which runs a NatureCNN over the "image" key (the
    # frame-stacked camera) and an MLP over the "state" key, then concatenates.
    # (SB3 2.x rejects "CnnPolicy" for Dict spaces — MultiInputPolicy is the
    # correct, CNN-backed choice here.)
    policy_kwargs = dict(features_extractor_class=CombinedExtractor)
    model = PPO(
        "MultiInputPolicy", env, verbose=1,
        policy_kwargs=policy_kwargs,
        n_steps=2048, batch_size=64, n_epochs=10,
        learning_rate=3e-4, gamma=0.99, ent_coef=0.01, clip_range=0.2,
        seed=0,
    )
    if args.resume:
        model = PPO.load(args.resume, env=env, device="auto")
        print(f"== resumed from {args.resume} (num_timesteps={model.num_timesteps})")

    # Save a checkpoint every 20k steps so progress is never lost and you can
    # evaluate intermediate policies during a long run.
    ckpt = CheckpointCallback(
        save_freq=20_000, save_path="./checkpoints",
        name_prefix="ppo_carla", save_replay_buffer=False,
        save_vecnormalize=False,
    )
    # Stop automatically once the crash rate hits ~1 per 1000 steps (the
    # 'relatively good' target) and snapshot the peak as ppo_carla_best.zip.
    # --no-stop skips this (used when resuming to train past the target).
    stop_cb = StopOnCrashRate(window=20_000, target_rate=args.stop_rate,
                              min_steps=80_000)
    callbacks = [ckpt]
    if not args.no_stop:
        callbacks.append(stop_cb)

    print(f"== training PPO (MultiInputPolicy) for {args.timesteps} timesteps ...")
    print("== checkpoints -> ./checkpoints/ppo_carla_<steps>_steps.zip")
    print("== auto-stop when crash rate <= 1/1000 over last 20k steps "
          "(saves ppo_carla_best.zip)")
    # baked-in live MJPEG view of the training env's own camera (no second
    # client -> no sync-mode conflict; the policy you watch IS the one training).
    _start_view_server(VIEW_PORT)
    # On resume, do NOT reset the step counter -> continues from the loaded
    # checkpoint, so new checkpoints land at 60k/80k/... (no filename overwrite).
    reset_ts = args.resume is None
    try:
        model.learn(total_timesteps=args.timesteps, callback=callbacks,
                    reset_num_timesteps=reset_ts, progress_bar=False)
    except KeyboardInterrupt:
        print("\n== interrupted by user — saving what we have")
    model.save("ppo_carla.zip")
    print("== saved ppo_carla.zip")
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
