"""Live web view of a TRAINED PPO policy on the CARLA env.

Same MJPEG web view as web_view.py, but instead of a random policy it loads a
saved PPO checkpoint (ppo_carla.zip, or the latest in ./checkpoints/) and
drives with model.predict(). Open in a browser:

    http://localhost:8099          # or http://<tailnet-ip>:8099

Usage (after training has produced at least one checkpoint):
    .venv/bin/python view_policy.py                # auto-pick latest checkpoint
    .venv/bin/python view_policy.py --model ppo_carla.zip
    .venv/bin/python view_policy.py --deterministic

Stop training first (so the GPU/server isn't shared), then run this.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from carla_env import CarlaRLEnv
from train_sb3 import _make_image_state_wrapper

HOST = "0.0.0.0"
PORT = int(os.environ.get("CARLA_VIEW_PORT", "8099"))

HTML = """<!doctype html><html><head><title>CARLA — trained policy</title>
<style>
  body{margin:0;background:#111;color:#eee;font-family:sans-serif;
       display:flex;flex-direction:column;align-items:center}
  h2{margin:10px;font-weight:400}
  img{width:960px;max-width:96vw;border:1px solid #333;border-radius:4px}
  .hint{color:#888;font-size:13px;margin:6px}
</style></head><body>
  <h2>CARLA 0.9.16 — trained PPO policy</h2>
  <img src="/video.mjpg" alt="live feed">
  <div class="hint">physics 20 Hz (fixed_delta=0.05s) &middot; control 5 Hz (frame_skip=4)</div>
</body></html>"""


def _latest_checkpoint() -> str | None:
    cands = sorted(glob.glob("checkpoints/ppo_carla_*_steps.zip"))
    if cands:
        return cands[-1]
    if os.path.exists("ppo_carla.zip"):
        return "ppo_carla.zip"
    return None


class FrameBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpg: bytes | None = None

    def set(self, jpg: bytes) -> None:
        with self._lock:
            self._jpg = jpg

    def get(self) -> bytes | None:
        with self._lock:
            return self._jpg


buf = FrameBuffer()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_html()
        elif self.path.startswith("/video"):
            self._send_stream()
        else:
            self.send_error(404)

    def _send_html(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

    def _send_stream(self):
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=FRAME")
        self.end_headers()
        last = None
        while True:
            jpg = buf.get()
            if jpg is None or jpg is last:
                time.sleep(0.03)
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
            time.sleep(0.05)


def run_env(model_path: str, deterministic: bool) -> None:
    from stable_baselines3 import PPO

    # IMPORTANT: the camera must match the TRAINING size (80x160) — the CNN's
    # input shape is fixed at training time, so a bigger camera here would
    # crash model.predict(). The browser upscales the small frame via CSS.
    base = CarlaRLEnv(
        map_name="Town01", num_vehicles=15, num_walkers=5, frame_skip=4,
        obs_width=160, obs_height=80,
    )
    Wrap = _make_image_state_wrapper()
    env = Wrap(base)
    model = PPO.load(model_path, env=env, device="auto")
    print(f"== loaded policy: {model_path}")
    obs, info = env.reset(seed=0)
    print("== reset OK — driving with the trained policy")
    step = 0
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        try:
            obs, reward, term, trunc, info = env.step(action)
        except Exception as e:
            print("env.step error:", e)
            time.sleep(1)
            obs, info = env.reset(seed=step)
            continue

        frame = obs["image"]                 # (H, W, S*3) uint8 channels-last
        # take the last 3 channels (most recent RGB frame) for display
        rgb = frame[:, :, -3:]
        bgr = rgb[:, :, ::-1]
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            buf.set(jpg.tobytes())

        step += 1
        if step % 25 == 0:
            print(f"  step {step:4d}  reward={reward:+7.2f}  "
                  f"dist={info.get('distance', 0):6.1f}m")
        if term or trunc:
            print(f"  episode end at step {step}; resetting")
            obs, info = env.reset(seed=step)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="path to a .zip; default = latest checkpoint")
    ap.add_argument("--deterministic", action="store_true", default=True)
    ap.add_argument("--stochastic", dest="deterministic", action="store_false")
    args = ap.parse_args()

    model_path = args.model or _latest_checkpoint()
    if not model_path:
        print("No trained model found. Train one first:\n"
              "    .venv/bin/python train_sb3.py --timesteps 1000000")
        return 1
    print(f"== using model: {model_path}")

    t = threading.Thread(target=run_env, args=(model_path, args.deterministic), daemon=True)
    t.start()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"== live view on  http://localhost:{PORT}   (open in a browser)")
    print("== Ctrl-C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n== stopping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
