"""Live ANNOTATED web view of a trained lidar-dominant PPO on Town03.

Like view_policy.py, but overlays CARLA ground-truth annotations onto the
dashcam feed: traffic lights as RED/YELLOW/GREEN boxes, stop signs as a white
"STOP" box, and the stop-LINE / STOP floor marking as a magenta segment. These
are FREE labels (CARLA knows where every light/sign/stop-line is -- no manual
annotation). Open in a browser:

    http://localhost:8099

The annotations prove the labels exist and are correctly projected, AND
annotate.py:label_vec() produces a structured vector a future auxiliary
perception loss can supervise (so the RGB CNN learns to SEE STOP + light
colours from pixels, not just the privileged state).

Run this when training is PAUSED (it needs the one carla-server):

    .venv/bin/python view_annotated.py
    .venv/bin/python view_annotated.py --model checkpoints_lidar_dominant/ppo_lidar_63947000_steps.zip --deterministic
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
from train_sb3 import _make_image_state_wrapper, LidarDominantExtractor
from annotate import Annotator

HOST = "0.0.0.0"
PORT = int(os.environ.get("CARLA_VIEW_PORT", "8099"))
CKDIR = os.environ.get("CKDIR", "checkpoints_lidar_dominant")

HTML = """<!doctype html><html><head><title>CARLA — annotated view</title>
<style>
  body{margin:0;background:#111;color:#eee;font-family:sans-serif;
       display:flex;flex-direction:column;align-items:center}
  h2{margin:10px;font-weight:400}
  img{width:960px;max-width:96vw;border:1px solid #333;border-radius:4px;
      image-rendering:pixelated}
  .hint{color:#888;font-size:13px;margin:6px}
  .legend{display:flex;gap:14px;font-size:12px;margin:4px}
  .sw{display:inline-block;width:10px;height:10px;border-radius:2px;
      margin-right:4px;vertical-align:middle}
</style></head><body>
  <h2>CARLA 0.9.16 — ground-truth annotations</h2>
  <img src="/video.mjpg" alt="annotated feed">
  <div class="legend">
    <span><span class="sw" style="background:#f33"></span>RED</span>
    <span><span class="sw" style="background:#fc3"></span>YELLOW</span>
    <span><span class="sw" style="background:#0d0"></span>GREEN</span>
    <span><span class="sw" style="background:#fff"></span>STOP SIGN</span>
    <span><span class="sw" style="background:#f0f"></span>STOP LINE</span>
  </div>
  <div class="hint">RED/YELLOW/GREEN = projected traffic-light box by state ·
    STOP = pole stop-sign · magenta = floor stop-line. Free CARLA ground truth.</div>
</body></html>"""


def _latest_checkpoint() -> str | None:
    cands = sorted(glob.glob(os.path.join(CKDIR, "ppo_lidar_*_steps.zip")))
    if cands:
        return cands[-1]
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

    # Match the TRAINING env: Town03 + lidar-dominant extractor + the same
    # camera (80x160). Camera size is fixed by the CNN input shape.
    base = CarlaRLEnv(
        map_name="Town03", num_vehicles=12, num_walkers=6, num_obstacles=4,
        frame_skip=4, obs_width=160, obs_height=80,
    )
    Wrap = _make_image_state_wrapper()
    env = Wrap(base)
    model = PPO.load(model_path, env=env, device="auto")
    print(f"== loaded policy: {model_path}")

    annotator = Annotator(base)
    obs, info = env.reset(seed=0)
    print("== reset OK — driving with the trained policy + annotations")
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

        # latest RGB = last 3 channels of the stacked image
        rgb = obs["image"][:, :, -3:]
        anns = annotator.frame()
        bgr = annotator.draw(rgb, anns)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            buf.set(jpg.tobytes())

        step += 1
        if step % 25 == 0:
            kinds = [a.kind for a in anns]
            print(f"  step {step:4d}  r={reward:+7.2f}  len={info.get('distance', 0):6.1f}m"
                  f"  anns={len(anns)} {kinds}")
        if term or trunc:
            print(f"  episode end at step {step}; resetting")
            obs, info = env.reset(seed=step)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="path to a .zip; default = latest lidar checkpoint")
    ap.add_argument("--deterministic", action="store_true", default=True)
    ap.add_argument("--stochastic", dest="deterministic",
                    action="store_false")
    args = ap.parse_args()

    model_path = args.model or _latest_checkpoint()
    if not model_path:
        print(f"No checkpoint in {CKDIR}/. Train one first.")
        return 1
    print(f"== using model: {model_path}")

    t = threading.Thread(target=run_env, args=(model_path, args.deterministic),
                         daemon=True)
    t.start()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"== annotated view on  http://localhost:{PORT}   (open in a browser)")
    print("== Ctrl-C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n== stopping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
