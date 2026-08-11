"""Live web view of the CARLA env — streams the ego camera to a browser.

Run it (after the CARLA server is up) and open in any browser:
    http://localhost:8080        # or http://<this-machine-ip>:8080

No display server / X / sudo needed: it's an MJPEG stream served over HTTP.
The env runs a light random policy so you can watch the car drive; swap in
your own policy where marked.
"""
from __future__ import annotations

import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from carla_env import CarlaRLEnv

# 8080 is taken by another service on this host; default to 8099. Override
# with the CARLA_VIEW_PORT env var.
HOST = "0.0.0.0"
PORT = int(os.environ.get("CARLA_VIEW_PORT", "8099"))

HTML = """<!doctype html><html><head><title>CARLA live view</title>
<style>
  body{margin:0;background:#111;color:#eee;font-family:sans-serif;
       display:flex;flex-direction:column;align-items:center}
  h2{margin:10px;font-weight:400}
  img{width:960px;max-width:96vw;border:1px solid #333;border-radius:4px}
  .hint{color:#888;font-size:13px;margin:6px}
</style></head><body>
  <h2>CARLA 0.9.16 — live ego camera</h2>
  <img src="/video.mjpg" alt="live feed">
  <div class="hint">physics 20 Hz (fixed_delta=0.05s) &middot; control 5 Hz (frame_skip=4)</div>
</body></html>"""


class FrameBuffer:
    """Latest JPEG frame, guarded by a lock."""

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
    def log_message(self, *a):  # silence default access log
        pass

    def do_GET(self):  # noqa: N802 (http lib naming)
        if self.path == "/" or self.path == "/index.html":
            self._send_html()
        elif self.path.startswith("/video"):
            self._send_stream()
        else:
            self.send_error(404)

    def _send_html(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

    def _send_stream(self) -> None:
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header(
            "Content-Type", "multipart/x-mixed-replace; boundary=FRAME"
        )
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
                return  # browser closed the tab
            time.sleep(0.05)  # ~20 fps cap


def run_env() -> None:
    # Higher-res camera for the *view only* — this does NOT change the RL
    # timestep config (still 20 Hz physics / 5 Hz control). The policy-facing
    # observation in carla_env.py stays 160x80; this is just a bigger render
    # so the browser feed looks good.
    env = CarlaRLEnv(
        map_name="Town01", num_vehicles=15, num_walkers=5, frame_skip=4,
        obs_width=960, obs_height=540,
    )
    print(f"== env created. action_space={env.action_space}  camera=960x540")
    obs, info = env.reset(seed=0)
    print("== reset OK — driving with a light random policy")
    rng = np.random.default_rng(0)
    step = 0
    while True:
        # ---- swap your own policy in here ---------------------------------
        action = rng.uniform(-1, 1, size=3).astype(np.float32)
        action[1] = float(rng.uniform(0.3, 0.7))   # throttle
        action[2] = 0.0                            # no brake
        # -------------------------------------------------------------------
        try:
            obs, reward, term, trunc, info = env.step(action)
        except Exception as e:
            print("env.step error:", e)
            time.sleep(1)
            obs, info = env.reset(seed=step)
            continue

        frame = obs["camera"][-1]            # HxWx3 uint8 RGB
        bgr = frame[:, :, ::-1]              # RGB -> BGR for OpenCV
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            buf.set(jpg.tobytes())

        step += 1
        if step % 25 == 0:
            print(f"  step {step:4d}  reward={reward:+7.2f}  speed_kmh={obs['state'][0]:5.1f}  "
                  f"dist={info.get('distance', 0):6.1f}m")
        if term or trunc:
            print(f"  episode end at step {step}; resetting")
            obs, info = env.reset(seed=step)


def main() -> int:
    t = threading.Thread(target=run_env, daemon=True)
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
