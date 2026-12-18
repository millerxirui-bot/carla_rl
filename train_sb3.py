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
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from carla_env import CarlaRLEnv, LIDAR_FWD_PTS

# BaseCallback is needed at module scope (the StopOnCrashRate class subclasses it
# at definition time). Guarded so the friendly ImportError in main() still fires
# if SB3 isn't installed.
try:
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError:  # pragma: no cover
    class BaseCallback:  # type: ignore[no-redef]
        def __init__(self, *a, **kw):
            pass

# torch + BaseFeaturesExtractor are needed at module scope so
# LidarDominantExtractor can subclass it at definition time. Guarded the same
# way so the friendly ImportError in main() still fires if torch/SB3 is absent.
try:
    import torch as th
    import torch.nn as nn
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    from stable_baselines3.common.policies import preprocess_obs
except ImportError:  # pragma: no cover
    th = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    BaseFeaturesExtractor = object  # type: ignore[misc,assignment]


class LidarDominantExtractor(BaseFeaturesExtractor):
    """Lidar-dominant features extractor (replaces SB3's CombinedExtractor).

    The user wants LIDAR primary, RGB as a corroborating sign/light channel.
    SB3's CombinedExtractor spends the feature budget 50/50: one 256-d
    NatureCNN on the lidar BEV and one 256-d NatureCNN on the RGB. This
    extractor instead spends it asymmetrically:

      lidar BEV  (C,G,G) uint8 -> DEEP CNN (3 conv blocks) -> 512 dims  (MAIN)
      RGB        (C,H,W) uint8 -> SMALL CNN (2 conv blocks) -> 128 dims  (sign/
                 light corroboration only -- the policy already READS sign/
                 light MEANING from the 12-d state one-hots, so RGB need not
                 be rich; it stays a thin visual corroborator)
      state      (12,)  float32 -> flatten                ->  12 dims

    features_dim = 512 + 128 + 12 = 652. Lidar is ~79% of the budget ->
    "mainly lidar".

    Layout: SB3 auto-wraps the env in VecTransposeImage when building PPO, so
    image-like keys arrive here ALREADY channels-first (C,H,W) and (post
    preprocess_obs) float32 0..1. n_input_channels is read from
    observation_space[key].shape[0] (= C), matching how NatureCNN builds its
    conv. The flatten dim is computed by one sample forward (the SB3 NatureCNN
    idiom) so a plain Linear (not LazyLinear) is used -> clean save/load.
    """
    LIDAR_DIM = 512
    RGB_DIM = 128

    def __init__(self, observation_space) -> None:
        # features_dim reads the state dim from the obs space (NOT hardcoded)
        # so the same extractor serves 12-state (652, lane-follow) AND 13-state
        # (653, route-command) policies. The state branch is param-less
        # (nn.Flatten), so the only layers that change with state dim are the
        # post-extractor actor/critic head Linears (handled by the surgical
        # adaptation in train_bc.py when growing a 652 source -> a 653 policy).
        _state_dim = int(observation_space["state"].shape[0])
        super().__init__(observation_space,
                         features_dim=self.LIDAR_DIM + self.RGB_DIM + _state_dim)

        lidar_space = observation_space["lidar"]
        rgb_space = observation_space["image"]
        state_n = observation_space["state"].shape[0]  # 12
        self._state_n = state_n
        lidar_c = lidar_space.shape[0]   # C (channels-first after VecTransposeImage)
        rgb_c = rgb_space.shape[0]       # C

        # lidar backbone: 3 conv blocks (NatureCNN geometry) + Linear(512)
        self.lidar_cnn = nn.Sequential(
            nn.Conv2d(lidar_c, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            n_flatten_l = self.lidar_cnn(
                th.as_tensor(lidar_space.sample()[None]).float()
            ).shape[1]
        self.lidar_head = nn.Sequential(nn.Linear(n_flatten_l, self.LIDAR_DIM), nn.ReLU())

        # RGB: smaller 2-conv head + Linear(128) -- enough for sign/light pixels
        self.rgb_cnn = nn.Sequential(
            nn.Conv2d(rgb_c, 16, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            n_flatten_r = self.rgb_cnn(
                th.as_tensor(rgb_space.sample()[None]).float()
            ).shape[1]
        self.rgb_head = nn.Sequential(nn.Linear(n_flatten_r, self.RGB_DIM), nn.ReLU())

        # state: plain flatten (kept as-is; small, high-signal proprioception)
        self.state_net = nn.Flatten()

    def forward(self, observations):
        # inputs are channels-first (C,H,W) float32 0..1 after SB3 preprocessing
        lidar = self.lidar_head(self.lidar_cnn(observations["lidar"].float()))
        rgb = self.rgb_head(self.rgb_cnn(observations["image"].float()))
        state = self.state_net(observations["state"].float())
        return th.cat([lidar, rgb, state], dim=1)

# --- live view (baked into training; no second CARLA client, no sync conflict) -
VIEW_HOST = "0.0.0.0"
VIEW_PORT = 8099

# Tesla-style minimal dark HUD. The renderer palette (the policy's training
# distribution) is NOT touched here -- only the web chrome around the MJPEG
# stream, so no domain shift is introduced. Near-black stage, cyan accents,
# a faint center crosshair, a live "TRAINING" pill. No fake telemetry: the
# CARLA training loop has no /metrics JSON endpoint, so we show chrome only
# (speed/reward live numbers live on :8100/:8200 where ml_sim serves them).
_VIEW_HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CARLA · LIDAR autopilot</title>
<style>
  :root{
    --bg:#0a0c10; --panel:#101318; --line:#1d2229;
    --fg:#e8edf2; --dim:#6b7480; --accent:#39d0d8;
    --ok:#39d8a0; --warn:#ff5a5a;
  }
  *{box-sizing:border-box}
  html,body{height:100%}
  body{margin:0;background:var(--bg);color:var(--fg);
       font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
       display:flex;flex-direction:column}
  .bar{display:flex;align-items:center;gap:12px;padding:10px 16px;
       background:var(--panel);border-bottom:1px solid var(--line);flex-wrap:wrap}
  .logo{font-size:13px;font-weight:600;letter-spacing:.14em}
  .logo .a{color:var(--accent)}
  .tag{font-size:11px;color:var(--dim);letter-spacing:.04em}
  .right{margin-left:auto;display:flex;gap:10px;align-items:center}
  .pill{font-size:10px;letter-spacing:.10em;padding:4px 11px;border-radius:99px;
        border:1px solid var(--line);color:var(--dim);display:flex;align-items:center;gap:7px}
  .dot{width:6px;height:6px;border-radius:50%;background:var(--accent);
       box-shadow:0 0 8px var(--accent);animation:pulse 1.8s ease-in-out infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
  .panes{display:flex;flex:1;min-height:0}
  .pane{display:flex;flex-direction:column;min-width:0;border-right:1px solid var(--line)}
  .pane:last-child{border-right:0}
  .pane.main{flex:1.6}
  .pane.signs{flex:1}
  .pane.flir{flex:1}
  .ptitle{display:flex;align-items:center;gap:8px;padding:7px 12px;
          background:var(--panel);border-bottom:1px solid var(--line);
          font-size:11px;letter-spacing:.08em}
  .ptitle .name{color:var(--accent);font-weight:600}
  .ptitle .tag{color:var(--dim)}
  .stage{flex:1;position:relative;background:#000;overflow:hidden;
         display:flex;align-items:center;justify-content:center;min-height:0}
  .stage img{width:100%;height:100%;object-fit:contain;image-rendering:auto}
  .cross{position:absolute;top:50%;left:50%;width:18px;height:18px;
         transform:translate(-50%,-50%);opacity:.30;pointer-events:none}
  .cross:before,.cross:after{content:"";position:absolute;background:var(--accent)}
  .cross:before{left:50%;top:0;width:1px;height:100%;transform:translateX(-50%)}
  .cross:after{top:50%;left:0;height:1px;width:100%;transform:translateY(-50%)}
  @media (max-width:760px){ .panes{flex-direction:column} .pane{border-right:0;border-bottom:1px solid var(--line)} }
  .foot{padding:8px 16px;background:var(--panel);border-top:1px solid var(--line);
        font-size:11px;color:var(--dim);letter-spacing:.03em;text-align:center}
</style></head><body>
  <div class="bar">
    <div class="logo">CARLA<span class="a"> · </span>LIDAR AUTOPILOT</div>
    <div class="tag">0.9.16 · PPO · MultiInputPolicy · LiDAR-BEV NatureCNN + RGB + state</div>
    <div class="right">
      <div class="pill"><span class="dot"></span>TRAINING</div>
    </div>
  </div>
  <div class="panes">
    <div class="pane main">
      <div class="ptitle"><span class="name">LIDAR</span><span class="tag">forward range · 64ch/100k · points ahead · MAIN</span></div>
      <div class="stage"><div class="cross"></div><img src="/lidar_fwd.mjpg" alt="lidar forward feed"></div>
    </div>
    <div class="pane signs">
      <div class="ptitle"><span class="name">RGB</span><span class="tag">signs / lights / lanes · annotated</span></div>
      <div class="stage"><img src="/video.mjpg" alt="rgb feed"></div>
    </div>
    <div class="pane flir">
      <div class="ptitle"><span class="name">FLIR</span><span class="tag">fake thermal · cars/peds HOT · semantic-seg -> IR</span></div>
      <div class="stage"><img src="/thermal.mjpg" alt="fake thermal feed"></div>
    </div>
    <div class="pane seg">
      <div class="ptitle"><span class="name">VEH-SEG</span><span class="tag">B/W per-class · GT actor projection · car/van/truck/bus/moto</span></div>
      <div class="stage"><img src="/seg.mjpg" alt="vehicle class segmentation feed"></div>
    </div>
  </div>
  <div class="foot">LIDAR forward · 64ch/100k pts/s · near=green far=red · RGB reads signs · 20 Hz · 5 Hz ctrl · fs3 · TL in obs</div>
</body></html>"""


class _FrameBuf:
    """Latest JPEG frame, lock-guarded. Fed by the env wrapper each step.

    Carries a generation counter so MJPEG consumers can dirty-flag (send only
    when the frame CHANGED) instead of re-uploading the same bytes every poll
    interval. At a ~1 Hz source the old unconditional re-send pushed ~25
    duplicate JPEGs/sec per pane over the WAN socket -- the ~180 KB send-queue
    backup seen on the remote-MacBook path. get() now returns (jpg, gen) so a
    consumer can skip an unchanged frame.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._jpg = None
        self._gen = 0

    def set(self, jpg: bytes):
        with self._lock:
            self._jpg = jpg
            self._gen += 1

    def get(self):
        with self._lock:
            return self._jpg, self._gen

    @property
    def gen(self):
        with self._lock:
            return self._gen


FRAME_BUF = _FrameBuf()
LIDAR_BUF = _FrameBuf()   # latest BEV-grid JPEG for the /lidar.mjpg web feed
LIDAR_FWD_BUF = _FrameBuf()  # latest FORWARD range-projection JPEG (normal-car view)
THERMAL_BUF = _FrameBuf()  # latest fake-FLIR JPEG for the /thermal.mjpg feed
SEG_BUF = _FrameBuf()     # B/W per-class vehicle-silhouette feed (/seg.mjpg) -- GT actor projection


# FAKE FLIR: CARLA CityObjectLabel id -> thermal intensity (0..255).
# Vehicles + pedestrians run HOT (engine/tyre + body heat -- exactly what a
# real FLIR sees), road/sky COOL. This is the sim 'cheat' for missing thermal
# hardware, the standard approach per the research literature.
_TL_INTENSITY = {
    4: 250,   # Pedestrians -- hottest (warm-bodied, FLIR-salient at night)
    10: 220,  # Vehicles -- engine/tyre heat
    18: 95,   # TrafficLight (a warm housing, not body heat)
    12: 58,   # TrafficSigns
    5: 52,    # Poles
    1: 46, 11: 46,        # Buildings / Walls
    2: 50, 17: 50, 15: 50,  # Fences / GuardRail / Bridge
    6: 62,   # RoadLines (slightly warmer than road -- paint retains heat)
    7: 38,   # Roads -- cool
    8: 46,   # Sidewalks
    9: 42,   # Vegetation
    22: 40, 14: 40,       # Terrain / Ground
    21: 30,  # Water
    13: 12,  # Sky -- coldest
}
_TL_DEFAULT = 35


def _render_thermal(seg_ids):
    """Semantic class-id frame (HxW uint8) -> fake-FLIR JPEG (INFERNO colormap:
    black->purple->red->yellow->white, the 'iron' palette a real FLIR uses)."""
    if seg_ids is None:
        return None
    try:
        intensity = np.full(seg_ids.shape, _TL_DEFAULT, dtype=np.uint8)
        for cid, val in _TL_INTENSITY.items():
            intensity[seg_ids == cid] = val
        # upscale to a displayable size; nearest keeps crisp class boundaries
        big = cv2.resize(intensity, (640, 320), interpolation=cv2.INTER_NEAREST)
        thermal = cv2.applyColorMap(big, cv2.COLORMAP_INFERNO)
        ok, jpg = cv2.imencode(".jpg", thermal, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpg.tobytes() if ok else None
    except Exception:
        return None


def _render_fwd_lidar(pts):
    """Perspective projection of forward lidar points -> JPEG, JET depth-colored
    (near=red, far=blue -- the standard lidar-scan look, like KITTI/comma). pts:
    (N,4) sensor frame x=forward/y=right/z=up. This is what a normal car's
    forward lidar shows -- points scattered ahead of the vehicle -- NOT a
    top-down map. The raw CARLA lidar sensor IS the source; CARLA has no
    built-in viewer, so we render its real points here."""
    if pts is None or getattr(pts, "size", 0) < 4:
        return None
    try:
        x = pts[:, 0]; y = pts[:, 1]; z = pts[:, 2]
        m = (x > 0.5) & (x < 60.0) & (np.abs(y) < 60.0) & (z > -3.0) & (z < 5.0)
        x, y, z = x[m], y[m], z[m]
        if x.size == 0:
            return None
        H, W, fx = 480, 640, 360.0
        u = (fx * y / x + W / 2.0).astype(np.int32)   # y -> horizontal px
        v = (fx * (-z) / x + H / 2.0).astype(np.int32)  # z up -> v up
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, x = u[ok], v[ok], x[ok]
        # depth image: 0..255 by range (near=255 so JET shows near=red after invert)
        depth = np.zeros((H, W), np.uint8)
        dval = np.clip((60.0 - x) / 60.0, 0, 1)   # near -> 1, far -> 0
        depth[v, u] = (dval * 255).astype(np.uint8)
        # thicken single-pixel hits so they survive JPEG and read as a scan
        depth = cv2.dilate(depth, np.ones((3, 3), np.uint8))
        colored = cv2.applyColorMap(depth, cv2.COLORMAP_JET)  # near=red, far=blue
        colored[depth == 0] = 0   # keep non-hit pixels pure black (no false blue)
        ok2, jpg = cv2.imencode(".jpg", colored, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpg.tobytes() if ok2 else None
    except Exception:
        return None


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
            self._serve_mjpeg(FRAME_BUF)
        elif self.path.startswith("/lidar_fwd"):
            self._serve_mjpeg(LIDAR_FWD_BUF)
        elif self.path.startswith("/lidar"):
            self._serve_mjpeg(LIDAR_BUF)
        elif self.path.startswith("/thermal"):
            self._serve_mjpeg(THERMAL_BUF)
        elif self.path.startswith("/seg"):
            self._serve_mjpeg(SEG_BUF)
        else:
            self.send_error(404)

    def _serve_mjpeg(self, buf: "_FrameBuf") -> None:
        """Stream a multipart MJPEG from a lock-guarded latest-JPEG buffer."""
        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=FRAME")
        self.end_headers()
        last_gen = -1
        while True:
            jpg, gen = buf.get()
            if jpg is None or gen == last_gen:
                # No new frame yet — short idle yield. There is NO
                # post-write sleep: the old time.sleep(0.05) after every
                # frame capped the stream at 20 FPS and dropped frames
                # (the liveview looked choppy at ~12 FPS). Now we serve
                # every frame the env produces, at the env's own ~15 Hz
                # step rate (the real ceiling — a frame only exists per
                # env step).
                time.sleep(0.01)
                continue
            last_gen = gen
            try:
                self.wfile.write(b"--FRAME\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return


def _start_view_server(port: int) -> None:
    """Start the MJPEG HTTP server in a daemon thread (idempotent-ish).

    The live view is NON-ESSENTIAL -- a busy/unreleased port (e.g. a
    just-killed prior PPO whose socket is in TIME_WAIT, or a stale listener)
    must NEVER crash training. On bind failure we log + skip: training
    continues without the web view. Retries briefly first in case the prior
    process is still releasing the socket.
    """
    import socketserver
    last_err = None
    for _ in range(5):
        try:
            httpd = ThreadingHTTPServer((VIEW_HOST, port), _ViewHandler)
            break
        except OSError as e:  # EADDRINUSE etc.
            last_err = e
            time.sleep(1.0)
    else:
        print(f"== WARN: live view port {port} unavailable ({last_err}); "
              f"training continues WITHOUT the web view.")
        return
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    print(f"== live view on  http://localhost:{port}  (open in a browser)")


def _make_image_state_wrapper():
    """Build the wrapper lazily (import gymnasium at call time)."""
    import gymnasium as gym
    from gymnasium import spaces
    from annotate import Annotator   # ground-truth overlay for the live feed

    class CameraStateToImage(gym.ObservationWrapper):
        """Dict{camera:(S,H,W,3), lidar:(S,G,G), state:(12,)}
        -> Dict{image:(H,W,S*3), lidar:(G,G,S), state:(12,)}.

        Reshapes the frame-stacked camera + lidar BEV into channels-last
        images so CnnPolicy/CombinedExtractor can convolve over EACH: a
        NatureCNN on the RGB (signs/lanes/lights) and a SEPARATE NatureCNN on
        the lidar BEV (geometry/obstacles -- the MAIN branch), plus an MLP on
        the state (incl. the one-hot traffic-light signal). Float32 lidar is
        already 0..1 so CombinedExtractor's /255 uint8-normalize is skipped
        for it (uint8 RGB is still normalized as usual).
        """

        def __init__(self, env: gym.Env) -> None:
            super().__init__(env)
            cam_space = env.observation_space["camera"]   # (S, H, W, 3)
            s, h, w, c = cam_space.shape
            self._s, self._h, self._w, self._c = s, h, w, c
            obs = {
                "image": spaces.Box(
                    low=0, high=255, shape=(h, w, s * c), dtype=np.uint8
                ),
                "state": env.observation_space["state"],
            }
            # lidar BEV (the MAIN observation) -> channels-last (G, G, S) uint8
            if "lidar" in env.observation_space.spaces:
                lspace = env.observation_space["lidar"]   # (S, G, G) uint8
                ls, g = lspace.shape[0], lspace.shape[1]
                self._ls, self._g = ls, g
                obs["lidar"] = spaces.Box(
                    low=0, high=255, shape=(g, g, ls), dtype=np.uint8
                )
            else:
                self._ls = 0
                self._g = 0
            self.observation_space = spaces.Dict(obs)
            # lazy ground-truth annotator (built on first obs, once the env's
            # _ego/_tl_actors are set at reset). False once it fails -> off.
            self._annotator = None
            self._anno_step = 0
            # GT-annotation diagnostic surfaced to the HUD: how many traffic-
            # light boxes the ground-truth overlay found this frame ("?" = not
            # yet run, "ERR:<Exc>" = frame()/draw() threw -> no GT boxes at
            # all, only the YOLO dashed overlay remains). Lets us tell at a
            # glance whether the reliable server-truth TL boxes are actually
            # rendering (the user's "doesn't recognise red lights" complaint).
            self._gt_tl = "?"
            self._gt_anno_err = None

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
                # --- ground-truth annotation overlay -------------------
                # Project CARLA actor bboxes (traffic lights by state, stop/
                # yield/speed signs, stop-line, vehicles, peds, obstacles)
                # onto the display frame via pinhole. The cam mount
                # (x=2.0,z=1.4,pitch=0) matches the obs cam EXACTLY, so the
                # projected boxes line up with the pixels. Annotator.frame()
                # reads env._ego/_tl_actors/_sign_actors (one-step-stale is
                # fine for a display). Throttled to every 2nd obs to keep the
                # CARLA RPC cost off the critical path; the buffer holds the
                # last annotated JPEG between refreshes.
                env = self.env
                bgr = None
                self._anno_step += 1
                do_anno = (getattr(env, "cfg", {}).get("annotate_feed", True)
                           and self._annotator is not False
                           and (self._anno_step % 2 == 1))
                if do_anno:
                    if self._annotator is None:
                        try:
                            self._annotator = Annotator(env)
                            self._annotator.W = 640   # project into display frame
                            self._annotator.H = 320
                        except Exception:
                            self._annotator = False
                    if self._annotator:
                        try:
                            anns = self._annotator.frame()
                            # stash the GT traffic-light count + clear any
                            # prior error, for the HUD readout below.
                            self._gt_tl = sum(
                                1 for a in anns if a.kind == "light")
                            self._gt_anno_err = None
                            bgr = self._annotator.draw(big, anns)  # RGB->BGR
                            self._draw_hud(bgr, env)
                            # also overlay YOLO traffic-light reads if the
                            # vision reader client is wired on this env.
                            self._draw_yolo_tl(bgr, env)
                        except Exception as _e:
                            self._gt_anno_err = type(_e).__name__
                            bgr = None
                if bgr is None:
                    bgr = big[:, :, ::-1]
                ok, jpg = cv2.imencode(".jpg", bgr,
                                       [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    FRAME_BUF.set(jpg.tobytes())
            except Exception:
                pass

            out = {"image": img, "state": obs["state"].astype(np.float32)}
            if self._ls:
                lid = obs["lidar"]                     # (S, G, G) uint8
                # (S,G,G) -> (G,G,S) channels-last for the lidar NatureCNN
                out["lidar"] = np.ascontiguousarray(
                    np.transpose(lid, (1, 2, 0))
                )
                # tap the latest BEV into the live-view buffer as a cyan-on-
                # black map (Tesla palette). Ego = center crosshair (drawn in
                # the page, not the image). Upscale nearest: the grid IS the
                # data, bilinear would invent occupancy that isn't there.
                try:
                    bev = lid[-1]                      # (G, G) uint8 0..255
                    vis = np.clip(bev, 0, 255)
                    cyan = np.array([216, 208, 57], dtype=np.uint8)  # BGR #39d0d8
                    bgr = (vis[:, :, None].astype(np.float32) / 255.0
                           * cyan).astype(np.uint8)
                    big = cv2.resize(bgr, (480, 480),
                                     interpolation=cv2.INTER_NEAREST)
                    ok, ljpg = cv2.imencode(".jpg", big,
                                            [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        LIDAR_BUF.set(ljpg.tobytes())
                except Exception:
                    pass
                # FORWARD-facing lidar range view (normal-car style: points
                # projected ahead, near=green/far=red). The env stashes the
                # raw forward-hemisphere pts each BEV build; render here.
                try:
                    fwd = _render_fwd_lidar(LIDAR_FWD_PTS[0])
                    if fwd:
                        LIDAR_FWD_BUF.set(fwd)
                except Exception:
                    pass
            # FAKE FLIR thermal render from the semantic-seg class-id frame.
            try:
                seg = getattr(self.env, "_latest_seg", None)
                th = _render_thermal(seg)
                if th:
                    THERMAL_BUF.set(th)
            except Exception:
                pass
            # B/W per-class vehicle silhouette (ground-truth actor projection).
            # Zero extra camera: reuses the obs-cam intrinsics to project each
            # vehicle's bbox to a 2D rect, filled per-class gray on black. The
            # YOLO side-by-side + disagreement layer is phase 2 (/seg vs :8101).
            try:
                bw = self.env._render_vehicle_seg(320, 160)
                if bw is not None:
                    ok, sjpg = cv2.imencode(".jpg", bw,
                                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok:
                        SEG_BUF.set(sjpg.tobytes())
            except Exception:
                pass
            return out

        def _draw_hud(self, bgr, env):
            """Speed / active limit / red-light / junction HUD strip on the
            display frame. Read-only on env stashes (one-step-stale is fine
            for a display, never touches the policy obs)."""
            try:
                vel = env._ego.get_velocity()
                spd = float((vel.x * vel.x + vel.y * vel.y) ** 0.5)
            except Exception:
                spd = -1.0
            lim = getattr(env, "_active_speedlim", None)
            red = bool(getattr(env, "_tl_focus_red", False))
            rdist = float(getattr(env, "_tl_focus_dist", 0.0) or 0.0)
            nj = bool(getattr(env, "_near_junction", False))
            txt = f"spd {spd:4.1f} m/s"
            if lim is not None:
                txt += f"  LIM {lim:.0f}"
            if nj:
                txt += "  JCT"
            col = (255, 255, 255)
            if red:
                txt += f"  RED {rdist:.0f}m"
                col = (0, 0, 255)
            # GT-annotator diagnostic: solid server-truth TL box count (or the
            # exception that killed the overlay -> "no GT boxes" root cause).
            gt = getattr(self, "_gt_tl", "?")
            err = getattr(self, "_gt_anno_err", None)
            if err:
                txt += f"  GT:TL=ERR:{err}"
                col = (0, 0, 200)
            else:
                txt += f"  GT:TL={gt}"
            cv2.rectangle(bgr, (0, 0), (640, 22), (0, 0, 0), -1)
            cv2.putText(bgr, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, col, 1, cv2.LINE_AA)

        def _draw_yolo_tl(self, bgr, env):
            """Overlay the COCO vision detections (DASHED boxes so they're
            distinguishable from the solid ground-truth boxes): cars cyan,
            peds lime, stop-signs white, traffic-lights by read state. Draws
            everything the pre-trained YOLO sees -- the honest 'read from
            pixels' layer vs ground-truth. No reader / no dets -> no-op."""
            dets = getattr(env, "_yolo_tl_dets", None)
            if not dets:
                return
            # COCO class -> (label, BGR colour)
            CLS = {
                "person":      ("ped", (0, 255, 100)),
                "car":         ("car", (255, 255, 0)),
                "truck":       ("truck", (255, 255, 0)),
                "bus":         ("bus", (255, 255, 0)),
                "stop sign":   ("STOP", (255, 255, 255)),
                "traffic light": ("TL", (0, 255, 255)),
            }
            for d in dets:
                try:
                    x1, y1, x2, y2 = d["bbox"]
                    cls = d.get("cls", "?")
                    state = d.get("state")
                    if cls == "traffic light" and state:
                        col = {"red": (0, 0, 255), "yellow": (0, 200, 255),
                               "green": (0, 220, 0)}.get(state, (0, 255, 255))
                        lbl = f"TL:{state}"
                    else:
                        lbl, col = CLS.get(cls, (cls[:4], (0, 255, 255)))
                    # dashed top edge (vision-marker) + thin solid rect
                    for ux in range(int(x1), int(x2), 6):
                        cv2.line(bgr, (ux, int(y1)), (ux + 3, int(y1)), col, 2)
                    cv2.rectangle(bgr, (int(x1), int(y1)), (int(x2), int(y2)),
                                  col, 1)
                    cv2.putText(bgr, lbl, (int(x1), max(8, int(y2) + 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                                cv2.LINE_AA)
                except Exception:
                    pass

    return CameraStateToImage


def _make_demo_assist_action_wrapper():
    """Build the demo-assist ActionWrapper lazily (import gymnasium at call time).

    Replicates view_policy.py's launch-crutch + crash-safe cruise VERBATIM
    (view_policy.py:408-466) so train_sb3 drives like the good demo WHILE PPO
    learns -- the user's 2026-10-24 request: "literally the demo but TURNED
    INTO A TRAINING NOTHING TOUCHED BUT JUST TRAINING".

    Applied between policy.sample and env.step: the policy's OWN sampled action
    is what PPO stores the log_prob for; this only transforms what reaches the
    wheels. The crutch floors throttle / zeros brake at low speed (masks the BC
    brake-stall -- exactly what makes the demo drive) and the cruise PI-boosts
    throttle toward 9/6 m/s on a clear road. The env's internal shields (ON by
    default, same as view_policy) re-brake/steer for hazards after this.

    HONEST CAVEAT: crutch+cruise+shields mutate the action before the wheels ->
    executed != sampled on those steps. This is assisted/shielded RL, NOT the
    no-learning demo (gradient updates ARE on; the policy IS optimized on the
    majority of steps where nothing fires -- car moving + not clear-road + no
    junction/red). Low-speed throttle is crutch-locked (can't learn it) until
    the crutch is weaned (a Phase-later concern). See [[carla-cold-start-stall-fix]],
    [[carla-pre-imitation-baseline]].
    """
    import gymnasium as gym

    class DemoAssistActionWrapper(gym.ActionWrapper):
        """launch-crutch + crash-safe cruise, ported from view_policy.run_env."""

        def __init__(self, env, base_env):
            super().__init__(env)
            # reach through the wrapper chain to the CarlaRLEnv for the live
            # speed / obstacle / junction / red-light / speedlimit reads.
            self._base = base_env

        def action(self, action):
            a = np.array(action, dtype=np.float32).copy()
            # speed (m/s)
            try:
                v = self._base._ego.get_velocity()
                spd = float((v.x * v.x + v.y * v.y + v.z * v.z) ** 0.5)
            except Exception:
                spd = 0.0
            # forward obstacle clear distance (m)
            try:
                obs_d = float(self._base._forward_obstacle_distance())
            except Exception:
                obs_d = float("inf")
            nj = bool(getattr(self._base, "_near_junction", False))
            red = bool(getattr(self._base, "_tl_focus_red", False))

            # ---- LAUNCH CRUTCH (always on, low speed): zero a co-pressed
            # brake (brake torque > engine torque at 0 rpm -> idle-stall) +
            # floor the throttle so it gets off the line instead of the BC's
            # crawl. Shields re-brake if there's a real reason. ----
            if spd < 2.0:
                if float(a[2]) > 0.05 and float(a[1]) > 0.10:
                    a[2] = 0.0
                if float(a[1]) < 0.40:
                    a[1] = 0.40

            # ---- CRASH-SAFE CRUISE: ONE target (~9 m/s straight, 6 m/s with
            # traffic 12-20 m ahead), eased in curves via steer-anticipation;
            # 0 (-> policy + shields) when following close / junction / red.
            # Curve-brake if moving + over the curve-adjusted target. ----
            steer_abs = abs(float(a[0]))
            curve_factor = float(np.clip(1.0 - 2.2 * steer_abs, 0.35, 1.0))
            clear20 = (obs_d > 20.0) and (not nj) and (not red)
            clear12 = (obs_d > 12.0) and (not nj) and (not red)
            if clear20:
                target = 9.0 * curve_factor
            elif clear12:
                target = 6.0 * curve_factor
            else:
                target = 0.0
            if target > 0.0:
                boost = float(np.clip(0.6 * (target - spd), 0.0, 1.0))
                if boost > float(a[1]):
                    a[1] = boost
                if spd > 5.0 and spd > target + 1.5:
                    a[1] = 0.0
                    a[2] = np.float32(max(float(a[2]), 0.5))
            return a

    return DemoAssistActionWrapper


LOG_STD_MAX = -0.5   # action log_std hard cap -> throttle/brake std <= 0.607.
                    # 2026-10-24 COLD-START ESCAPE L2: -1.0/std=0.368 was NOT
                    # enough -- 3hr live confirmed brake MEAN still saturated
                    # ~1.0 ("both pedals"), ~1% escape-samples/step too rare to
                    # build speed OR shift the mean (stuck-advantage: 99% of
                    # episodes stall at speed 0 -> ~0 reward variance -> ~0
                    # gradient -> mean never moves). -0.5/std=0.607 takes
                    # brake-escape P(<0.1|mean=1.0) ~1% -> ~7% -> car reliably
                    # moves -> earns k_progress -> mean pulls down -> positive
                    # feedback. Steer untouched (STEER_LOG_STD_MAX=-3.0/std
                    # 0.050, anti-swerve). ClampStdCallback hard-ceils every
                    # step -> no std-blowup (that was STEER-only anyway).
                    # Re-tighten toward -1.0 then -2.5 once driving. ONE lever
                    # per user methodology (no bundled curriculum change).
                    # 2026-10-23 COLD-START ESCAPE L1: was -2.5/std=0.082. On solo
                    # PPO training (shields off) the BC'd routecbc policy slams
                    # full brake at spawn (brake MEAN saturates ~1.0 -> samples
                    # clip to 1.00) and NEVER releases it: with mean ~1.0 and
                    # std 0.082, brake samples 0.92-1.0 -> can never sample a low
                    # brake -> car never moves -> idle-TERM @~105 -> no rollout
                    # -> no learning (the cold-start stall-loop). Raising to
                    # -1.0/std=0.368 lets ~9% of brake samples fall <0.5 and
                    # ~1.5% <0.1 -> ~60 escape-samples per 4096-step rollout ->
                    # when one yields movement + k_progress/k_survival reward ->
                    # positive advantage -> brake MEAN shifts down -> escapes.
                    # This caps ONLY throttle/brake (ls[1]/ls[2] per-step via
                    # ClampStdCallback, lines 709-710); STEER stays at
                    # STEER_LOG_STD_MAX=-3.0/std=0.050 below -- the anti-swerve
                    # cap is UNTOUCHED (swerve is a steer phenomenon; throttle/
                    # brake noise doesn't cause lateral swerve). Safe vs the
                    # 2026-10-05 std-blowup (that was STEER, driven by
                    # ent_coef=0.01+n_steps=2048; now ent_coef=0.001+n_steps=4096
                    # + per-step clamp = hard ceiling; std still contracts freely
                    # under ent_coef=0.001 as PPO learns). Re-tighten toward -2.5
                    # once movement is established. Per-action std (loose
                    # throttle/brake, tight steer) -- the real fix.
# DONE 2026-10-15: log_std is already a
    # per-dim vector [steer, throttle, brake], so ClampStdCallback clamps
    # steer tighter than throttle/brake (STEER_LOG_STD_MAX below) -- no
    # custom distribution needed.

STEER_LOG_STD_MAX = -2.0   # steer-only cap -> std <= 0.135 (2026-11-26: was
                            # -3.0/std 0.050, the anti-swerve cap). RAISED
                            # because the flat-87%-crash audit (3 subagents)
                            # proved the policy goes STRAIGHT at every junction
                            # (mean steer -0.006, 96.6% |steer|<0.10) and can
                            # NEVER sample a sharp turn (0.14% rate) -> it cannot
                            # discover the turning behavior that earns
                            # route_complete_bonus. std=0.135 gives 2.6%
                            # |steer|>0.3 samples -> enough turn exploration.
# 2026-11-26: the cap alone was NOT binding -- PPO contracted its OWN steer std
# to 0.028 (below the 0.050 cap) under ent_coef=0.001 + flat advantages, and the
# max-only clamp had no floor to stop the collapse. The floor below PINS std at
# 0.135 every step, guaranteeing exploration. REMOVE THE FLOOR (keep the cap)
# once the crash rate drops below ~50% -- persistent 0.135 noise would block
# fine-steer convergence later. Swerve-return risk is LOW under shields-off
# (honest -132 crash penalty penalizes swerve-crashes; ent_coef 0.001 not 0.01;
# per-step clamp still caps the ceiling).
STEER_LOG_STD_MIN = -2.0   # steer-only FLOOR -> std >= 0.135. Pins exploration
                           # so the policy can sample turns. See note above.


class ClampStdCallback(BaseCallback):
    """Hard cap on action log_std so exploration noise can't re-inflate the
    training-feed swerve.

    PPO's clip + high EV (small advantages) make log_std contract only very
    slowly under the reward gradient -- std sat pinned at exactly 0.368 for
    20k+ steps after the ent_coef=0.001 + cranked-swerve changes. This clamps
    log_std every step so the noise cap holds *during* training, not just at
    load. The mean is free to learn; only the exploration amplitude is bounded.
    """

    def __init__(self, log_std_max: float, verbose: int = 0):
        super().__init__(verbose)
        self.log_std_max = log_std_max

    def _on_step(self) -> bool:
        # PER-ACTION clamp (2026-10-15): action order is [steer, throttle,
        # brake]. Steer -> STEER_LOG_STD_MAX (-2.0, std 0.135, allows turn
        # exploration) AND STEER_LOG_STD_MIN (-2.0) FLOOR -- the max-only
        # clamp let std collapse to 0.028 under ent_coef=0.001, blocking all
        # turn exploration (the flat-87%-crash root cause, 2026-11-26). The
        # floor pins std=0.135 so the policy can sample sharp turns; remove the
        # floor once crash rate < ~50%. throttle/brake -> log_std_max (-2.5,
        # std 0.082, preserve brake discovery).
        with th.no_grad():
            ls = self.model.policy.log_std.data
            if ls.shape[0] >= 3:
                ls[0].clamp_(min=STEER_LOG_STD_MIN, max=STEER_LOG_STD_MAX)
                ls[1].clamp_(max=self.log_std_max)
                ls[2].clamp_(max=self.log_std_max)
            else:
                ls.clamp_(max=self.log_std_max)
        return True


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
    ap.add_argument("--num-vehicles", type=int, default=0,
                    help="traffic count (CURRICULUM: start at 0 so the policy "
                         "learns to not-crash / lane-keep on an empty road "
                         "first; ramp up later by resuming with --num-vehicles 5 "
                         "--resume <ckpt>. Traffic doesn't change obs/action "
                         "spaces, so resuming with more is safe.)")
    ap.add_argument("--num-walkers", type=int, default=0)
    ap.add_argument("--num-obstacles", type=int, default=0,
                    help="random static roadwork/debris props scattered on lanes "
                         "(cones/barriers/debris). Trains the agent to see and "
                         "steer around unexpected lane obstructions from the "
                         "lidar BEV. Safe to add on --resume (no obs/action change).")
    ap.add_argument("--resume", default=None,
                    help="path to a saved .zip to resume training from")
    ap.add_argument("--no-stop", action="store_true",
                    help="disable the auto-stop callback (use on resume to "
                         "train straight through past the 1/1000 target)")
    ap.add_argument("--stop-rate", type=float, default=1.0 / 1000,
                    help="crash/step rate at which StopOnCrashRate halts "
                         "(default 1/1000). Tighten on resume to push further.")
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="PPO learning rate (default 3e-4 = fresh-train). "
                         "On --resume of a CONVERGED policy, 3e-4 is too "
                         "aggressive -> value_loss spikes, explained_variance "
                         "collapses, reward degrades past the peak (the "
                         "post-peak trap). Drop to ~3e-5 to fine-tune stably.")
    ap.add_argument("--vf-coef", type=float, default=0.5,
                    help="value-function loss coefficient (SB3 default 0.5). "
                         "Bump to 1.0 when the value net can't fit a new sparse/"
                         "shaped reward -> EV collapses near 0 / goes negative, "
                         "value_loss stays elevated, reward plateaus because "
                         "PPO's advantages are noise. 2x weight lets the value "
                         "net catch up to the new reward shape so advantages "
                         "become meaningful and learning resumes. The red-light "
                         "stop/penalty signal is episodic+sparse (a few steps "
                         "per episode), which the default 0.5 under-fits.")
    ap.add_argument("--n-epochs", type=int, default=10,
                    help="PPO epochs per rollout (SB3 default 10). Bump to 15 "
                         "when the value net STILL can't fit a sparse/shaped "
                         "reward even after vf_coef is raised -> EV oscillates "
                         "0.25/-0.07 every iter (alternating fit/fail), "
                         "value_loss spikes on the fail iters, reward slips "
                         "back toward the plateau. 50% more SGD epochs/update "
                         "lets the value net converge to a stable fit so EV "
                         "stops oscillating and advantages stay meaningful. "
                         "Risk: overfitting the current batch -> only go to 15, "
                         "not higher.")
    ap.add_argument("--ckpt-dir", default="./checkpoints",
                    help="checkpoint output dir. Use a SEPARATE dir for a "
                         "different architecture (e.g. ./checkpoints_lidar) "
                         "so it never overwrites a prior run's checkpoints.")
    ap.add_argument("--ckpt-prefix", default="ppo_carla",
                    help="checkpoint filename prefix (e.g. ppo_lidar for the "
                         "LiDAR run so files don't collide with ppo_carla_*).")
    ap.add_argument("--use-route", action="store_true", default=False,
                    help="build the env with use_route=True (13-state/653) so a "
                         "route-BC checkpoint (ppo_lidar_routecbc.zip) resumes with "
                         "a matching 653 obs space. Default False (12-state/652, "
                         "the lane-follow PPO). Inert until passed -> safe for the "
                         "running 652 PPO; only flipped for the 653 route resume.")
    ap.add_argument("--cold-start-reinit", action="store_true", default=False,
                    help="COLD-START ROOT FIX: zero the throttle/brake rows of "
                         "action_net[-1] and bias drive-forward (thr +2.0 / brk "
                         "-2.0) on load -> car DRIVES from spawn instead of "
                         "brake-saturating. Kills the BC brake-saturated MEAN at "
                         "the source (the std lever alone can't break a saturated "
                         "mean). Steer row 0 + bias UNTOUCHED (BC lane-follow "
                         "preserved); feature extractor + value net untouched. "
                         "OFF by default -> auto-recycles do NOT fire it (std-alone "
                         "gets a fair test); flip on only if a landed gradient "
                         "fails to shift the brake mean off saturation.")
    ap.add_argument("--demo-assist", action="store_true", default=False,
                    help="DEMO-AS-TRAINING (2026-10-24, user: 'literally the demo "
                         "but TURNED INTO A TRAINING NOTHING TOUCHED BUT JUST "
                         "TRAINING'): build the env EXACTLY like view_policy.py "
                         "-- safety supervisor ON, every env shield ON (defaults), "
                         "coco off (matches demo --no-coco) -- AND wrap it with "
                         "DemoAssistActionWrapper, the verbatim port of "
                         "view_policy's launch-crutch + crash-safe cruise "
                         "(view_policy.py:408-466) applied between policy.sample "
                         "and env.step. So the car drives like the good demo "
                         "(crutch masks the BC brake-stall) WHILE PPO learns. "
                         "Honest caveat: assisted/shielded RL -- executed != "
                         "sampled on crutch/cruise/shield steps (NOT the no-"
                         "learning demo; gradient updates ARE on). Do NOT combine "
                         "with --cold-start-reinit (the crutch handles the stall; "
                         "reinit would destroy the good routecbc throttle/brake "
                         "prior the user wants untouched).")
    args = ap.parse_args()

    # ── DEMO-AS-TRAINING (--demo-assist): replicate view_policy.py's exact env
    # config so the car drives like the good demo WHILE PPO learns. The
    # supervisor + every env shield ON (CarlaRLEnv defaults, same as the demo
    # which passes none of the shield kwargs), coco off (matches demo
    # --no-coco), fake_flir off (render-only thermal pane -- doesn't touch the
    # policy obs or driving; off for training throughput). Plus the
    # DemoAssistActionWrapper applies the launch-crutch + crash-safe cruise
    # (view_policy.py:408-466) between policy.sample and env.step -- the
    # crutch masks the BC brake-stall, exactly what makes the demo drive.
    # Do NOT combine with --cold-start-reinit: the crutch handles the stall
    # and reinit would destroy the good routecbc throttle/brake prior. The
    # user wants the demo untouched, just training. Honest caveat:
    # assisted/shielded RL -- executed != sampled on crutch/cruise/shield
    # steps (gradient updates ARE on; this is NOT the no-learning demo).
    if getattr(args, "demo_assist", False):
        if getattr(args, "cold_start_reinit", False):
            print("== ABORT: --demo-assist and --cold-start-reinit are mutually "
                  "exclusive (the crutch handles the stall; reinit destroys the "
                  "good routecbc throttle/brake prior). Pick one.")
            return 1
        base = CarlaRLEnv(
            map_name=args.map, num_vehicles=args.num_vehicles,
            num_walkers=args.num_walkers, num_obstacles=args.num_obstacles,
            # frame_skip=1 to MATCH THE DEMO (view_policy uses 1) -- "nothing
            # touched". frame_skip=4 made each 2048-step rollout = 8192 ticks
            # ~= 20+ min on Town10HD-dense -> the first rollout could NOT beat
            # the supervisor's 1200s (20min) stall threshold -> STALLED recycle
            # before any total_timesteps/checkpoint landed -> infinite recycle
            # loop, no learning. frame_skip=1 -> rollout ~= 2048 ticks ~= 6 min
            # -> beats the threshold -> rollout completes -> learns. It's also
            # ~3x more gradient updates per wall-hour (frame_skip=4 burns 4x
            # ticks/step for the SAME update). The policy was trained at fs=4,
            # but the demo PROVED fs=1 + shields is stable (view_policy.py:349),
            # and PPO re-adapts. Shields+crutch smooth the 20 Hz action.
            frame_skip=1, obs_width=160, obs_height=80,
            use_route=args.use_route,
            safety_supervisor=True,      # demo: ON (same as view_policy)
            coco_perception=False,       # demo --no-coco: matches
            fake_flir=False,             # render-only; off for throughput
            sign_reader_yolo=False,      # demo: no sign reader
            # DURABLE episode-termination log (2026-11-18): co-located with
            # checkpoints (NOT /tmp) so it survives recycles + log truncation.
            # Records every crash/offroad/idle/success/max_steps end with the
            # cumulative num_timesteps -- makes "zero crashes over 200M"
            # auditable. Collisions previously terminated SILENTLY.
            episode_log_path=os.path.join(args.ckpt_dir, "episode_log.jsonl"),
            # NO shield kwargs -> CarlaRLEnv defaults (all ON), identical to
            # view_policy.py which passes none of them.
        )
        Wrap = _make_image_state_wrapper()
        Assist = _make_demo_assist_action_wrapper()
        env = Assist(Wrap(base), base)
        print("== DEMO-AS-TRAINING: safety_supervisor + all env shields ON "
              "(defaults) + DemoAssistActionWrapper (launch-crutch + cruise, "
              "verbatim from view_policy). Car drives like the demo; PPO "
              "learns. [assisted/shielded RL -- not the no-learning demo.]")
    else:
        base = CarlaRLEnv(
            map_name=args.map, num_vehicles=args.num_vehicles,
            num_walkers=args.num_walkers, num_obstacles=args.num_obstacles,
            # frame_skip=1 (2026-11-20): was 4 -- the ORIGINAL shields-off mode.
            # frame_skip=4 made each 2048-step rollout = 8192 ticks ~= 20-40 min
            # -> exceeded the supervisor's FIRST_ITER_GRACE -> STALLED recycle
            # before any iteration/checkpoint landed -> infinite recycle, no
            # learning (this is exactly what drove the 2026-10-25 switch to
            # --demo-assist + frame_skip=1). Now shields-OFF training uses
            # frame_skip=1 too: rollout ~= 2048 ticks ~= 6 min -> beats the
            # grace -> learns. ~3x more gradient updates per wall-hour as well.
            frame_skip=1,
            use_route=args.use_route,
            # Safety supervisor OFF during PPO training. The 70M-step policy already
            # learned crash-avoidance via the reward signal; the supervisor was
            # overriding it into repeated deadlocks (R1 at hill crests / junction
            # corners, R3 at stuck CARLA reds) -- each a SOTIF case where the safety
            # rule itself introduced the stall. With it off, crashes feed the reward
            # honestly and the policy learns from them (ep_len may dip on crashes,
            # then climbs). The supervisor CODE (safety_supervisor.py + SAFETY_CASE.md
            # + the stale-red/cone fixes) stays as the finished-package fail-safe
            # layer; it's just not active during training. Flip True to use it (e.g.
            # in view_policy.py for a supervised demo).
            safety_supervisor=False,
            # COCO pre-trained YOLO perception OFF for training (2026-10-23). Was
            # True, but the per-step YOLO inference (or its failing-HTTP retry when
            # the coco server is down) costs ~660 ms/step -> a 4096-step rollout
            # takes ~45 min -> exceeds the 1800s FIRST_ITER_GRACE -> the supervisor
            # NO_FIRST_ITER-recycles before any iteration completes -> NO LEARNING.
            # coco is a DEMO/eval feature (vision "read from pixels"); for TRAINING
            # it is redundant: the traffic-light signal (red=1 rdist=...) already
            # reaches the policy via CARLA GROUND-TRUTH (latched TL actor by id),
            # and sign slots are secondary. Turn back ON (e.g. view_policy demo or a
            # vision-perception RL experiment) by setting True here + flipping the
            # coco args. Turning it off drops step time ~660 ms -> ~50-100 ms.
            coco_perception=False,
            # FAKE FLIR OFF in training. The semantic-seg flir_cam + cv2 thermal
            # encode is DEMO-ONLY (the /thermal.mjpg "IR" pane); it renders a full
            # 640x320 segmentation camera + drains + cvtColormap EVERY step for a
            # feed the training loop never reads -> pure wall-clock waste at the
            # 7 fps CARLA-render bottleneck (GPU is ~17% util / PPO ~514 MiB, so
            # this is sensor-bound, not compute-bound). view_policy.py (the demo)
            # keeps fake_flir=True for the pitch's 3-pane feed. Turning it off here
            # roughly halves the per-step camera renders -> faster rollouts.
            fake_flir=False,
            # ── TRAINING MODE (2026-10-22): make the policy ACTUALLY LEARN, not be a
            # demo with gradients. The env-internal shields (route-follow,
            # obstacle-avoid, lane-keep, tc red-stop, emergency-slam) + the steer
            # post-processing (deadband, policy_steer_cap, steer rate-limiter, IIR
            # low-pass, steer_global_cap) all MUTATE the action between the policy's
            # sample and the wheels -> executed != sampled. PPO assumes the action
            # it sampled is the action that ran; when a shield overwrites steer at
            # every junction (route-follow SETS action[0]) the reward is attributed
            # to an action the policy didn't take -> biased, decoupled gradients ->
            # the policy can never learn turns/centering/avoidance. It stays a
            # "demo with gradients" -- exactly the "STILL A DEMO" failure.
            #
            # Fix: turn the driving + steer-mutating shields OFF here so the
            # policy's own sampled action reaches the wheels VERBATIM. Verified
            # executed==sampled: with steer_rate=2.0 (>= max |Δ|=2) the rate-limit
            # never binds (rl_target = raw), with steer_smooth=1.0 (α=1) the IIR is
            # off (applied = rl_target = raw), and the deadband/policy_steer_cap/
            # steer_global_cap all skip via their existing `> 0.0` guards when
            # passed 0.0. The policy then learns SOLO via the reward penalties that
            # already exist for every behaviour: k_red_run(12)+red_stop_bonus(1.5)
            # for reds, k_lane_dev(3.5/m)+k_centering(+2) for lane-keeping,
            # k_headway(0.45)+collision(80) for obstacle avoidance, route_complete
            # _bonus(50) for junction turns, k_steer_jitter(0.6)+k_steer_jerk(3.0)
            # for smooth steering, k_fast/k_idle for speed, offroad(100) terminal.
            #
            # The safety-veto shields (emergency-slam, tc red-stop) are ALSO off
            # here -> the policy is never bailed out of a crash/red-run; it pays
            # the full penalty and learns. Start the resume with --num-vehicles 0
            # (curriculum, the train_sb3 default): no cross-traffic to T-bone while
            # red-stopping is still unlearned. Ramp traffic once ep_len + red-stop
            # rate stabilise. view_policy.py (the demo) passes NONE of these -> it
            # keeps every shield ON for the smooth supervised feed. Flip any back
            # to True/0.07/0.45/0.6/0.30/0.35 to re-enable a shield for a shielded-RL
            # experiment (e.g. keep tc_shield True to avoid red-run carnage under
            # heavy traffic).
            route_follow_shield=False,     # policy learns turns via route_complete_bonus + route_advance_bonus
            obstacle_avoid_shield=False,   # policy learns avoidance via k_headway + collision
            lane_keep_shield=False,        # policy learns centering via k_lane_dev + k_centering
            traffic_control_shield=False,  # policy learns red-stopping via k_red_run + red_stop_bonus
            emergency_brake_shield=False,  # no imminent-collision brake override; collision(80) terminal teaches
            # 2026-11-27: MISSED by the original shields-off switch. Default True
            # -> mutated throttle/brake at every junction approach (speed>
            # junction_speed_cap 3 m/s) -> DECOUPLED GRADIENTS at junctions (the
            # crash locus) AND made k_junction_fast a dead term (shield clamps
            # speed before the reward fires). This is the missing piece that
            # unblocks junction learning + activates the k_junction_fast=1.0 fix.
            junction_speed_shield=False,  # policy learns junction speed via k_junction_fast + collision
            steer_deadband=0.0,            # don't zero the policy's small steers (breaks executed==sampled)
            policy_steer_cap=0.0,          # `>0.0` guard skips -> no cap on raw policy steer
            steer_global_cap=0.0,          # `>0.0` guard skips -> no final-wheel cap
            steer_rate=2.0,                # >= max |Δ|=2 -> rate-limit never binds -> rl_target = raw
            steer_smooth=1.0,              # α=1 -> IIR off -> applied = rl_target = raw
            episode_log_path=os.path.join(args.ckpt_dir, "episode_log.jsonl"),
        )
        Wrap = _make_image_state_wrapper()
        env = Wrap(base)

    # MultiInputPolicy is SB3's policy for Dict observations: it uses
    # CombinedExtractor, which runs a NatureCNN over the "image" key (the
    # frame-stacked camera) and an MLP over the "state" key, then concatenates.
    # (SB3 2.x rejects "CnnPolicy" for Dict spaces — MultiInputPolicy is the
    # correct, CNN-backed choice here.)
    # Lower initial action std so the policy doesn't FLAIL at the start.
    # SB3's default log_std_init=0 -> std=1.0 on a 3D [steer,throttle,brake]
    # action -> random full-lock steering + random throttle -> the car hits
    # a wall in ~2.5s every episode -> returns all ~-187 -> no variance ->
    # EV~0 -> no gradient -> std never drops -> stuck (the run-3 trap, std
    # flat at 0.88 for 130k+ steps). log_std_init=-1.0 -> std~0.37: the car
    # mostly presses moderate throttle with small steer, so it sometimes
    # survives long enough to produce a "good" trajectory -> variance ->
    # signal -> learning can start. (Passed via policy_kwargs -> forwarded
    # to ActorCriticPolicy; this SB3 build does NOT accept it as a top-level
    # PPO arg.)
    # Lidar-dominant features extractor (user request: MAINLY lidar, RGB for
    # signs/lights). Lidar BEV -> 512-d deep CNN (main backbone), RGB -> 128-d
    # small CNN (corroborating sign/light channel), state -> 12. features_dim
    # 652. Replaces CombinedExtractor (which was co-equal 256+256 lidar/RGB).
    # 2026-10-24: log_std_init -1.0 -> -0.5. This is the value the
    # inflation-reset at :1034 fills ALL THREE dims with when the loaded
    # std is blown up (>0.5, e.g. the BC ckpt's 4.49); steer is then re-
    # clamped to STEER_LOG_STD_MAX=-3.0 at :1060, so only throttle/brake
    # end at -0.5/std=0.607 (cold-start escape). -1.0/std=0.368 was too
    # tight: brake MEAN saturated ~1.0 -> ~1% escape -> no movement in
    # 3hr. -0.5 -> ~7% escape -> car moves -> k_progress -> mean shifts.
    # NORMAL recycles (std<0.5) skip the inflation-reset (else branch,
    # :1039) so this does NOT re-loosen learned std -- cold-start only.
    # Re-tighten toward -1.0 once driving.
    policy_kwargs = dict(features_extractor_class=LidarDominantExtractor,
                         log_std_init=-0.5)
    model = PPO(
        "MultiInputPolicy", env, verbose=1,
        policy_kwargs=policy_kwargs,
        n_steps=2048, batch_size=64, n_epochs=args.n_epochs,
        learning_rate=args.lr, gamma=0.99, gae_lambda=0.97, ent_coef=0.001, clip_range=0.2,
        vf_coef=args.vf_coef,
        seed=0,
    )
    if args.resume:
        # Override saved hyperparams on resume. The .zip stores the ORIGINAL
        # learning_rate (3e-4 for a fresh run); on a converged policy that's too
        # hot and causes the post-peak degradation (value_loss spikes, EV
        # collapses, reward falls). learning_rate kwarg here overrides the
        # saved value so --lr takes effect on resume.
        # ALSO override n_steps + ent_coef: the 61M-step run's action std
        # INFLATED to ~4.48 (a PPO std-blowup: ent_coef=0.01 pushed entropy up
        # + tiny n_steps=2048 gave high-variance advantages + value_loss~404
        # gave noisy targets -> the policy hedged by widening std). On a
        # [-1,1] action space std=4.48 saturates the clip and drowns the policy
        # MEAN -> the violent full-lock-left/right steering oscillation + never
        # committing to stop at red lights. Lower ent_coef + bigger n_steps
        # (4096, stabler advantage estimates) stop it re-inflating. ent_coef was
        # 0.005; lowered to 0.001 for the converged 64M policy so std CONTRACTS
        # instead of sitting at the 0.368 reset value (the persistent swerve:
        # std=0.368 = +-0.37 random steer noise per sampled action = the
        # "STILL swerving" the live 8099 training feed shows).
        # 2026-10-23: n_steps 4096->2048 (both build + this resume override).
        # The CARLA leak saturates ~step 3500 of a continuous rollout (steps
        # degrade 80 ms -> ~6 s); at 4096 the rollout NEVER completes before the
        # leak kills step-speed -> NO_FIRST_ITER. 2048 completes in ~2.7 min
        # (pre-leak) -> the rollout lands, the supervisor's stall-watchdog recycles
        # carla-server (clearing the leak) periodically. The 2048 high-variance-
        # advantage blowup risk is now BOUNDED by the per-step ClampStdCallback
        # (LOG_STD_MAX=-1.0 throttle/brake, STEER_LOG_STD_MAX=-3.0 steer = hard
        # ceiling) + ent_coef=0.001 (std contracts), so 2048 is safe again.
        # 2026-11-27: corrupt-checkpoint recovery. SB3 saves non-atomically
        # (save_to_zip_file opens the .zip directly, no temp+rename) -> a SIGKILL
        # mid-save leaves a truncated .zip -> BadZipFile -> PPO.load crashes ->
        # supervisor re-picks the SAME corrupt highest-step ckpt -> cascade loop
        # -> BAIL -> run dead (has happened before; a .corrupt file is on disk).
        # On load failure, rename the corrupt ckpt aside + exit nonzero so the
        # supervisor's next latest_ckpt() falls back to the next-highest valid.
        try:
            model = PPO.load(args.resume, env=env, device="auto",
                             learning_rate=args.lr, vf_coef=args.vf_coef,
                             n_epochs=args.n_epochs,
                             n_steps=2048, ent_coef=0.001)
        except Exception as _load_err:
            import os as _os, shutil as _sh
            _bad = args.resume
            _aside = _bad + ".corrupt.%d" % int(time.time())
            try:
                _os.rename(_bad, _aside)
                print(f"== CORRUPT CHECKPOINT: {_bad} -> {_aside} ({type(_load_err).__name__}: {_load_err}); "
                      f"supervisor will fall back to next-highest on recycle.", flush=True)
            except Exception:
                pass
            raise
        # 2026-11-27: seed the env's cumulative step counter from the loaded
        # checkpoint's num_timesteps so episode_log.jsonl records GLOBAL step
        # (was resetting to 0 every recycle -> the audit trail was mislabeled,
        # crash-rate-over-global-step analysis impossible).
        try:
            # Use model.get_env() (the VecEnv PPO wraps internally) -- `env` here
            # may be a gym.Env wrapper (no env_method). get_env().env_method
            # propagates through DummyVecEnv to the underlying CarlaRLEnv.
            model.get_env().env_method("seed_total_env_steps", int(model.num_timesteps))
        except Exception as _e:
            print(f"== WARN: could not seed _total_env_steps ({_e}); episode_log num_timesteps resets per-instance.", flush=True)
        # Conditionally reset the action std ONLY if it is actually inflated
        # (the blowup case). A NORMAL recycle of a healthy checkpoint already
        # has a contracted std that MUST be preserved: re-pinning log_std to
        # log_std_init on EVERY resume froze std at exp(-1.0)=0.368 forever --
        # every supervisor recycle (CARLA sync-freeze ~every 15k steps) re-ran
        # this block and re-inflated it, so std never got to decay. That re-pin
        # is the root cause of the persistent training-feed swerve. Now only
        # reset when the loaded std is genuinely blown up (>0.5).
        import math as _math
        _saved_std = float(model.policy.log_std.data.exp().mean().item())
        _INFLATED_STD = 0.5
        if _saved_std > _INFLATED_STD:
            _tgt = float(policy_kwargs["log_std_init"])
            try:
                with th.no_grad():
                    model.policy.log_std.data.fill_(_tgt)
                print(f"== RESET inflated log_std (was std={_saved_std:.3f}) "
                      f"-> {_tgt} (std={_math.exp(_tgt):.3f}); weights preserved.")
            except Exception as e:
                print(f"== WARN: could not reset log_std ({e}); std={_saved_std:.3f}")
        else:
            print(f"== kept saved action std={_saved_std:.3f} (<= {_INFLATED_STD}, "
                  f"healthy) -- NOT re-pinned; will contract under ent_coef=0.001.")
        print(f"== resumed from {args.resume} (num_timesteps={model.num_timesteps}, "
              f"lr={model.learning_rate}, vf_coef={model.vf_coef}, "
              f"n_epochs={model.n_epochs}, ent_coef={model.ent_coef}, "
              f"n_steps={model.n_steps})")

    # HARD CAP on exploration std: clamp log_std to LOG_STD_MAX so the
    # training-feed swerve (std=0.368 = +-0.37 random steer noise) is killed
    # immediately on load AND re-clamped every step by ClampStdCallback below.
    # std 0.368 -> 0.135 = 2.7x less random steer noise. The policy MEAN is
    # untouched (it can still learn); only the exploration amplitude is bounded.
    with th.no_grad():
        model.policy.log_std.data.clamp_(max=LOG_STD_MAX)
        # 2026-10-23: also clamp the STEER dim (ls[0]) tight at load so it is
        # at STEER_LOG_STD_MAX from the VERY FIRST sampled action (before
        # ClampStdCallback's first _on_step runs). LOG_STD_MAX=-1.0 above is
        # loose for throttle/brake (cold-start escape); steer must stay tight.
        _ls = model.policy.log_std.data
        if _ls.shape[0] >= 3:
            # 2026-11-26: min+max (was max-only). The floor pins std=0.135 so
            # the policy can explore turns at load (the callback keeps it pinned
            # per-step). See STEER_LOG_STD_MIN docstring.
            _ls[0].clamp_(min=STEER_LOG_STD_MIN, max=STEER_LOG_STD_MAX)
    _ls2 = model.policy.log_std.data
    _steer_std = float(_ls2[0].exp().item()) if _ls2.shape[0] >= 1 else float('nan')
    _tb_std = float(_ls2[1:].exp().mean().item()) if _ls2.shape[0] >= 2 else float('nan')
    print(f"== CLAMPED action log_std: steer<=STEER_LOG_STD_MAX (std={_steer_std:.3f}), "
          f"throttle/brake<=LOG_STD_MAX={LOG_STD_MAX} (std={_tb_std:.3f}) "
          f"-- anti-swerve steer-tight + cold-start throttle/brake escape (MEAN untouched)")

    # 2026-10-24 COLD-START ROOT FIX (--cold-start-reinit): the std-0.607 fix
    # above only loosens EXPLORATION; it CANNOT break a brake-saturated MEAN
    # (verified: 15% escape but brake still 1.00 in ~75% of samples; loosening
    # std further -> diminishing returns since mean~1.0 is the wall). This kills
    # the saturation at the SOURCE: zero the throttle+brake output rows (1,2)
    # of action_net[-1] (Linear 64->3 [steer,thr,brk]) and set biases so the
    # raw mean -> thr~+2.0 (tanh 0.96 -> throttle 0.98) / brk~-2.0 (tanh -0.96
    # -> brake 0.02) -> car DRIVES FROM SPAWN -> clean k_progress -> gradient
    # lands -> RL re-learns contextual thr/brk from a driving start. STEER row
    # 0 + steer bias UNTOUCHED -> BC lane-follow prior preserved (steer std
    # stays 0.050, no swerve). Feature extractor + value net untouched.
    # Discards the BC thr/brk prior -- which IS the bug. OFF by default so
    # supervisor auto-recycles do NOT fire it (std-alone gets a fair test);
    # flip on via --cold-start-reinit only if a landed gradient fails to shift
    # the brake mean off saturation.
    if getattr(args, "cold_start_reinit", False):
        try:
            _an = model.policy.action_net
            # action_net may be a single Linear(64,3) (this build) OR a
            # Sequential ending in one. Take the last Linear either way
            # (a bare Linear isn't subscriptable -- the first attempt threw
            # "'Linear' object is not subscriptable" and left the mean
            # unchanged, which is why brake re-saturated at step 40).
            _last = _an[-1] if isinstance(_an, th.nn.Sequential) else _an
            with th.no_grad():
                _last.weight.data[1].zero_()   # throttle row -> 0 (kill BC mapping)
                _last.weight.data[2].zero_()   # brake row -> 0
                # 2026-10-24: bias ±2.0 was TOO HOT -> saturated full-throttle
                # (thr 1.00/brk 0.00 clamped every step) -> 262 instant step-0
                # crashes (full-throttle into spawn-near obstacle/curb). ±1.0 =
                # moderate drive (thr mu=+1.0 -> ~0.88, brk mu=-1.0 -> ~0.12),
                # only PARTIALLY clamped so PPO has gradient room to learn
                # contextual thr/brk (not pinned at the clamp). Drives forward
                # reliably without max-throttling into everything.
                _last.bias.data[1] = 1.0       # throttle bias -> ~0.88
                _last.bias.data[2] = -1.0      # brake bias -> ~0.12
                # steer row 0 + steer bias UNTOUCHED (preserve BC lane-follow)
            print(f"== COLD-START HEAD REINIT: thr/brk rows zeroed + biased "
                  f"drive-forward (thr bias=+1.0 -> ~0.88, brk bias=-1.0 -> ~0.12); "
                  f"steer row+bias UNTOUCHED (BC lane-follow preserved). "
                  f"Car should DRIVE from spawn now.")
        except Exception as _e:
            print(f"== WARN: head reinit failed ({_e}); action mean unchanged.")

    # Save a checkpoint every 20k steps so progress is never lost and you can
    # evaluate intermediate policies during a long run. --ckpt-dir / --ckpt-prefix
    # keep a different-architecture run (e.g. the LiDAR run) from overwriting the
    # prior RGB-only checkpoints -- preserves "the current thing".
    ckpt = CheckpointCallback(
        # save every ~1 rollout (n_steps=2048) so a checkpoint lands BEFORE the
        # supervisor's STALL_THRESHOLD on slow maps. On Town10HD-dense (reds +
        # resets + 150ms ticks) a rollout is ~10-15 min; the old save_freq=5000
        # (~2.5 rollouts = 25-37 min) landed AFTER the 1200s (20min) stall
        # threshold -> cur_iter's checkpoint-fallback never saw a new file ->
        # false STALL recycle loop, no learning. save_freq=2000 -> first
        # checkpoint at ~1 rollout (~10-15 min) < 20min -> cur_iter catches it
        # -> no false stall. ~5000 zips over 10M steps (~175 GB) -- fits disk.
        save_freq=2_000, save_path=args.ckpt_dir,
        name_prefix=args.ckpt_prefix, save_replay_buffer=False,
        save_vecnormalize=False,
    )
    # Stop automatically once the crash rate hits ~1 per 1000 steps (the
    # 'relatively good' target) and snapshot the peak as ppo_carla_best.zip.
    # --no-stop skips this (used when resuming to train past the target).
    stop_cb = StopOnCrashRate(window=20_000, target_rate=args.stop_rate,
                              min_steps=80_000)
    callbacks = [ckpt, ClampStdCallback(LOG_STD_MAX)]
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
    # The supervisor recycles PPO with SIGINT -> SIGTERM -> SIGKILL. The default
    # SIGTERM disposition terminates the process WITHOUT unwinding Python frames,
    # so env.close() never runs and every live actor/sensor (ego + 6 sensors +
    # 8 vehicles + 5 walkers, ~20 actors) strands server-side -> RAM leak -> OOM
    # after weeks of recycles. Convert SIGTERM into a catchable SystemExit so the
    # try/finally below unwinds and destroys them. (SIGKILL stays uncatchable,
    # which is why the supervisor sends SIGINT/SIGTERM first and only escalates.)
    def _term(_sig, _frame):
        print("\n== SIGTERM received — saving and closing env")
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, _term)
    try:
        model.learn(total_timesteps=args.timesteps, callback=callbacks,
                    reset_num_timesteps=reset_ts, progress_bar=False)
    except (KeyboardInterrupt, SystemExit):
        print("\n== interrupted — saving what we have")
    finally:
        model.save("ppo_carla.zip")
        print("== saved ppo_carla.zip")
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
