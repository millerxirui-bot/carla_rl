"""Live 3-panel DEMO of a trained PPO + a /set-route hook.

Panes:
  1. LIDAR  — forward range feed (the MAIN driving backbone)
  2. RGB    — annotated camera (ground-truth + COCO vision boxes if coco on)
  3. FLIR   — fake thermal (cars/peds HOT)

The interactive top-down route planner LIVES ON ITS OWN PAGE (route_map.py,
port 8098) -- it's too crammed to share a page with the drive feeds. That page
plans an A->B route, saves a premade route JSON, and POSTs {route_file,
spawn_idx} to THIS server's /set-route. On the NEXT episode reset the env
spawns at A and replays that route verbatim. So:

    :8098  route_map.py   <- click A then B, "drive this route"  (read-only)
    :8099  view_policy.py <- 3-panel drive feed + /set-route hook (owns sync)

Open in a browser:
    http://localhost:8099

Usage:
    .venv/bin/python view_policy.py                                  # auto ckpt, Town03
    .venv/bin/python view_policy.py --map Town05 --use-route --no-coco
    .venv/bin/python view_policy.py --model ppo_lidar_routecbc.zip --map Town05 --use-route --no-coco

Stop training first (free the CARLA server). view_policy owns the sync client,
so it's exclusive vs the PPO supervisor.
"""
from __future__ import annotations

import glob
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2  # noqa: F401  (kept for parity; rendering is in the wrapper)
import numpy as np  # noqa: F401

from carla_env import CarlaRLEnv
from train_sb3 import (
    _make_image_state_wrapper, FRAME_BUF, THERMAL_BUF,
    LIDAR_FWD_BUF, LIDAR_BUF, _FrameBuf,
)

HOST = "0.0.0.0"
PORT = int(os.environ.get("CARLA_VIEW_PORT", "8099"))

# the env instance (set in run_env) -- /set-route writes pending route attrs
# onto it so the next reset picks up the clicked A->B.
BASE_ENV = None
# the current map name (for the /mapname endpoint the route page can sanity-check)
MAP_NAME = "?"
# tiny stitched 3-pane JPEG for WAN/remote viewers (the /composite.mjpg lite feed)
COMPOSITE_BUF = _FrameBuf()


HTML = """<!doctype html><html><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CARLA — drive view (LiDAR · RGB · FLIR)</title>
<style>
  :root{--bg:#0e1116;--panel:#161a21;--line:#232833;--fg:#e7e9ee;--dim:#8b94a3;
        --accent:#4f9cff;--good:#3ecf8e;--bad:#e06c75}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
       font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
       display:flex;flex-direction:column;height:100vh}
  .bar{display:flex;align-items:center;gap:12px;padding:10px 16px;
       background:var(--panel);border-bottom:1px solid var(--line);flex-wrap:wrap}
  .name{font-weight:600;letter-spacing:-.01em}
  .tag{font-size:12px;color:var(--dim)}
  .pill{margin-left:auto;font-size:11px;letter-spacing:.08em;text-transform:uppercase;
        border:1px solid var(--line);color:var(--good);padding:4px 10px;border-radius:99px;
        display:flex;align-items:center;gap:7px}
  .dot{width:7px;height:7px;border-radius:50%;background:var(--good);box-shadow:0 0 8px var(--good)}
  .panes{display:flex;flex:1;min-height:0}
  .pane{display:flex;flex-direction:column;min-width:0;border-right:1px solid var(--line)}
  .pane:last-child{border-right:0}
  .ptitle{display:flex;align-items:center;gap:8px;padding:7px 12px;font-size:12px;
          background:var(--panel);border-bottom:1px solid var(--line);color:var(--dim)}
  .ptitle b{color:var(--fg)}
  .stage{flex:1;position:relative;background:#000;overflow:hidden;min-height:0;
         display:flex;align-items:center;justify-content:center}
  .stage img{width:100%;height:100%;object-fit:contain}
  .foot{padding:7px 16px;background:var(--panel);border-top:1px solid var(--line);
        font-size:11px;color:var(--dim)}
  .foot a{color:var(--accent);text-decoration:none}
  @media(max-width:900px){.panes{flex-direction:column}.pane{border-right:0;border-bottom:1px solid var(--line)}}
</style></head><body>
  <div class="bar">
    <span class="name">CARLA 0.9.16 · drive view</span>
    <span class="tag" id="mname">LiDAR · RGB · FLIR</span>
    <span class="pill"><span class="dot"></span>LIVE</span>
  </div>
  <div class="panes">
    <div class="pane" style="flex:1.5">
      <div class="ptitle"><b>LIDAR</b> forward range · 64ch · MAIN</div>
      <div class="stage"><img src="/lidar_fwd.mjpg" alt="lidar forward feed"></div>
    </div>
    <div class="pane" style="flex:1.1">
      <div class="ptitle"><b>RGB</b> annotated camera</div>
      <div class="stage"><img src="/video.mjpg" alt="rgb feed"></div>
    </div>
    <div class="pane" style="flex:1.1">
      <div class="ptitle"><b>FLIR</b> fake thermal · cars/peds HOT</div>
      <div class="stage"><img src="/thermal.mjpg" alt="thermal feed"></div>
    </div>
  </div>
  <div class="foot">
    fail-safe supervisor ON · 20 Hz physics · 5 Hz control ·
    route planner on <a href="http://localhost:8098" target="_blank">:8098</a>
    (click A then B, then "drive this route")
  </div>
<script>
fetch('/mapname').then(r=>r.json()).then(d=>{
  document.getElementById('mname').textContent=d.name+' · LiDAR · RGB · FLIR';
}).catch(()=>{});
</script>
</body></html>"""


# Lite single-pane page for WAN/remote viewers: one small /composite.mjpg
# (stitched LiDAR+RGB+FLIR @ ~5 KB, 30 fps frame-repeat) instead of three
# full-res streams. Vastly less bandwidth over a constrained Tailscale path
# -> smooth + watchable where the 3-pane feed stuttered at ~1 fps.
HTML_LITE = """<!doctype html><html><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CARLA — lite drive view</title>
<style>
  :root{--bg:#0e1116;--panel:#161a21;--line:#232833;--fg:#e7e9ee;--dim:#8b94a3;--good:#3ecf8e}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
       font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;
       display:flex;flex-direction:column;height:100vh}
  .bar{display:flex;align-items:center;gap:12px;padding:10px 16px;
       background:var(--panel);border-bottom:1px solid var(--line)}
  .name{font-weight:600;letter-spacing:-.01em}
  .tag{font-size:12px;color:var(--dim)}
  .pill{margin-left:auto;font-size:11px;letter-spacing:.08em;text-transform:uppercase;
        border:1px solid var(--line);color:var(--good);padding:4px 10px;border-radius:99px}
  .stage{flex:1;position:relative;background:#000;overflow:hidden;min-height:0;
         display:flex;align-items:center;justify-content:center}
  .stage img{width:100%;height:100%;object-fit:contain}
  .foot{padding:7px 16px;background:var(--panel);border-top:1px solid var(--line);
        font-size:11px;color:var(--dim)}
  .foot a{color:#4f9cff;text-decoration:none}
</style></head><body>
  <div class="bar">
    <span class="name">CARLA · lite (LiDAR+RGB+FLIR stitched)</span>
    <span class="tag" id="mname">WAN-optimized feed</span>
    <span class="pill">LITE</span>
  </div>
  <div class="stage"><img src="/composite.mjpg" alt="composite drive feed"></div>
  <div class="foot">lite WAN feed · <a href="/">full 3-pane view</a> (LAN)</div>
<script>
fetch('/mapname').then(r=>r.json()).then(d=>{
  document.getElementById('mname').textContent=d.name+' · lite';
}).catch(()=>{});
</script>
</body></html>"""


def _latest_checkpoint() -> str | None:
    cands = sorted(
        glob.glob("checkpoints_lidar_dominant/ppo_lidar_*_steps.zip"),
        key=os.path.getmtime,
    )
    if cands:
        return cands[-1]
    cands = sorted(glob.glob("checkpoints/ppo_carla_*_steps.zip"))
    if cands:
        return cands[-1]
    if os.path.exists("ppo_carla.zip"):
        return "ppo_carla.zip"
    return None


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] in ("/", "/index.html"):
            # ?lite=1 serves a single small stitched JPEG pane instead of the 3
            # full-resolution MJPEG streams. Over WAN (remote MacBook via
            # Tailscale) the 3-pane path uploads ~3 x 40-60 KB JPEGs per new
            # frame -- the ~180 KB send-queue backup that capped the watched
            # rate at ~1 fps. The lite composite is ONE ~5 KB JPEG frame-
            # repeated at 30 fps (~150 KB/s), so it stays smooth + cheap.
            lite = ("lite=1" in (self.path.split("?", 1)[1]
                                if "?" in self.path else ""))
            self.send_response(200); self.send_header("Content-Type", "text/html")
            self.end_headers(); self.wfile.write(
                (HTML_LITE if lite else HTML).encode())
        elif self.path.startswith("/composite"):
            # tiny stitched 3-pane JPEG for WAN/remote viewers (lite mode)
            self._stream(COMPOSITE_BUF, repeat=True)
        elif self.path.startswith("/video"):
            self._stream(FRAME_BUF)
        elif self.path.startswith("/thermal"):
            self._stream(THERMAL_BUF)
        elif self.path.startswith("/lidar_fwd"):
            self._stream(LIDAR_FWD_BUF)
        elif self.path.startswith("/lidar"):
            self._stream(LIDAR_BUF)
        elif self.path == "/mapname":
            self._json({"name": MAP_NAME})
        elif self.path == "/ego":
            # live car pose for the route_map (:8097) marker proxy
            if BASE_ENV is None or getattr(BASE_ENV, "_ego", None) is None:
                self._json({"ready": False}, 503); return
            try:
                tf = BASE_ENV._ego.get_transform()
                v = BASE_ENV._ego.get_velocity()
                self._json({"ready": True,
                            "x": float(tf.location.x), "y": float(tf.location.y),
                            "yaw": float(tf.rotation.yaw),
                            "speed": float((v.x * v.x + v.y * v.y + v.z * v.z) ** 0.5),
                            "step": int(getattr(BASE_ENV, "_live_step", 0))})
            except Exception as e:
                self._json({"ready": False, "error": str(e)}, 500)
        else:
            self.send_error(404)

    def _stream(self, b, repeat: bool = False):
        """MJPEG stream. By default DIRTY-FLAG: only send when the buffer's
        generation advances, so a slow (~1 Hz) source stops re-uploading the
        same JPEG ~25x/sec per pane over WAN (the ~180 KB send-queue backup).
        repeat=True (composite) ignores gen + frame-repeats at ~30 fps -- the
        composite is a ~5 KB JPEG so 30 fps duplicates are cheap and give a
        smooth watchable feed even between source updates."""
        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last_gen = -1
        while True:
            jpg, gen = b.get()
            if jpg and (repeat or gen != last_gen):
                if not repeat:
                    last_gen = gen
                try:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                    b"Content-Length: " + str(len(jpg)).encode()
                                    + b"\r\n\r\n" + jpg + b"\r\n")
                    self.wfile.flush()
                except Exception:
                    return
            time.sleep(0.033 if repeat else 0.01)

    def do_POST(self):  # noqa: N802
        ln = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(ln) if ln else b"{}"
        try:
            data = json.loads(body)
        except Exception:
            data = {}
        if self.path == "/set-route":
            # Live-switch hook called by route_map.py (:8098) after the user
            # clicks "drive this route". The map page planned + saved the
            # premade route JSON; it sends {route_file, spawn_idx}. We stash
            # them as pending attrs the env honors on the NEXT reset.
            route_file = data.get("route_file")
            spawn_idx = data.get("spawn_idx")
            if not route_file:
                self._json({"error": "missing route_file"}, 400); return
            if BASE_ENV is None:
                self._json({"error": "env not ready yet (still loading)"}, 503); return
            if not os.path.exists(route_file):
                self._json({"error": f"route_file not found: {route_file}"}, 404); return
            BASE_ENV._pending_route_file = route_file
            BASE_ENV._pending_spawn_idx = spawn_idx
            BASE_ENV._force_reset = True  # main loop truncates current ep now
            print(f"[view_policy] /set-route  route_file={route_file}  spawn_idx={spawn_idx}  (forcing reset)")
            self._json({"status": f"forcing reset NOW -> spawn at #{spawn_idx} + drive {route_file}",
                        "route_file": route_file, "spawn_idx": spawn_idx})
        else:
            self.send_error(404)


def _composite_render_thread():
    """Produce a small stitched LiDAR+RGB+FLIR JPEG at ~30 fps into COMPOSITE_BUF.

    The 3 full-resolution pane streams upload ~3 x 40-60 KB per NEW frame over
    the WAN Tailscale path -- the ~180 KB send-queue backup that capped the
    watched rate at ~1 fps on the remote MacBook. This thread reads the latest
    pane JPEGs, decodes + resizes each to a small tile (120x60), hstacks them
    into one ~360x60 JPEG (~5 KB at quality 55) and sets COMPOSITE_BUF. The
    /composite.mjpg endpoint frame-repeats that at 30 fps (~150 KB/s total) so
    the remote view stays SMOOTH even between source updates, at ~24x less
    bandwidth than the 3-pane path. Re-uses the last composite bytes when no
    source frame changed (saves the decode/resize/encode CPU).
    """
    import cv2  # local import (only the lite viewer needs it here)
    import numpy as np
    last_gens = (-1, -1, -1)
    last_jpg = None
    while True:
        try:
            if COMPOSITE_BUF is not None:
                lj, g1 = LIDAR_FWD_BUF.get()
                rj, g2 = FRAME_BUF.get()
                tj, g3 = THERMAL_BUF.get()
                if lj and rj and tj:
                    if (g1, g2, g3) != last_gens or last_jpg is None:
                        li = cv2.imdecode(np.frombuffer(lj, np.uint8),
                                          cv2.IMREAD_GRAYSCALE)
                        ri = cv2.imdecode(np.frombuffer(rj, np.uint8),
                                          cv2.IMREAD_COLOR)
                        ti = cv2.imdecode(np.frombuffer(tj, np.uint8),
                                          cv2.IMREAD_GRAYSCALE)
                        if li is not None and ri is not None and ti is not None:
                            li = cv2.resize(li, (120, 60))
                            ti = cv2.resize(ti, (120, 60))
                            ri = cv2.resize(ri, (120, 60))
                            li3 = cv2.cvtColor(li, cv2.COLOR_GRAY2BGR)
                            ti3 = cv2.cvtColor(ti, cv2.COLOR_GRAY2BGR)
                            comp = np.hstack([li3, ri, ti3])
                            ok, buf = cv2.imencode(
                                ".jpg", comp,
                                [int(cv2.IMWRITE_JPEG_QUALITY), 55])
                            if ok:
                                last_jpg = buf.tobytes()
                                COMPOSITE_BUF.set(last_jpg)
                                last_gens = (g1, g2, g3)
                    # always bump gen so the 30 fps repeat stream keeps flowing
                    # even when the source frame hasn't changed (frame-repeat).
                    elif last_jpg:
                        COMPOSITE_BUF.set(last_jpg)
        except Exception:
            pass
        time.sleep(1.0 / 30.0)


def run_env(model_path: str, deterministic: bool, map_name: str = "Town03",
            use_route: bool = False, coco: bool = True,
            route_file: str | None = None, spawn_idx: int | None = None,
            num_vehicles: int = 20, num_walkers: int = 10, num_obstacles: int = 8) -> None:
    global BASE_ENV, MAP_NAME
    from stable_baselines3 import PPO

    base = CarlaRLEnv(
        map_name=map_name,
        num_vehicles=num_vehicles, num_walkers=num_walkers, num_obstacles=num_obstacles,
        # frame_skip 4 -> 1 for the demo: the source feed only advances one
        # JPEG per env.step, and at frame_skip=4 each step burns 4 sync
        # world.tick() on Town12-heavy (~250 ms/tick) -> ~1 Hz source. At
        # frame_skip=1 the policy acts every tick (20 Hz control) and the
        # buffer updates ~4x faster, so the watched feed actually moves.
        # The policy was trained at frame_skip=4; acting at 20 Hz perturbs
        # its timing slightly, but the lane-keep + route-follow shields
        # smooth the action, so the demo stays stable.
        frame_skip=1, obs_width=160, obs_height=80,
        use_route=use_route,
        safety_supervisor=True,
        strict_offroad=False,   # 2026-12-19: demo uses original centering<=0 offroad
                                 # termination (tolerates curb kisses <2m) -> clean demo.
                                 # Training keeps strict_offroad=True (default).
        coco_perception=coco,
        sign_reader_yolo=False,
    )
    BASE_ENV = base
    MAP_NAME = map_name
    Wrap = _make_image_state_wrapper()
    env = Wrap(base)
    model = PPO.load(model_path, env=env, device="auto")
    print(f"== loaded policy: {model_path}")
    _ropts = None
    if route_file:
        _ropts = {"route_file": route_file}
        if spawn_idx is not None:
            _ropts["spawn_idx"] = spawn_idx
        print(f"== A->B replay: route_file={route_file} spawn_idx={spawn_idx}")
    obs, info = (env.reset(seed=0, options=_ropts) if _ropts else env.reset(seed=0))
    # read the actual map name back from the env's world (post-load)
    try:
        MAP_NAME = base._world.get_map().name.split("/")[-1]
    except Exception:
        pass
    print("== reset OK — driving with the trained policy + fail-safe supervisor")
    step = 0
    # FPS instrumentation: measure wall-clock per env.step (which at frame_skip=1
    # == one world.tick + perception/render). The watched rate can never exceed
    # this source rate, so printing it localises the bottleneck: if step_fps is
    # ~1 the SOURCE is tick-bound (drop traffic / raise CARLA fps cap); if
    # step_fps is high but the browser is still slow, the WAN transport is the
    # cap (use /?lite=1).
    _t0 = time.time()
    _stamps = []
    while True:
        _t_step = time.time()
        action, _ = model.predict(obs, deterministic=deterministic)
        # DEMO-ONLY SPEED LAYER (the policy itself is frozen -- this just
        # overwrites its throttle on top of its steer). The BC policy cruises
        # at ~4.5 m/s (throttle ~0.28) regardless of how empty the road is --
        # a town-lane creep on an empty highway. The user wants:
        #   * no cars within 20 m  -> go FAST (~8 m/s)
        #   * on a HIGHWAY         -> go FAST FAST FAST (~16 m/s)
        # We read the env's forward obstacle distance + junction + red-light
        # + posted speed-limit to pick a target, then PI-boost the throttle
        # toward it. Two tiers by clear distance (highways have long
        # sightlines, so >40 m clear ~ highway), plus a speed-limit override
        # (>=60 km/h posted -> highway). Only ADDS throttle on a CLEAR road;
        # never brakes, never fights a red/junction/car -- the env shields
        # (R1 e-brake / R2 stop / R3 red / avoidance / emergency_slam / lane-
        # keep) re-brake + steer if a car appears or a curve needs it.
        try:
            _v = BASE_ENV._ego.get_velocity()
            _spd = (_v.x * _v.x + _v.y * _v.y + _v.z * _v.z) ** 0.5
        except Exception:
            _spd = 0.0
        try:
            _obs_d = float(BASE_ENV._forward_obstacle_distance())
        except Exception:
            _obs_d = float("inf")
        _nj = bool(getattr(BASE_ENV, "_near_junction", False))
        _red = bool(getattr(BASE_ENV, "_tl_focus_red", False))
        # ---- JUNCTION YIELD (demo-only, 2026-12-20): Aegis R1 brakes only for
        # FORWARD obstacles; lateral cross-traffic at a junction isn't caught ->
        # T-bone (the dominant demo crash). This override scans nearby vehicles
        # at a junction and forces a yield (brake + cut throttle) if any moving
        # vehicle is within ~8m in ANY direction. Over-cautious by design (better
        # to stop than T-bone in a demo). NOT a training change.
        if _nj and _spd > 0.3:
            try:
                _el = BASE_ENV._ego.get_location()
                _yield = False
                for _v in BASE_ENV._world.get_actors().filter("vehicle.*"):
                    if _v.id == BASE_ENV._ego.id:
                        continue
                    _vl = _v.get_location()
                    if _el.distance(_vl) < 8.0:
                        _vv = _v.get_velocity()
                        if (_vv.x*_vv.x + _vv.y*_vv.y + _vv.z*_vv.z) > 0.25:  # >0.5 m/s
                            _yield = True
                            break
                if _yield:
                    action = np.array([float(action[0]), 0.0, 1.0], dtype=np.float32)
            except Exception:
                pass
        _lim = getattr(BASE_ENV, "_active_speedlim", None)  # km/h or None
        # ---- LAUNCH CRUTCH (always on, low speed): zero a co-pressed brake
        # (brake torque > engine torque at 0 rpm -> idle-stall) + floor the
        # throttle so it gets off the line briskly instead of the BC's
        # ~0.3 m/s crawl. Shields re-brake if there's a real reason. ----
        if _spd < 2.0:
            if float(action[2]) > 0.05 and float(action[1]) > 0.10:
                action = np.array([float(action[0]), float(action[1]), 0.0],
                                  dtype=np.float32)
            if float(action[1]) < 0.40:
                action[1] = np.float32(0.40)
        # ---- CRASH-SAFE CRUISE (5-min no-crash demo). ----
        # Goal: drive ~5 min on Town12 avoiding obstacles, NO crash. The
        # routecbc policy's steer was tuned/BC'd at ~4.5-6 m/s -- it makes
        # curves + lane-keep cleanly at that speed (already demonstrated 1063+
        # step no-crash episodes). Pushing faster (the old 7/12 FAST/HW tiers)
        # is what caused the 15 m/s curve-flip crash. So: ONE crash-safe
        # target (~6 m/s), eased in curves via the steer-anticipation factor,
        # only boosted on a CLEAR road (no junction/red, obstacle >20 m).
        # Shields (avoidance / emergency_slam / tc) still win for hazards;
        # this layer is pure geometry + a gentle speed floor.
        _steer_abs = abs(float(action[0]))
        _curve_factor = float(np.clip(1.0 - 2.2 * _steer_abs, 0.35, 1.0))
        _clear20 = (_obs_d > 20.0) and (not _nj) and (not _red)
        _clear12 = (_obs_d > 12.0) and (not _nj) and (not _red)
        # 2026-10-21 (speed fix): raised 6 -> 9 m/s straight (20 mph, L4 urban
        # cruise feel) + added a 6 m/s MID tier at >12 m clear. The old SINGLE
        # 6 m/s / >20 m gate almost NEVER fired on dense Town10HD (traffic
        # usually within 20 m) -> the car fell back to the policy's ~0.40
        # throttle crawl = 3.5 m/s = "8 mph too slow". Now: clear-straight 9,
        # traffic-ahead (12-20 m) 6, junction/red/close-follow -> policy +
        # shields (tc/R1/avoid brake). Curve factor + curve-brake unchanged
        # (the 15 m/s curve-flip guard stays).
        if _clear20:
            _target = 4.0 * _curve_factor   # 2026-12-19: lowered 9->4 m/s for crash-free
                                             # demo captures. The on_curb offroad
                                             # termination (2026-11-27 fix) makes the
                                             # car crash on curb kisses that the old
                                             # 9 m/s cruise induced on curves. 4 m/s
                                             # stays cleanly on-road.
        elif _clear12:
            _target = 3.0 * _curve_factor   # lowered 6->3 m/s (same reason)
        else:
            _target = 0.0                    # follow-close / junction / red -> policy+shields
        if _target > 0.0:
            _boost = float(np.clip(0.6 * (_target - _spd), 0.0, 1.0))
            if _boost > float(action[1]):
                action[1] = np.float32(_boost)
            # CURVE BRAKE: moving + over the curve-adjusted target -> brake
            # to make the turn (don't run off / flip). Shields still win.
            if _spd > 5.0 and _spd > _target + 1.5:
                action[1] = np.float32(0.0)
                action[2] = np.float32(max(float(action[2]), 0.5))
        try:
            obs, reward, term, trunc, info = env.step(action)
        except Exception as e:
            print("env.step error:", e)
            time.sleep(1)
            obs, info = (env.reset(seed=step, options=_ropts) if _ropts
                         else env.reset(seed=step))
            continue
        step += 1
        BASE_ENV._live_step = step
        _stamps.append(time.time() - _t_step)
        if step % 25 == 0:
            _dt = time.time() - _t0
            _recent = _stamps[-25:]
            _src_fps = 1.0 / (sum(_recent) / len(_recent)) if _recent else 0.0
            _tier = "cruise" if _clear20 else ("mid" if _clear12 else "slow")
            print(f"  step {step:4d}  reward={reward:+7.2f}  "
                  f"dist={info.get('distance', 0):6.1f}m  "
                  f"veto={info.get('safety_veto', '-')}  "
                  f"spd={_spd:4.1f}/{_tier}  "
                  f"src_fps={_src_fps:4.1f}  step_ms={1000*_recent[-1]:.0f}")
            _t0 = time.time()
        # "drive this route" from the map page: truncate current episode immediately
        # so the POSTed route (stashed as _pending_*) activates on the next reset.
        if getattr(BASE_ENV, "_force_reset", False):
            BASE_ENV._force_reset = False
            print(f"  [route] forced reset at step {step} — driving requested route")
            obs, info = (env.reset(seed=step, options=_ropts) if _ropts
                         else env.reset(seed=step))
            continue
        if term or trunc:
            print(f"  episode end at step {step}; resetting")
            obs, info = (env.reset(seed=step, options=_ropts) if _ropts
                         else env.reset(seed=step))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="path to a .zip; default = newest lidar checkpoint")
    ap.add_argument("--map", default="Town03",
                    help="CARLA map to load (Town03, Town05, ... Town12 once installed)")
    ap.add_argument("--use-route", action="store_true", default=False,
                    help="build the 13-state/653-dim env to match 653 checkpoints (routecbc)")
    ap.add_argument("--no-coco", dest="coco", action="store_false", default=True,
                    help="skip the COCO vision server (8101) -- obs-safe")
    ap.add_argument("--route-file", default=None,
                    help="premade A->B route JSON to drive verbatim")
    ap.add_argument("--spawn-idx", type=int, default=None,
                    help="point A: spawn-point index for A->B replay")
    ap.add_argument("--deterministic", action="store_true", default=True)
    ap.add_argument("--stochastic", dest="deterministic", action="store_false")
    ap.add_argument("--num-vehicles", type=int, default=None,
                    help="NPC vehicles under TrafficManager (default 20; --heavy -> 120)")
    ap.add_argument("--num-walkers", type=int, default=None,
                    help="pedestrians (default 10; --heavy -> 40)")
    ap.add_argument("--num-obstacles", type=int, default=None,
                    help="static roadwork/debris props in-lane (default 8; --heavy -> 25)")
    ap.add_argument("--heavy", action="store_true", default=False,
                    help="HEAVY-traffic preset: 120 vehicles / 40 walkers / 25 obstacles "
                         "(Town12's 100km^2 absorbs it; small maps cap at spawn-point count)")
    args = ap.parse_args()
    # resolve counts: explicit flag wins; else --heavy preset; else defaults.
    nv = args.num_vehicles if args.num_vehicles is not None else (120 if args.heavy else 20)
    nw = args.num_walkers if args.num_walkers is not None else (40 if args.heavy else 10)
    no = args.num_obstacles if args.num_obstacles is not None else (25 if args.heavy else 8)
    print(f"== traffic: {nv} vehicles / {nw} walkers / {no} obstacles"
          + ("  [HEAVY]" if args.heavy else ""))

    model_path = args.model or _latest_checkpoint()
    if not model_path:
        print("No trained model found. Train one first:\n"
              "    .venv/bin/python train_sb3.py --timesteps 1000000")
        return 1
    print(f"== using model: {model_path}")
    print("== 3-panel drive view: LIDAR + RGB + FLIR  (route planner on :8098)")

    t = threading.Thread(target=run_env,
                         args=(model_path, args.deterministic,
                               args.map, args.use_route, args.coco,
                               args.route_file, args.spawn_idx,
                               nv, nw, no),
                         daemon=True)
    t.start()
    # composite (lite) renderer for WAN/remote viewers -- decodes the latest
    # pane JPEGs and stitches a ~5 KB composite at 30 fps into COMPOSITE_BUF.
    threading.Thread(target=_composite_render_thread, daemon=True).start()
    httpd = ThreadingHTTPServer((HOST, PORT), _Handler)
    print(f"\n  live drive view on  http://localhost:{PORT}  "
          f"(LAN: http://192.168.0.68:{PORT})\n"
          f"  WAN/remote: open http://<this-box-ip>:{PORT}/?lite=1 "
          f"(single ~5KB stitched feed -- ~24x less bandwidth)\n"
          f"  route planner on   http://localhost:8098  (run route_map.py)\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
