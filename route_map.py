#!/usr/bin/env python
"""Interactive FULL-SCREEN top-down route planner for CARLA.

Separate page from the drive view (view_policy.py :8099) so the map isn't
cramped into a 4th panel. You click point A (start), then point B (destination);
the server runs GlobalRoutePlanner.trace_route (A* over the road topology =
shortest by road distance) on the current world's map, draws the route on the
map, and prints turn-by-turn directions. "drive this route" saves a premade
route JSON + POSTs {route_file, spawn_idx} to view_policy's /set-route so the
NEXT episode spawns at A and drives the route.

Read-only against CARLA (no world tick) EXCEPT trace_route, which is pure-Python
over the cached topology graph (still no tick). Safe alongside a live
view_policy/PPO. For Town12 (100 km^2) map building at startup takes ~10-60s;
the road PNG is rendered once.

    :8098  route_map.py   <- this page (full-screen map, click A then B)
    :8099  view_policy.py <- drive view + /set-route hook (owns the sync client)

Usage:
    .venv/bin/python route_map.py                 # port 8098, current world
    .venv/bin/python route_map.py --port 8098
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import carla
from route_planner import GlobalRoutePlanner, GlobalRoutePlannerDAO, RoadOption

HOST = "0.0.0.0"
PORT = int(os.environ.get("CARLA_ROUTE_MAP_PORT", "8098"))
CARLA_HOST = "localhost"
CARLA_PORT = 2000
VIEW_POLICY_URL = os.environ.get("CARLA_VIEW_URL", "http://localhost:8099")

# map render geometry
PAD = 30
IMG_MAX = 1800          # max image dimension (px); the other scales to aspect
ROAD_COLOR = (40, 40, 46)
BG_COLOR = (14, 17, 22)


class MapState:
    """Holds the rendered road PNG + the world<->pixel transform + a cached
    GlobalRoutePlanner. Built once at startup (or on --reload)."""

    def __init__(self):
        self.img = None           # numpy HxWx3 uint8 BGR
        self.W = self.H = 0
        self.min_x = self.max_x = self.min_y = self.max_y = 0.0
        self._scale = 1.0
        self._grp = None
        self._wmap = None
        self._spawns = []         # carla.Transform list (for snapping A)
        self.map_name = ""
        self.lock = threading.Lock()

    def build(self, load_map: str | None = None):
        c = carla.Client(CARLA_HOST, CARLA_PORT)
        c.set_timeout(60.0)
        world = c.get_world()
        if load_map:
            print(f"[route_map] load_world('{load_map}') (disruptive -- sync exclusive)...")
            world = c.load_world(load_map)
            time.sleep(4.0)
        wmap = world.get_map()
        self._wmap = wmap
        self.map_name = wmap.name.split("/")[-1] if "/" in wmap.name else wmap.name
        print(f"[route_map] map={self.map_name}  building topology graph...")
        dao = GlobalRoutePlannerDAO(wmap, 2.0)
        grp = GlobalRoutePlanner(dao)
        grp.setup()
        self._grp = grp
        self._spawns = wmap.get_spawn_points()

        print(f"[route_map] rendering road network PNG...")
        topo = wmap.get_topology()  # list of (start_wp, end_wp) road segments
        segs = []
        xs, ys = [], []
        for a, b in topo:
            la, lb = a.transform.location, b.transform.location
            segs.append((la.x, la.y, lb.x, lb.y))
            xs += [la.x, lb.x]; ys += [la.y, lb.y]
        for sp in self._spawns:
            xs.append(sp.location.x); ys.append(sp.location.y)
        if not xs:
            raise RuntimeError("no road geometry from get_topology()")
        self.min_x, self.max_x = min(xs), max(xs)
        self.min_y, self.max_y = min(ys), max(ys)
        span_x = max(self.max_x - self.min_x, 1.0)
        span_y = max(self.max_y - self.min_y, 1.0)
        span = max(span_x, span_y, 1.0)
        # equal scale on both axes so pixel<->world is uniform
        self._scale = (IMG_MAX - 2 * PAD) / span
        self.W = int(max(span_x * self._scale + 2 * PAD, 600))
        self.H = int(max(span_y * self._scale + 2 * PAD, 600))
        img = np.full((self.H, self.W, 3), BG_COLOR, dtype=np.uint8)
        for x1, y1, x2, y2 in segs:
            cv2.line(img, (int(self._px(x1)), int(self._py(y1))),
                     (int(self._px(x2)), int(self._py(y2))), ROAD_COLOR, 1, cv2.LINE_AA)
        # mark spawn points faintly so the user can aim at known-good starts
        for sp in self._spawns:
            cv2.circle(img, (int(self._px(sp.location.x)), int(self._py(sp.location.y))),
                       3, (60, 70, 80), -1)
        self.img = img
        _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self._jpg = jpg.tobytes()
        print(f"[route_map] road PNG: {self.W}x{self.H}  "
              f"bounds x[{self.min_x:.0f},{self.max_x:.0f}] "
              f"y[{self.min_y:.0f},{self.max_y:.0f}]  segments={len(segs)}  "
              f"spawns={len(self._spawns)}")

    def _px(self, wx):
        return PAD + (wx - self.min_x) * self._scale

    def _py(self, wy):
        return self.H - PAD - (wy - self.min_y) * self._scale

    def pixel_to_world(self, px, py):
        wx = (px - PAD) / self._scale + self.min_x
        wy = (self.H - PAD - py) / self._scale + self.min_y
        return carla.Location(x=wx, y=wy, z=0.0)

    def world_to_pixel(self, loc):
        return (int(self._px(loc.x)), int(self._py(loc.y)))

    def nearest_spawn(self, loc):
        """Snap a clicked location to the nearest spawn point (idx, Transform)."""
        best_i, best_d = 0, float("inf")
        for i, sp in enumerate(self._spawns):
            d = sp.location.distance(loc)
            if d < best_d:
                best_d, best_i = d, i
        return best_i, self._spawns[best_i]

    def trace(self, a_loc, b_loc):
        """trace_route + return (path_pixel_coords, turns, total_m, nwp)."""
        route = self._grp.trace_route(a_loc, b_loc)
        path_px = [self.world_to_pixel(wp.transform.location) for wp, _ in route]
        dist = 0.0
        turns = []
        prev = None
        for i, (wp, ro) in enumerate(route):
            if i > 0:
                dist += route[i - 1][0].transform.location.distance(wp.transform.location)
            name = getattr(ro, "name", str(ro))
            if name in ("LANEFOLLOW", "VOID"):
                continue
            if prev == name:
                continue
            loc = wp.transform.location
            turns.append({"at_m": round(dist, 1), "cmd": name,
                          "x": round(loc.x, 1), "y": round(loc.y, 1)})
            prev = name
        total = dist + (route[-1][0].transform.location.distance(b_loc) if route else 0.0)
        return path_px, turns, round(total, 1), len(route)

    def save_route_file(self, a_loc, b_loc, path: str):
        route = self._grp.trace_route(a_loc, b_loc)
        wps = [{"x": float(wp.transform.location.x), "y": float(wp.transform.location.y),
                "z": float(wp.transform.location.z), "cmd": getattr(ro, "name", str(ro))}
               for wp, ro in route]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"map": self.map_name, "waypoints": wps}, f, indent=2)
        return len(wps)


MS = MapState()


HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CARLA route planner — click A then B</title>
<style>
  :root{--bg:#0e1116;--fg:#e7e9ee;--dim:#8b94a3;--accent:#4f9cff;--good:#3ecf8e;--bad:#e06c75;--panel:#161a21;--line:#232833}
  *{box-sizing:border-box}
  html,body{height:100%}
  body{margin:0;background:var(--bg);color:var(--fg);font-family:ui-sans-serif,system-ui,sans-serif;overflow:hidden}
  .bar{display:flex;align-items:center;gap:14px;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel);z-index:2}
  .name{font-weight:600}
  .tag{font-size:12px;color:var(--dim)}
  .pill{font-size:11px;border:1px solid var(--line);border-radius:99px;padding:4px 10px;color:var(--dim)}
  .pill.go{color:var(--good);border-color:#2a4a3a}
  .pill.busy{color:var(--accent);border-color:#2a3a4a}
  .stage{position:absolute;inset:48px 0 0 0;overflow:auto;background:var(--bg);cursor:crosshair}
  .stage::-webkit-scrollbar{width:10px;height:10px}
  .stage::-webkit-scrollbar-thumb{background:#2a2f3a;border-radius:5px}
  .wrap{position:relative;display:inline-block;line-height:0;margin:20px}
  .wrap canvas{position:absolute;left:0;top:0;pointer-events:none}
  .side{position:fixed;right:16px;top:64px;width:300px;max-height:calc(100vh - 80px);overflow:auto;
        background:rgba(22,26,33,.97);border:1px solid var(--line);border-radius:10px;padding:14px;font-size:13px;z-index:3;
        backdrop-filter:blur(6px)}
  .side h3{margin:0 0 8px;font-size:12px;color:var(--dim);letter-spacing:.05em;text-transform:uppercase}
  .turn{padding:5px 0;border-bottom:1px solid var(--line)}
  .turn b{color:var(--accent)}
  button{background:#4f9cff;color:#fff;border:0;border-radius:6px;padding:8px 12px;font-size:12px;cursor:pointer;margin-top:8px;width:100%}
  button:hover{background:#3a86e0}
  button.go{background:#3ecf8e}
  button.go:hover{background:#34b27a}
  .hint{color:var(--dim);font-size:11px;margin-top:8px;line-height:1.4}
  @media(max-width:640px){.side{position:static;width:auto;margin:8px;max-height:none}.stage{inset:48px 0 auto 0}}
</style></head><body>
<div class="bar">
  <span class="name">CARLA route planner</span>
  <span class="tag" id="mapname">map: …</span>
  <span class="pill go" id="mode">click A (start)</span>
  <span class="tag">read-only vs CARLA · shortest A* route · safe alongside drive view</span>
</div>
<div class="stage" id="stage">
  <div class="wrap"><img id="map" src="/map.jpg"><canvas id="cv"></canvas></div>
</div>
<div class="side">
  <h3>Turn-by-turn</h3>
  <div id="turns">— click A then B —</div>
  <button id="save">save route JSON</button>
  <button id="drive" class="go">drive this route → :8099</button>
  <div class="hint" id="info">click a green start point, then a red destination. The route planner finds the shortest road path; "drive this route" sends it to the drive view for the next episode.</div>
</div>
<script>
const img=document.getElementById('map'),cv=document.getElementById('cv'),ctx=cv.getContext('2d');
const turns=document.getElementById('turns'),mode=document.getElementById('mode'),info=document.getElementById('info');
let stage='A',A=null,B=null,lastPath=null,lastAB=null,ego=null;
img.onload=()=>{cv.width=img.naturalWidth;cv.height=img.naturalHeight;redraw();};
function redraw(){
  ctx.clearRect(0,0,cv.width,cv.height);
  if(lastPath){ctx.strokeStyle='#4f9cff';ctx.lineWidth=4;ctx.beginPath();lastPath.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.stroke();lastPath.forEach(p=>{ctx.fillStyle='#4f9cff';ctx.fillRect(p[0]-2,p[1]-2,5,5);});}
  if(A)mark(A,'#3ecf8e','A'); if(B)mark(B,'#e06c75','B');
  if(ego)drawEgo(ego);
}
function mark(p,c,l){ctx.fillStyle=c;ctx.beginPath();ctx.arc(p[0],p[1],12,0,7);ctx.fill();ctx.fillStyle='#fff';ctx.font='bold 18px monospace';ctx.fillText(l,p[0]-6,p[1]+7);}
img.addEventListener('click',async e=>{
  const r=img.getBoundingClientRect();
  const x=(e.clientX-r.left)*(img.naturalWidth/r.width);
  const y=(e.clientY-r.top)*(img.naturalHeight/r.height);
  if(stage==='A'){A=[x,y];stage='B';mode.textContent='click B (destination)';mode.className='pill busy';redraw();return;}
  if(stage==='B'){B=[x,y];mode.textContent='planning…';mode.className='pill busy';redraw();
    try{const rr=await fetch('/route',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({a:A,b:B})});
      const d=await rr.json();if(d.error){mode.textContent='error: '+d.error;mode.className='pill';return;}
      lastPath=d.path;lastAB={a:A,b:B};stage='A';A=null;B=null;
      mode.textContent='route found — click A to redo';mode.className='pill go';
      turns.innerHTML=d.turns.map(t=>'<div class="turn">at <b>'+t.at_m+'m</b> → '+t.cmd+'</div>').join('')
        +'<div class="turn" style="color:var(--good)">arrive '+d.total+'m ('+d.nwp+' wp)</div>';
      info.textContent='shortest route found. hit "drive this route" to send A→B to the car (next episode).';redraw();
    }catch(err){mode.textContent='fetch err';mode.className='pill';}
  }
});
document.getElementById('save').onclick=async()=>{
  if(!lastAB){info.textContent='plan a route first (click A then B)';return;}
  info.textContent='saving…';
  const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(lastAB)});
  const d=await r.json();info.textContent=d.path?('saved → '+d.path):'err';
};
document.getElementById('drive').onclick=async()=>{
  if(!lastAB){info.textContent='plan a route first (click A then B)';return;}
  info.textContent='sending A→B to drive view (next episode)...';
  try{const r=await fetch('/drive',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(lastAB)});
    const d=await r.json();info.textContent=d.status||('sent: '+JSON.stringify(d));
  }catch(err){info.textContent='drive fetch err — is view_policy on :8099?';}
};
function drawEgo(e){
  ctx.save();ctx.translate(e.px,e.py);ctx.rotate(-e.yaw*Math.PI/180);
  ctx.fillStyle='#ffd24a';ctx.strokeStyle='#000';ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(11,0);ctx.lineTo(-7,-7);ctx.lineTo(-7,7);ctx.closePath();ctx.fill();ctx.stroke();
  ctx.restore();
  ctx.fillStyle='#ffd24a';ctx.font='11px monospace';
  ctx.fillText('car '+e.speed.toFixed(1)+'m/s #'+e.step,e.px+14,e.py-8);
}
setInterval(async()=>{try{const r=await fetch('/ego');const d=await r.json();ego=d.ready?d:null;redraw();}catch(e){ego=null;}},1000);
fetch('/mapname').then(r=>r.json()).then(d=>document.getElementById('mapname').textContent='map: '+d.name).catch(()=>{});
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/map.jpg"):
            self.send_response(200); self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(MS._jpg))); self.end_headers()
            self.wfile.write(MS._jpg)
        elif self.path == "/mapname":
            self._json({"name": MS.map_name})
        elif self.path == "/ego":
            # proxy the live car pose from view_policy (:8099), convert world->pixel
            try:
                with urllib.request.urlopen(f"{VIEW_POLICY_URL}/ego", timeout=3.0) as resp:
                    d = json.loads(resp.read().decode())
                if not d.get("ready"):
                    self._json({"ready": False}); return
                px, py = MS.world_to_pixel(carla.Location(x=d["x"], y=d["y"]))
                self._json({"ready": True, "px": px, "py": py,
                            "yaw": d["yaw"], "speed": d["speed"], "step": d["step"]})
            except Exception as e:
                self._json({"ready": False, "error": str(e)})
        elif self.path in ("/", "/index.html"):
            self.send_response(200); self.send_header("Content-Type", "text/html")
            self.end_headers(); self.wfile.write(HTML.encode())
        else:
            self.send_error(404)

    def do_POST(self):
        ln = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(ln) if ln else b"{}"
        try: data = json.loads(body)
        except Exception: data = {}
        if self.path == "/route":
            with MS.lock:
                try:
                    a = MS.pixel_to_world(*data["a"]); b = MS.pixel_to_world(*data["b"])
                    path, turns, total, nwp = MS.trace(a, b)
                    self._json({"path": path, "turns": turns, "total": total, "nwp": nwp})
                except Exception as e:
                    self._json({"error": str(e)}, 500)
        elif self.path == "/save":
            with MS.lock:
                try:
                    a = MS.pixel_to_world(*data["a"]); b = MS.pixel_to_world(*data["b"])
                    p = f"premade_routes/route_{MS.map_name}_custom.json"
                    n = MS.save_route_file(a, b, p); self._json({"path": p, "nwp": n})
                except Exception as e:
                    self._json({"error": str(e)}, 500)
        elif self.path == "/drive":
            # live-switch: snap A to nearest spawn, save the route JSON from
            # that spawn to B, then POST {route_file, spawn_idx} to view_policy's
            # /set-route so the NEXT episode spawns at A + drives the route.
            with MS.lock:
                try:
                    a = MS.pixel_to_world(*data["a"]); b = MS.pixel_to_world(*data["b"])
                    sidx, sp = MS.nearest_spawn(a)
                    p = f"premade_routes/route_{MS.map_name}_live_{sidx}.json"
                    n = MS.save_route_file(sp.location, b, p)
                except Exception as e:
                    self._json({"error": f"plan failed: {e}"}, 500); return
            # hand off to the drive view (view_policy :8099 /set-route)
            try:
                payload = json.dumps({"route_file": p, "spawn_idx": sidx}).encode()
                req = urllib.request.Request(
                    f"{VIEW_POLICY_URL}/set-route", data=payload,
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    self._json({"status": f"sent to drive view (spawn #{sidx}, {n} wp): "
                                + resp.read().decode()[:200],
                                "route_file": p, "spawn_idx": sidx, "nwp": n})
            except Exception as e:
                # view_policy not running yet / wrong port -- still saved the file,
                # tell the user the manual fallback.
                self._json({"status": f"route saved → {p} (spawn #{sidx}, {n} wp) but "
                            f"view_policy on {VIEW_POLICY_URL} didn't answer: {e}. "
                            f"Start it: .venv/bin/python view_policy.py --map "
                            f"{MS.map_name} --use-route --no-coco",
                            "route_file": p, "spawn_idx": sidx, "nwp": n})
        else:
            self.send_error(404)


def main():
    global PORT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--reload", default=None, help="load this map first (DISRUPTIVE: "
                    "interrupts a live sync eval/PPO). Leave unset to use current world.")
    args = ap.parse_args()
    PORT = args.port
    MS.build(load_map=args.reload)
    httpd = ThreadingHTTPServer((HOST, PORT), _Handler)
    print(f"\n  FULL-SCREEN route planner on  http://localhost:{PORT}  "
          f"(LAN: http://192.168.0.68:{PORT})\n"
          f"  click A (green) then B (red) -> shortest route + turn-by-turn.\n"
          f"  'drive this route' -> view_policy :8099 /set-route (next episode).\n")
    httpd.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
