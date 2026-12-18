#!/usr/bin/env python
"""A->B route planner + turn-by-turn instructions for the CARLA world map.

Given a start point A and a destination B (by spawn-point index, or by x,y
coordinates), this connects to the running CARLA server (READ-ONLY -- no world
tick, safe to run alongside a live eval/PPO), builds the GlobalRoutePlanner on
the current map's road topology, traces a route A->B, and:

  1. prints the turn-by-turn driving instructions (distance + maneuver);
  2. saves a premade route JSON (premade_routes/route_<map>_<a>_to_<b>.json)
     that the env can replay verbatim via options={"route_file": <path>};
  3. draws a top-down SVG map of the path (A=green, B=red, route=polyline).

This is the "give it a map of the world, let it find a way from A to B, and
follow those instructions" layer -- the planner finds the way; the env's
route-command obs (13th state) feeds those instructions to the policy.

Usage:
    .venv/bin/python route_tool.py --map Town03 --from 5 --to 12
    .venv/bin/python route_tool.py --map Town05 --from-xy 20,5 --to-xy -40,90
    .venv/bin/python route_tool.py --list-spawns --map Town05
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import carla

# vendored planner (self-contained, no carla.agents dependency)
from route_planner import GlobalRoutePlanner, GlobalRoutePlannerDAO, RoadOption


HOST = "localhost"
PORT = 2000
PREMADE_DIR = "premade_routes"

# human-readable turn label per RoadOption name
_CMD_LABEL = {
    "LEFT": "TURN LEFT",
    "RIGHT": "TURN RIGHT",
    "STRAIGHT": "GO STRAIGHT",
    "LANEFOLLOW": "lane-follow",
    "CHANGELANELEFT": "merge LEFT",
    "CHANGELANERIGHT": "merge RIGHT",
    "VOID": "-",
}


def _connect():
    c = carla.Client(HOST, PORT)
    c.set_timeout(20.0)
    return c


def _loc_of(spawn_points, idx=None, xy=None):
    """Resolve A/B to a carla.Location: by spawn index or by x,y string."""
    if idx is not None:
        if not (0 <= idx < len(spawn_points)):
            raise SystemExit(f"spawn index {idx} out of range (0..{len(spawn_points)-1})")
        return spawn_points[idx].location
    if xy is not None:
        x, y = (float(v) for v in xy.split(","))
        return carla.Location(x=x, y=y, z=0.0)
    raise SystemExit("specify --from <idx> or --from-xy x,y")


def plan(map_name: str, a_idx=None, a_xy=None, b_idx=None, b_xy=None,
         resolution: float = 2.0, out: str | None = None) -> int:
    c = _connect()
    # load the requested map (only if different from the current world).
    world = c.get_world()
    cur = world.get_map().name
    # CARLA map names can be "Town03" or "/Game/Carla/Maps/Town03/Town03";
    # only load_world if needed (it's disruptive -- a live sync eval would be
    # interrupted). If the user wants a different map, they should set the
    # server to that map first; route_tool does NOT force it by default.
    short = cur.split("/")[-1] if "/" in cur else cur
    if map_name and map_name != short and not cur.endswith(map_name):
        print(f"[route_tool] NOTE: server currently on '{short}', not '{map_name}'.")
        print(f"  Loading a different map would interrupt a live eval/PPO (sync exclusive).")
        print(f"  Planning on '{short}' instead. To plan on {map_name}, set the server to it first.")
    wmap = world.get_map()
    spawns = wmap.get_spawn_points()
    print(f"[route_tool] map={short}  spawn_points={len(spawns)}  resolution={resolution}m")

    a = _loc_of(spawns, a_idx, a_xy)
    b = _loc_of(spawns, b_idx, b_xy)
    a_tag = f"spawn#{a_idx}" if a_idx is not None else f"xy({a.x:.1f},{a.y:.1f})"
    b_tag = f"spawn#{b_idx}" if b_idx is not None else f"xy({b.x:.1f},{b.y:.1f})"
    crow = a.distance(b)
    print(f"[route_tool] A={a_tag} ({a.x:+.1f},{a.y:+.1f})  B={b_tag} ({b.x:+.1f},{b.y:+.1f})")
    print(f"[route_tool] straight-line A->B = {crow:.1f} m")

    print(f"[route_tool] building road topology graph (this can take ~10-60s on big maps)...")
    dao = GlobalRoutePlannerDAO(wmap, resolution)
    grp = GlobalRoutePlanner(dao)
    grp.setup()
    route = grp.trace_route(a, b)
    print(f"[route_tool] route found: {len(route)} waypoints")

    # --- turn-by-turn instructions (collapse runs of LANEFOLLOW into legs) ---
    legs = []  # (start_dist_m, maneuver_label, at_loc)
    dist = 0.0
    prev = None
    for i, (wp, ro) in enumerate(route):
        if i > 0:
            dist += route[i - 1][0].transform.location.distance(
                wp.transform.location)
        name = getattr(ro, "name", str(ro))
        if name in ("LANEFOLLOW", "VOID"):
            continue
        # dedup back-to-back identical maneuvers
        if prev == name:
            continue
        legs.append((dist, _CMD_LABEL.get(name, name),
                     wp.transform.location))
        prev = name
    total = dist + (route[-1][0].transform.location.distance(b)
                    if route else 0.0)

    print("\n=== TURN-BY-TURN INSTRUCTIONS (A -> B) ===")
    if not legs:
        print("  (no turns -- the route is a straight / lane-follow)")
    for d, label, loc in legs:
        print(f"  at {d:6.1f} m  ({loc.x:+7.1f},{loc.y:+7.1f})  ->  {label}")
    print(f"  arrive at {total:6.1f} m  ->  DESTINATION B")
    print(f"total route length: {total:.1f} m over {len(route)} waypoints "
          f"({len(legs)} maneuver(s))\n")

    # --- save premade route JSON ---
    os.makedirs(PREMADE_DIR, exist_ok=True)
    out_path = out or os.path.join(
        PREMADE_DIR, f"route_{short}_{a_tag.replace('#','')}_to_{b_tag.replace('#','')}.json"
    )
    wps = [{"x": float(wp.transform.location.x),
            "y": float(wp.transform.location.y),
            "z": float(wp.transform.location.z),
            "cmd": getattr(ro, "name", str(ro))} for wp, ro in route]
    with open(out_path, "w") as f:
        json.dump({"map": short, "a": a_tag, "b": b_tag,
                   "resolution_m": resolution,
                   "waypoints": wps}, f, indent=2)
    print(f"[route_tool] saved route JSON -> {out_path}")

    # --- top-down SVG map of the path ---
    svg_path = os.path.splitext(out_path)[0] + ".svg"
    _draw_svg(route, a, b, legs, short, svg_path)
    print(f"[route_tool] saved route map   -> {svg_path}  (open in a browser)")
    return 0


def _draw_svg(route, a, b, legs, map_name, path):
    """Minimal top-down SVG: x vs y, path polyline, A/B markers, maneuver dots."""
    if not route:
        return
    xs = [wp.transform.location.x for wp, _ in route] + [a.x, b.x]
    ys = [wp.transform.location.y for wp, _ in route] + [a.y, b.y]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    span = max(maxx - minx, maxy - miny, 10.0)
    W = H = 800
    pad = 40
    s = (W - 2 * pad) / span

    def sx(x):
        return pad + (x - minx) * s

    def sy(y):
        return H - pad - (y - miny) * s  # flip y so north is up

    pts = " ".join(f"{sx(wp.transform.location.x):.1f},{sy(wp.transform.location.y):.1f}"
                   for wp, _ in route)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'style="background:#0e1116;font-family:monospace">'
           f'<text x="{pad}" y="20" fill="#8b94a3" font-size="13">'
           f'CARLA {map_name}  A->B route  ({len(route)} wp, {len(legs)} turns)'
           f'</text>']
    # axes
    svg.append(f'<line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" '
               f'stroke="#232833" stroke-width="1"/>')
    svg.append(f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{H-pad}" '
               f'stroke="#232833" stroke-width="1"/>')
    # route
    svg.append(f'<polyline points="{pts}" fill="none" stroke="#4f9cff" '
               f'stroke-width="2" stroke-linejoin="round"/>')
    # maneuver dots
    for d, label, loc in legs:
        col = "#3ecf8e" if "LEFT" in label else ("#e06c75" if "RIGHT" in label else "#e5c07b")
        svg.append(f'<circle cx="{sx(loc.x):.1f}" cy="{sy(loc.y):.1f}" r="5" fill="{col}"/>')
    # A (green) + B (red)
    svg.append(f'<circle cx="{sx(a.x):.1f}" cy="{sy(a.y):.1f}" r="8" fill="#3ecf8e" '
               f'stroke="#fff" stroke-width="2"/>')
    svg.append(f'<text x="{sx(a.x)+12:.1f}" y="{sy(a.y):.1f}" fill="#3ecf8e" font-size="14">A</text>')
    svg.append(f'<circle cx="{sx(b.x):.1f}" cy="{sy(b.y):.1f}" r="8" fill="#e06c75" '
               f'stroke="#fff" stroke-width="2"/>')
    svg.append(f'<text x="{sx(b.x)+12:.1f}" y="{sy(b.y):.1f}" fill="#e06c75" font-size="14">B</text>')
    svg.append(f'<text x="{pad}" y="{H-10}" fill="#8b94a3" font-size="11">'
               f'green=LEFT  red=RIGHT  amber=STRAIGHT  blue line=route</text>')
    svg.append('</svg>')
    with open(path, "w") as f:
        f.write("\n".join(svg))


def list_spawns(map_name: str, limit: int = 30) -> int:
    c = _connect()
    world = c.get_world()
    wmap = world.get_map()
    spawns = wmap.get_spawn_points()
    short = wmap.name.split("/")[-1] if "/" in wmap.name else wmap.name
    print(f"[route_tool] map={short}  {len(spawns)} spawn points (showing first {min(limit,len(spawns))}):")
    for i, sp in enumerate(spawns[:limit]):
        print(f"  [{i:3d}]  x={sp.location.x:+8.2f}  y={sp.location.y:+8.2f}  z={sp.location.z:+.2f}")
    if len(spawns) > limit:
        print(f"  ... ({len(spawns)-limit} more)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=None, help="CARLA map name (informational; "
                     "route_tool plans on the server's CURRENT world to avoid "
                     "interrupting a live eval)")
    ap.add_argument("--from", dest="a_idx", type=int, default=None,
                    help="start point A: spawn-point index (use --list-spawns to see them)")
    ap.add_argument("--to", dest="b_idx", type=int, default=None,
                    help="destination B: spawn-point index")
    ap.add_argument("--from-xy", dest="a_xy", default=None,
                    help="start point A as 'x,y' meters (overrides --from)")
    ap.add_argument("--to-xy", dest="b_xy", default=None,
                    help="destination B as 'x,y' meters (overrides --to)")
    ap.add_argument("--resolution", type=float, default=2.0,
                    help="m between route waypoints (planner graph resolution)")
    ap.add_argument("--out", default=None, help="output route JSON path")
    ap.add_argument("--list-spawns", action="store_true",
                    help="print spawn points + exit (use to pick A/B indices)")
    args = ap.parse_args()

    if args.list_spawns:
        return list_spawns(args.map or "")
    if args.a_idx is None and args.a_xy is None:
        ap.error("specify --from <idx> or --from-xy x,y (or --list-spawns)")
    if args.b_idx is None and args.b_xy is None:
        ap.error("specify --to <idx> or --to-xy x,y")
    return plan(args.map or "?", args.a_idx, args.a_xy, args.b_idx, args.b_xy,
                args.resolution, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
