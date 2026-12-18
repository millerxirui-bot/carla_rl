"""Ground-truth annotation layer for the CARLA env.

Uses CARLA's OWN ground truth (every traffic light's 3D box + colour state,
every stop sign's box, every stop-line / STOP floor marking) and projects it
onto the RGB camera frame as labelled boxes / masks -- FREE labels, no manual
annotation needed. This is the "annotate so it learns to SEE STOP and lights"
layer the user asked for.

Two consumers:
  1. draw(rgb, anns)         -- overlays boxes on the dashcam feed (viewer /
                               debug; builds trust that the labels exist and
                               are correct).
  2. label_vec(anns)         -- a fixed structured vector (light colour +
                               position + stop-sign + stop-line presence /
                               distance) for a future auxiliary perception
                               loss, so the RGB CNN learns to predict these
                               from pixels (generalises off the privileged
                               state).

Camera geometry: the RGB camera is mounted at Location(x=2.0, z=1.4) with
pitch=0 on the ego (spawn_utils.SensorManager.add_rgb_camera), so the camera
world transform == ego transform + that offset, and the camera looks along the
ego forward. We project with a manual pinhole (x=fwd, y=right, z=up; v flipped
so up = top of image) -- no dependency on the CARLA matrix API, which is
version-flaky.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:  # carla only needed at runtime
    import carla  # type: ignore
except Exception:  # pragma: no cover
    carla = None  # type: ignore


# -- projection ---------------------------------------------------------------

def _project_point(loc, cam_loc, fwd, right, up, fov_deg, W, H):
    """World Location -> (u, v, depth) in the 80x160 RGB image, or None if
    behind the camera. Pinhole: camera x=forward, y=right, z=up; image u=right,
    v=down (so up -> smaller v = top)."""
    dx = loc.x - cam_loc.x
    dy = loc.y - cam_loc.y
    dz = loc.z - cam_loc.z
    fwd_d = dx * fwd.x + dy * fwd.y + dz * fwd.z       # forward depth (cam x)
    if fwd_d <= 0.3:
        return None
    right_d = dx * right.x + dy * right.y + dz * right.z   # cam y (right)
    up_d = dx * up.x + dy * up.y + dz * up.z               # cam z (up)
    f = (W / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    u = W / 2.0 + f * (right_d / fwd_d)
    v = H / 2.0 - f * (up_d / fwd_d)        # up_d>0 (above cam) -> top of image
    return (u, v, fwd_d)


def _project_bbox(bbox, actor_tf, cam_loc, fwd, right, up, fov_deg, W, H):
    """carla.BoundingBox + the actor's world Transform -> 2D box
    (u0,v0,u1,v1,depth) or None.

    CARLA 0.9.16: BoundingBox.get_world_vertices(self, Transform bbox_transform)
    -- takes a single carla.Transform (the actor's world transform), NOT
    separate location/rotation. Projects all 8 world vertices and takes the
    image-space bounding rectangle. Vertices behind the camera are dropped
    (a light partly in frame still draws, clipped to image bounds).
    """
    try:
        verts = bbox.get_world_vertices(actor_tf)
    except Exception:
        return None
    us, vs, ds = [], [], []
    for vt in verts:
        p = _project_point(vt, cam_loc, fwd, right, up, fov_deg, W, H)
        if p is not None:
            us.append(p[0]); vs.append(p[1]); ds.append(p[2])
    if not us:
        return None
    u0 = max(0.0, min(us)); u1 = min(float(W), max(us))
    v0 = max(0.0, min(vs)); v1 = min(float(H), max(vs))
    depth = min(ds) if ds else 0.0
    return (u0, v0, u1, v1, depth)


def _cam_basis(env_tf):
    """Camera world location + forward/right/up unit vectors, given the ego
    transform (camera is ego_tf + offset (2.0 fwd, 1.4 up), pitch=0)."""
    loc = env_tf.location
    fwd = env_tf.get_forward_vector()
    right = env_tf.get_right_vector()
    up = env_tf.get_up_vector()
    cam_loc = carla.Location(  # type: ignore[attr-defined]
        x=loc.x + 2.0 * fwd.x + 1.4 * up.x,
        y=loc.y + 2.0 * fwd.y + 1.4 * up.y,
        z=loc.z + 2.0 * fwd.z + 1.4 * up.z,
    )
    return cam_loc, fwd, right, up


# -- annotation records -------------------------------------------------------

# light colour codes (for the structured label vector):
#   0 = no light ahead, 1 = red, 2 = yellow, 3 = green
_COLOUR = {0: "none", 1: "red", 2: "yellow", 3: "green"}
_BGR = {  # OpenCV BGR drawing colours
    "red": (0, 0, 255),
    "yellow": (0, 200, 255),
    "green": (0, 220, 0),
    "stop": (255, 255, 255),
    "stopline": (255, 0, 255),
    "yield": (0, 200, 255),     # yellow (same as yellow light)
    "speed": (0, 165, 255),     # orange
    "unknown": (128, 128, 128),  # grey (untyped sign)
    "vehicle": (255, 255, 0),    # cyan
    "pedestrian": (0, 255, 100),  # lime
    "obstacle": (80, 80, 200),    # warm red/brown
}


@dataclass
class Anno:
    kind: str            # "light"|"stopsign"|"yieldsign"|"speedsign"|"unknownsign"|
                         # "stopline"|"vehicle"|"pedestrian"|"obstacle"
    box: tuple | None    # (u0,v0,u1,v1,depth) in pixels / metres, or None
    label: str            # text drawn on the box
    color: str           # key into _BGR
    dist: float          # metres (for the structured vector)


class Annotator:
    """Produces ground-truth annotations for the env's current frame.

    Reuses the env's cached _tl_actors / _sign_actors (set at reset) and the
    ego transform. Call .frame() once per step (after the world has ticked);
    it returns a list[Anno]. Then either draw(rgb, anns) or label_vec(anns).
    """

    def __init__(self, env, max_dist: float = 80.0):
        self.env = env
        self.max_dist = max_dist
        self.W = env.cfg["obs_width"]
        self.H = env.cfg["obs_height"]
        self.fov = env.cfg["fov"]

    def frame(self) -> list:
        anns = []
        env = self.env
        if env._ego is None or carla is None:
            return anns
        try:
            tf = env._ego.get_transform()
        except Exception:
            return anns
        cam_loc, fwd, right, up = _cam_basis(tf)
        try:
            loc = env._ego.get_location()
        except Exception:
            return anns

        # --- traffic lights: 3D box projected, coloured by state ---------
        try:
            tl_actors = env._tl_actors or []
        except AttributeError:
            tl_actors = []
        for tl in tl_actors:
            try:
                st = tl.get_state()
                if st == carla.TrafficLightState.Red:  # type: ignore[attr-defined]
                    color, code = "red", 1
                elif st == carla.TrafficLightState.Yellow:  # type: ignore[attr-defined]
                    color, code = "yellow", 2
                elif st == carla.TrafficLightState.Green:  # type: ignore[attr-defined]
                    color, code = "green", 3
                else:
                    continue
                tl_loc = tl.get_transform().location
                d = math.hypot(tl_loc.x - loc.x, tl_loc.y - loc.y)
                if d > self.max_dist:
                    continue
                # only lights generally ahead (don't draw ones behind us)
                if ((tl_loc.x - loc.x) * fwd.x +
                        (tl_loc.y - loc.y) * fwd.y) < -5.0:
                    continue
                box = _project_bbox(tl.bounding_box, tl.get_transform(),
                                    cam_loc, fwd, right, up,
                                    self.fov, self.W, self.H)
                anns.append(Anno("light", box, color.upper(), color, d))
            except Exception:
                continue

        # --- stop signs: pole-sign box + "STOP" label ---------------------
        try:
            sign_actors = env._sign_actors or []
        except AttributeError:
            sign_actors = []
        for sg in sign_actors:
            try:
                tid = sg.type_id
                # branch on sign type: stop / yield / speed-limit (skip unknown)
                if tid == "traffic.stop":
                    kind, label, color = "stopsign", "STOP", "stop"
                elif "yield" in tid:
                    kind, label, color = "yieldsign", "YIELD", "yield"
                elif "speed_limit" in tid:
                    # "traffic.speed_limit.30" -> "30"; fall back to "SPEED"
                    tail = tid.rsplit(".", 1)[-1]
                    label = tail if tail.isdigit() else "SPEED"
                    kind, color = "speedsign", "speed"
                else:
                    # traffic.unknown -- a sign CARLA doesn't sub-classify;
                    # tag it so the aux head still sees "a sign is present
                    # here" rather than dropping it entirely.
                    kind, label, color = "unknownsign", "SIGN?", "unknown"
                sl = sg.get_transform().location
                d = math.hypot(sl.x - loc.x, sl.y - loc.y)
                if d > self.max_dist:
                    continue
                if ((sl.x - loc.x) * fwd.x +
                        (sl.y - loc.y) * fwd.y) < -5.0:
                    continue
                box = _project_bbox(sg.bounding_box, sg.get_transform(),
                                    cam_loc, fwd, right, up,
                                    self.fov, self.W, self.H)
                anns.append(Anno(kind, box, label, color, d))
            except Exception:
                continue

        # --- vehicles (NPC traffic) --------------------------------------
        # annotate every visible NPC vehicle so the aux head can learn to
        # SEE cars (the collision-relevant class). _traffic holds spawned
        # NPC vehicles; the ego is a separate actor, excluded by id.
        try:
            veh_actors = env._traffic or []
        except AttributeError:
            veh_actors = []
        ego_id = env._ego.id if env._ego is not None else -1
        for vh in veh_actors:
            try:
                if vh.id == ego_id:
                    continue
                vl = vh.get_transform().location
                d = math.hypot(vl.x - loc.x, vl.y - loc.y)
                if d > self.max_dist:
                    continue
                if ((vl.x - loc.x) * fwd.x +
                        (vl.y - loc.y) * fwd.y) < -5.0:
                    continue
                box = _project_bbox(vh.bounding_box, vh.get_transform(),
                                    cam_loc, fwd, right, up,
                                    self.fov, self.W, self.H)
                anns.append(Anno("vehicle", box, "CAR", "vehicle", d))
            except Exception:
                continue

        # --- pedestrians (walkers) ---------------------------------------
        try:
            ped_actors = env._walkers or []
        except AttributeError:
            ped_actors = []
        for pd in ped_actors:
            try:
                pl = pd.get_transform().location
                d = math.hypot(pl.x - loc.x, pl.y - loc.y)
                if d > self.max_dist:
                    continue
                if ((pl.x - loc.x) * fwd.x +
                        (pl.y - loc.y) * fwd.y) < -5.0:
                    continue
                box = _project_bbox(pd.bounding_box, pd.get_transform(),
                                    cam_loc, fwd, right, up,
                                    self.fov, self.W, self.H)
                anns.append(Anno("pedestrian", box, "PED", "pedestrian", d))
            except Exception:
                continue

        # --- obstacles (static roadwork / debris props) ------------------
        try:
            obs_actors = env._obstacles or []
        except AttributeError:
            obs_actors = []
        for ob in obs_actors:
            try:
                ol = ob.get_transform().location
                d = math.hypot(ol.x - loc.x, ol.y - loc.y)
                if d > self.max_dist:
                    continue
                if ((ol.x - loc.x) * fwd.x +
                        (ol.y - loc.y) * fwd.y) < -5.0:
                    continue
                box = _project_bbox(ob.bounding_box, ob.get_transform(),
                                    cam_loc, fwd, right, up,
                                    self.fov, self.W, self.H)
                anns.append(Anno("obstacle", box, "OBS", "obstacle", d))
            except Exception:
                continue

        # --- stop LINE / STOP floor marking (from the nearest red light) -
        # get_stop_waypoints() returns the lane stop-line waypoints -- the
        # white line (and STOP text) painted on the road where the car must
        # halt. Project the line as a magenta segment on the road.
        stopline = self._nearest_stopline(loc, fwd, tl_actors)
        if stopline is not None:
            wp, d = stopline
            try:
                # project the waypoint's left/right edges (the line spans
                # the lane) -- wp.left/right give the lane edges
                left = wp.get_left_lane()
                right_l = wp.get_right_lane()
                pts = [wp.transform.location]
                if left is not None:
                    pts.append(left.transform.location)
                if right_l is not None:
                    pts.append(right_l.transform.location)
                proj = []
                for p in pts:
                    pp = _project_point(p, cam_loc, fwd, right, up,
                                        self.fov, self.W, self.H)
                    if pp is not None:
                        proj.append(pp)
                if proj:
                    us = [p[0] for p in proj]; vs = [p[1] for p in proj]
                    box = (min(us), min(vs), max(us), max(vs),
                           min(p[2] for p in proj))
                    anns.append(Anno("stopline", box, "STOP-LINE",
                                     "stopline", d))
            except Exception:
                pass

        return anns

    def _nearest_stopline(self, loc, fwd, tl_actors):
        """Nearest red/yellow traffic light's stop-line waypoint ahead within
        max_dist. Returns (waypoint, dist) or None."""
        best = None
        best_d = self.max_dist
        for tl in tl_actors:
            try:
                st = tl.get_state()
                if st not in (carla.TrafficLightState.Red,  # type: ignore[attr-defined]
                              carla.TrafficLightState.Yellow):  # type: ignore[attr-defined]
                    continue
                wps = tl.get_stop_waypoints()
                if not wps:
                    continue
                for wp in wps:
                    wpl = wp.transform.location
                    d = math.hypot(wpl.x - loc.x, wpl.y - loc.y)
                    if d >= best_d:
                        continue
                    if ((wpl.x - loc.x) * fwd.x +
                            (wpl.y - loc.y) * fwd.y) < 0.0:
                        continue
                    best_d = d
                    best = (wp, d)
            except Exception:
                continue
        return best

    # -- consumers -----------------------------------------------------------

    def draw(self, rgb: np.ndarray, anns: list) -> np.ndarray:
        """Overlay annotation boxes + labels on an RGB frame (HxWx3 uint8).
        Returns a new BGR uint8 frame for cv2 imencode."""
        import cv2
        # rgb is channels-last (H,W,3); view_policy uses the last 3 channels.
        bgr = rgb[:, :, ::-1].copy()
        H, W = bgr.shape[:2]
        # scale font/thickness to the small 80x160 frame; the viewer upscales
        thick = 1
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.3
        for a in anns:
            if a.box is None:
                continue
            u0, v0, u1, v1, _ = a.box
            col = _BGR.get(a.color, (200, 200, 200))
            cv2.rectangle(bgr, (int(u0), int(v0)), (int(u1), int(v1)),
                          col, thick)
            cv2.putText(bgr, a.label, (int(u0), max(8, int(v0) - 1)),
                        font, fs, col, 1, cv2.LINE_AA)
        return bgr

    def label_vec(self, anns: list) -> np.ndarray:
        """Fixed structured annotation vector for a future auxiliary
        perception loss (so the RGB CNN learns to predict light colour +
        stop-sign + yield + speed-limit + stop-line + vehicle + pedestrian
        + obstacle presence/position from pixels).

        Layout (21 floats):
          light_colour (4 one-hot: none/red/yellow/green),
          light_u_norm (-1..1, image-x of the nearest light centre; -1 if none),
          light_dist_norm (0..1 of max_dist),
          stop_present (0/1),
          stop_dist_norm,
          stopline_present (0/1),
          stopline_dist_norm,
          yield_present (0/1),
          yield_dist_norm,
          speed_present (0/1),
          speed_dist_norm,
          vehicle_present (0/1),
          vehicle_dist_norm,
          pedestrian_present (0/1),
          pedestrian_dist_norm,
          obstacle_present (0/1),
          obstacle_dist_norm,
          density (count/10)
        """
        v = np.zeros(21, dtype=np.float32)
        max_d = self.max_dist
        # nearest ann of each kind
        nearest_light = None
        nearest_stop = None
        nearest_line = None
        nearest_yield = None
        nearest_speed = None
        nearest_veh = None
        nearest_ped = None
        nearest_obs = None
        for a in anns:
            if a.kind == "light":
                if (nearest_light is None or a.dist < nearest_light.dist):
                    nearest_light = a
            elif a.kind == "stopsign":
                if nearest_stop is None or a.dist < nearest_stop.dist:
                    nearest_stop = a
            elif a.kind == "stopline":
                if nearest_line is None or a.dist < nearest_line.dist:
                    nearest_line = a
            elif a.kind == "yieldsign":
                if (nearest_yield is None or a.dist < nearest_yield.dist):
                    nearest_yield = a
            elif a.kind == "speedsign":
                if (nearest_speed is None or a.dist < nearest_speed.dist):
                    nearest_speed = a
            elif a.kind == "vehicle":
                if (nearest_veh is None or a.dist < nearest_veh.dist):
                    nearest_veh = a
            elif a.kind == "pedestrian":
                if (nearest_ped is None or a.dist < nearest_ped.dist):
                    nearest_ped = a
            elif a.kind == "obstacle":
                if (nearest_obs is None or a.dist < nearest_obs.dist):
                    nearest_obs = a
        if nearest_light is not None:
            code = {"red": 1, "yellow": 2, "green": 3}.get(nearest_light.color, 0)
            v[code] = 1.0
            if nearest_light.box is not None:
                u0, v0, u1, v1, d = nearest_light.box
                uc = (u0 + u1) / 2.0 / self.W
                v[4] = max(0.0, min(1.0, uc)) * 2 - 1  # -1..1
                v[5] = min(1.0, d / max_d)
        else:
            v[0] = 1.0  # "no light"
        if nearest_stop is not None:
            v[6] = 1.0
            v[7] = min(1.0, nearest_stop.dist / max_d)
        if nearest_line is not None:
            v[8] = 1.0
            v[9] = min(1.0, nearest_line.dist / max_d)
        if nearest_yield is not None:
            v[10] = 1.0
            v[11] = min(1.0, nearest_yield.dist / max_d)
        if nearest_speed is not None:
            v[12] = 1.0
            v[13] = min(1.0, nearest_speed.dist / max_d)
        if nearest_veh is not None:
            v[14] = 1.0
            v[15] = min(1.0, nearest_veh.dist / max_d)
        if nearest_ped is not None:
            v[16] = 1.0
            v[17] = min(1.0, nearest_ped.dist / max_d)
        if nearest_obs is not None:
            v[18] = 1.0
            v[19] = min(1.0, nearest_obs.dist / max_d)
        v[20] = float(len(anns)) / 10.0  # density hint
        return v
