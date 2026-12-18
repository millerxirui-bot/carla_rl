"""Thin HTTP client for the COCO pre-trained YOLO perception service.

Lives in the carla_rl venv (PPO's torch) and talks to coco_perception_server.py
(sign_detect venv, ultralytics torch) over localhost HTTP with stdlib urllib
ONLY -- the two torch installs never meet.

The COCO model detects everything (cars, peds, trucks, buses, traffic lights,
stop signs, ...) from PRE-TRAINED weights -- no custom training. For traffic
lights it also returns the lit COLOUR the server read (red/yellow/green/off)
by cropping the box + HSV. This is the honest "read from pixels" perception
layer vs CARLA ground-truth.

A CocoPerception that cannot reach the server returns [] (perception-lost ->
the env falls back to ground-truth TL obs; never breaks the loop). Distance
is a rough pinhole from the bbox height (only needs the ~15 m brake zone,
not a speedometer).

Design note: this is a PERCEPTION signal, not a supervisor veto. The traffic
-light state feeds the policy's observation slot (red/yellow one-hot +
distance) so the POLICY'S learned red-stop behaviour acts on vision-read
lights -- no hard veto layer, per the user's "without supervisor" directive.
"""
from __future__ import annotations

import json
import math
import urllib.request
from typing import Optional


class Detection:
    __slots__ = ("cls", "class_id", "conf", "bbox", "dist_m", "state")

    def __init__(self, class_id: int, cls: str, conf: float,
                 bbox: list, dist_m: float, state: Optional[str] = None):
        self.class_id = class_id
        self.cls = cls
        self.conf = conf
        self.bbox = bbox            # [x1,y1,x2,y2] px in the perception-cam frame
        self.dist_m = dist_m
        self.state = state          # "red"/"yellow"/"green"/"off" for traffic lights, else None

    def __repr__(self) -> str:
        s = f" state={self.state}" if self.state else ""
        return (f"Detection({self.cls} conf={self.conf:.2f} "
                f"bbox={self.bbox} dist={self.dist_m:.1f}m{s})")


# COCO class ids we surface to the driver / annotation (the rest are drawn but
# not fed to the obs). Keep this small so the obs distribution stays stable.
TL_CLASS = 9          # "traffic light"
STOP_SIGN_CLASS = 11  # "stop sign"
CAR_CLASSES = {2, 5, 7}   # car, bus, truck
PED_CLASS = 0          # person


class CocoPerception:
    """Client for coco_perception_server. Reconnects lazily; fails to []."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8101,
                 timeout: float = 0.25,
                 cam_h_px: int = 320, fov_deg: float = 90.0,
                 tl_height_m: float = 0.45,
                 conf_min: float = 0.20):
        self.url = f"http://{host}:{port}/detect"
        self.timeout = timeout
        self.conf_min = conf_min
        # pinhole focal length in pixels (perception-cam frame)
        self._f_px = (cam_h_px / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        self._tl_h = tl_height_m
        self._up: Optional[bool] = None

    def _dist(self, bbox, height_m: float) -> float:
        h_px = max(1.0, float(bbox[3]) - float(bbox[1]))
        return height_m * self._f_px / h_px

    def detect(self, frame_rgb) -> list:
        """frame_rgb: HxWx3 uint8 RGB ndarray. -> list[Detection]. [] on failure."""
        import numpy as np
        try:
            arr = np.asarray(frame_rgb).astype("uint8", copy=False)
            h, w = int(arr.shape[0]), int(arr.shape[1])
            body = arr.tobytes()
        except Exception:
            self._up = False
            return []
        req = urllib.request.Request(
            self.url, data=body, method="POST",
            headers={"Content-Type": "application/octet-stream",
                     "X-Width": str(w), "X-Height": str(h)})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                payload = json.loads(r.read().decode())
        except Exception:
            self._up = False
            return []
        self._up = True
        if not payload.get("ok"):
            return []
        out = []
        for d in payload.get("detections", []):
            if d.get("conf", 0.0) < self.conf_min:
                continue
            cls_id = int(d["class_id"])
            # distance: traffic lights + stop signs use their physical height;
            # vehicles use a car-body height; peds use ~1.7 m.
            if cls_id == TL_CLASS:
                hm = self._tl_h
            elif cls_id == STOP_SIGN_CLASS:
                hm = 0.60
            elif cls_id in CAR_CLASSES:
                hm = 1.50
            elif cls_id == PED_CLASS:
                hm = 1.70
            else:
                hm = 1.0   # rough default (drawn but not fed to obs)
            out.append(Detection(
                class_id=cls_id,
                cls=str(d["class"]),
                conf=float(d["conf"]),
                bbox=[float(v) for v in d["bbox"]],
                dist_m=self._dist(d["bbox"], hm),
                state=d.get("state"),
            ))
        return out

    @property
    def up(self) -> bool:
        return bool(self._up)
