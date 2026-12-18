"""Thin HTTP client for the YOLO26x sign-reader perception service.

Lives in the carla_rl venv (PPO's torch) and talks to sign_reader_server.py
(sign_detect venv, ultralytics torch) over localhost HTTP with stdlib urllib
ONLY -- so the two torch installs never meet and never conflict.

A SignReader that cannot reach the server returns [] (perception-lost). The
safety supervisor's R1 (lidar obstacle) + R8 (perception-loss) remain the
hardened backstops that do not depend on sign detection, so a down service
fails safe rather than breaking the env.

Distance-from-bbox is computed HERE (the env owns the camera geometry: fov,
image height, mount height). Approximate pinhole:  d ~= sign_h_m * f_px / h_px,
with f_px = (img_h/2) / tan(fov/2).  Tunable via SIGN_HEIGHT_M + a per-frame
scale.  This is deliberately rough -- it only needs to be right enough for the
supervisor's brake zone (~5-15 m), not for a speedometer.
"""
from __future__ import annotations

import io
import json
import math
import urllib.request
from typing import Optional


class Detection:
    __slots__ = ("cls", "class_id", "conf", "bbox", "dist_m")

    def __init__(self, class_id: int, cls: str, conf: float,
                 bbox: list, dist_m: float):
        self.class_id = class_id
        self.cls = cls
        self.conf = conf
        self.bbox = bbox          # [x1,y1,x2,y2] px
        self.dist_m = dist_m

    def __repr__(self) -> str:
        return (f"Detection({self.cls} conf={self.conf:.2f} "
                f"bbox={self.bbox} dist={self.dist_m:.1f}m)")


class SignReader:
    """Client for the sign_reader_server. Reconnects lazily; fails to []."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8100,
                 timeout: float = 0.20,
                 # camera geometry for the pinhole distance heuristic
                 cam_h_px: int = 480, fov_deg: float = 90.0,
                 sign_height_m: float = 0.60,
                 # RECALL (2026-10-10): lowered 0.25->0.10 to match the
                 # server's conf=0.10 so low-confidence sign detections
                 # (small/distant signs) reach the driver instead of being
                 # re-filtered client-side (user: "more boxes per frame").
                 conf_min: float = 0.10):
        self.url = f"http://{host}:{port}/detect"
        self.timeout = timeout
        self.conf_min = conf_min
        # pinhole focal length in pixels
        self._f_px = (cam_h_px / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        self._sign_h = sign_height_m
        self._up: Optional[bool] = None  # unknown until first call

    def _dist(self, bbox) -> float:
        h_px = max(1.0, float(bbox[3]) - float(bbox[1]))
        return self._sign_h * self._f_px / h_px

    def detect(self, frame_rgb) -> list:
        """frame_rgb: HxWx3 uint8 RGB ndarray. -> list[Detection]. [] on failure.

        Sends raw RGB bytes (no JPEG lib needed -- localhost handles the
        ~900KB/frame easily). Dimension goes in headers so the server reshapes.
        """
        import numpy as np  # local; the env already imports numpy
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
            out.append(Detection(
                class_id=int(d["class_id"]),
                cls=str(d["class"]),
                conf=float(d["conf"]),
                bbox=[float(v) for v in d["bbox"]],
                dist_m=self._dist(d["bbox"]),
            ))
        return out

    @property
    def up(self) -> bool:
        return bool(self._up)
