"""Danger-zone violation logic: one alert per worker per violation event.

Per track we keep an exponential moving average (EMA) of the probability that the
worker is missing a helmet and missing a vest. Frame-level evidence:
  no_helmet detected  -> 1.0      helmet detected -> 0.0
  nothing assigned    -> keep previous value (occluded head is NOT evidence of a violation)
The EMA plus hysteresis (enter at on_thresh, leave at off_thresh) removes the
frame-to-frame flicker that otherwise produces duplicate alerts.

A violation EVENT starts when the smoothed state is "missing" AND the worker's
foot point (bottom-centre of the box) is inside the danger-zone polygon. An alert
fires once the event has lasted `min_seconds`. The same track cannot alert again
for the same PPE type until it has been compliant (or out of zone) for `rearm_seconds`.
Time is taken from the video timestamp, not wall clock, so results are reproducible.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class TrackState:
    ema: dict = field(default_factory=lambda: {"helmet": 0.0, "vest": 0.0})
    missing: dict = field(default_factory=lambda: {"helmet": False, "vest": False})
    since: dict = field(default_factory=lambda: {"helmet": None, "vest": None})   # violation start time
    fired: dict = field(default_factory=lambda: {"helmet": False, "vest": False})
    ok_since: dict = field(default_factory=lambda: {"helmet": None, "vest": None})
    seen: bool = False


class ViolationEngine:
    def __init__(self, cfg, frame_wh):
        self.c = cfg
        w, h = frame_wh
        self.zone = (np.array(cfg["zone"], np.float32) * [w, h]).astype(np.int32)
        self.zone_name = cfg.get("zone_name", "zone")
        self.tracks = {}

    def in_zone(self, box):
        foot = (float((box[0] + box[2]) / 2), float(box[3]))
        return cv2.pointPolygonTest(self.zone, foot, False) >= 0

    def update(self, t_sec, workers):
        """workers: list of dicts with track_id, box, helmet, vest (True/False/None).
        Returns list of new alert dicts raised at this timestamp. Adds 'status' to each worker."""
        a = self.c["ema_alpha"]
        alerts = []
        for w in workers:
            st = self.tracks.setdefault(w["track_id"], TrackState())
            inside = self.in_zone(w["box"])
            w["in_zone"] = inside
            w["status"] = {}
            for item in ("helmet", "vest"):
                obs = w[item]
                if obs is not None:
                    x = 0.0 if obs else 1.0
                    st.ema[item] = (1 - a) * st.ema[item] + a * x
                if st.missing[item]:
                    st.missing[item] = st.ema[item] > self.c["off_thresh"]
                else:
                    st.missing[item] = st.ema[item] >= self.c["on_thresh"]

                violating = st.missing[item] and inside
                if violating:
                    st.ok_since[item] = None
                    if st.since[item] is None:
                        st.since[item] = t_sec
                    dur = t_sec - st.since[item]
                    if dur >= self.c["min_seconds"] and not st.fired[item]:
                        st.fired[item] = True
                        alerts.append(dict(track_id=w["track_id"], violation=f"no_{item}", t=t_sec,
                                           duration=round(dur, 2), zone=self.zone_name,
                                           box=[int(v) for v in w["box"]]))
                    w["status"][item] = "ALERT" if st.fired[item] else f"{dur:.1f}s"
                else:
                    st.since[item] = None
                    if st.ok_since[item] is None:
                        st.ok_since[item] = t_sec
                    if st.fired[item] and t_sec - st.ok_since[item] >= self.c["rearm_seconds"]:
                        st.fired[item] = False
                    w["status"][item] = "missing" if st.missing[item] else "ok"
            st.seen = True
        return alerts
