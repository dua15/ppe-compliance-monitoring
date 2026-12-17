"""End-to-end video pipeline with per-stage timing.

Stages timed separately (milliseconds per frame):
  decode  - VideoCapture.read()
  detect  - letterbox + ONNX Runtime inference + NMS
  track   - PPE-to-person association + ByteTrack update
  logic   - violation engine (EMA, zone test, timers)
  alert   - face blur + snapshot write (only on frames that raise an alert)
  draw    - overlay for the demo video (optional, excluded from 'end_to_end' core)
"""
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from .association import associate
from .detector import build_detector
from .privacy import blur_faces
from .store import AlertStore
from .tracker import ByteTracker
from .violations import ViolationEngine

STAGES = ["decode", "detect", "track", "logic", "alert", "draw"]
GREEN, RED, AMBER, GREY = (60, 180, 75), (40, 40, 230), (0, 170, 255), (160, 160, 160)


def draw(frame, workers, zone, alerts_total):
    cv2.polylines(frame, [zone], True, AMBER, 2)
    for w in workers:
        x1, y1, x2, y2 = [int(v) for v in w["box"]]
        st = w.get("status", {})
        alert = "ALERT" in st.values()
        missing = any(v != "ok" for v in st.values())
        col = RED if alert else AMBER if missing else GREEN
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        sym = lambda v: "?" if v is None else ("Y" if v else "N")
        label = f"ID{w['track_id']} H:{sym(w['helmet'])} V:{sym(w['vest'])}"
        if alert:
            label += " ALERT"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), col, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, f"alerts: {alerts_total}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 2)
    return frame


class Pipeline:
    def __init__(self, cfg, weights=None, source_name="cam0", store=True, fps=25.0, frame_wh=(1920, 1080),
                 detector=None, reset_ids=True):
        self.cfg = cfg
        self.det = detector or build_detector(cfg, weights)   # one detector can be shared by many streams
        a = cfg["association"]
        self.pose = None
        if a.get("method", "box") == "pose":
            from .pose import PoseEstimator
            self.pose = PoseEstimator(a["pose_weights"], imgsz=a.get("pose_imgsz", 480),
                                      device=cfg["model"].get("device", "CPU"))
        self.last_pose = None
        if reset_ids:
            ByteTracker.reset_ids()
        self.tracker = ByteTracker(frame_rate=fps, **cfg["tracker"])
        self.engine = ViolationEngine(cfg["violation"], frame_wh)
        self.store = AlertStore(**{k: cfg["storage"][k] for k in ("db", "snapshot_dir", "retention_days")}) if store else None
        self.source = source_name
        self.alerts = []
        self.times = {s: [] for s in STAGES}

    def step(self, frame, t_sec, do_draw=False):
        t0 = time.perf_counter()
        det = self.det(frame)
        self.last_pose = self.pose(frame) if self.pose else None   # pose time counts as 'detect'
        t1 = time.perf_counter()
        people = associate(det, self.cfg["association"], self.last_pose)
        boxes = np.array([p["box"] for p in people]).reshape(-1, 4)
        scores = np.array([p["score"] for p in people])
        tracks = self.tracker.update(boxes, scores)
        workers = []
        for tr in tracks:
            p = people[tr.det_index]
            workers.append(dict(track_id=tr.id, box=tr.box.clip(0), helmet=p["helmet"], vest=p["vest"]))
        t2 = time.perf_counter()
        new_alerts = self.engine.update(t_sec, workers)
        t3 = time.perf_counter()
        if new_alerts:
            self.alerts.extend(new_alerts)
            if self.store:
                blurred = blur_faces(frame, boxes, self.cfg["privacy"]) if self.cfg["privacy"]["blur_faces"] else frame
                for a in new_alerts:
                    a["snapshot"] = str(self.store.add(self.source, a, blurred))
        t4 = time.perf_counter()
        if do_draw:
            if self.last_pose is not None:
                from .pose import draw_skeleton
                draw_skeleton(frame, self.last_pose[1])
            draw(frame, workers, self.engine.zone, len(self.alerts))
        t5 = time.perf_counter()
        for k, v in zip(STAGES[1:], (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
            self.times[k].append(v * 1000)
        return workers, new_alerts, det


def run_video(cfg, video, weights=None, out_video=None, store=True, max_frames=None, show=False):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    pipe = Pipeline(cfg, weights, source_name=Path(video).name, store=store, fps=fps, frame_wh=wh)
    writer = None
    if out_video:
        Path(out_video).parent.mkdir(parents=True, exist_ok=True)
        # H.264 plays in browsers/VS Code/Windows players; mp4v only as a fallback
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"avc1"), fps, wh)
        if not writer.isOpened():
            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, wh)
    proc = psutil.Process()
    proc.cpu_percent(None)
    peak_rss, n = proc.memory_info().rss, 0
    per_frame = []
    wall0 = time.perf_counter()
    while True:
        t = time.perf_counter()
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        pipe.times["decode"].append((time.perf_counter() - t) * 1000)
        workers, _, _ = pipe.step(frame, n / fps, do_draw=bool(writer or show))
        per_frame.append(dict(frame=n, t=n / fps, workers=[
            dict(track_id=w["track_id"], box=[round(float(v), 1) for v in w["box"]], helmet=w["helmet"],
                 vest=w["vest"], in_zone=w["in_zone"], status=w["status"]) for w in workers]))
        if writer:
            writer.write(frame)
        if show:
            cv2.imshow("PPE monitor", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        n += 1
        if n % 10 == 0:
            peak_rss = max(peak_rss, proc.memory_info().rss)
    wall = time.perf_counter() - wall0
    cpu = proc.cpu_percent(None) / psutil.cpu_count()   # % of the whole CPU (all cores)
    peak_rss = max(peak_rss, proc.memory_info().rss)
    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    if pipe.store:
        pipe.store.close()

    mean = {k: float(np.mean(v)) if v else 0.0 for k, v in pipe.times.items()}
    core = sum(mean[k] for k in ("decode", "detect", "track", "logic", "alert"))
    stats = dict(video=str(video), frames=n, src_fps=fps, resolution=f"{wh[0]}x{wh[1]}",
                 latency_ms={k: round(v, 2) for k, v in mean.items()},
                 p95_detect_ms=round(float(np.percentile(pipe.times["detect"], 95)), 2) if n else 0,
                 core_ms_per_frame=round(core, 2), core_fps=round(1000 / core, 2) if core else 0,
                 wall_fps=round(n / wall, 2) if wall else 0,
                 peak_rss_mb=round(peak_rss / 2**20, 1), cpu_percent=round(cpu, 1),
                 cpu_count=psutil.cpu_count(), alerts=len(pipe.alerts),
                 alerts_per_hour=round(len(pipe.alerts) / (n / fps) * 3600, 2) if n else 0)
    return stats, pipe.alerts, per_frame
