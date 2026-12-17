"""False-alarm rate per hour of footage (D2 task 4; acceptance < 2 / hour).

Ground truth is a small CSV of the REAL violation events in the footage, written by
a person watching the video (or the recreated campus scene script):
    video,start_s,end_s,violation
    site01.mp4,12.0,25.5,no_helmet
An alert is a true alarm if its video, violation type and timestamp fall inside a GT
event (+/- tolerance) not already claimed by another alert; otherwise it is a false
alarm. A second alert for the same GT event counts as a duplicate (also a false alarm).

Alerts are read from the SQLite store (dashboard) or from run.py's .stats.json files.

Two ways to get the ground truth:
  1. events CSV (above), then
       python scripts/false_alarms.py --gt labels/events.csv --stats outputs/*.stats.json
  2. the safety officer's review in the dashboard (Confirm / False alarm buttons on
     every alert); every alert must be reviewed first:
       python scripts/false_alarms.py --from-reviews --db outputs/alerts.db
"""
import argparse
import csv
import glob
import json
import sqlite3
from pathlib import Path

import cv2


def find_video(name, dirs):
    for d in dirs:
        p = Path(d) / name
        if p.exists():
            return p
    return Path(dirs[0]) / name


def log_seconds(name, dirs):
    """Length of a clip whose video file was deleted, from the run's .jsonl log next to its .stats.json."""
    for d in dirs:
        for st in Path(d).glob("*.stats.json"):
            try:
                v = json.loads(st.read_text())["stats"]["video"]
            except Exception:
                continue
            if Path(v).name == name:
                log = st.with_name(st.name.replace(".stats.json", ".jsonl"))
                if log.exists():
                    lines = log.read_text().strip().splitlines()
                    last = json.loads(lines[-1])
                    fps = last["frame"] / last["t"] if last["t"] else 30.0
                    return (last["frame"] + 1) / fps
    return None


def video_hours(paths, dirs=("videos", "outputs/demo_parts")):
    total = 0.0
    for p in paths:
        if not Path(p).exists():
            sec = log_seconds(Path(p).name, dirs)
            if sec is None:
                print("warning: cannot find", p, "- not counted in footage hours")
            total += sec or 0.0
            continue
        c = cv2.VideoCapture(str(p))
        n, fps = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS) or 25
        total += n / fps
    return total / 3600


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=None)
    ap.add_argument("--from-reviews", action="store_true", help="use dashboard Confirm/False-alarm marks as GT")
    ap.add_argument("--stats", nargs="*", default=[])
    ap.add_argument("--db", default=None)
    ap.add_argument("--videos-dir", nargs="*", default=["videos", "outputs/demo_parts"])
    ap.add_argument("--tol", type=float, default=2.0, help="seconds of slack around a GT event")
    a = ap.parse_args()

    if a.from_reviews:
        con = sqlite3.connect(a.db or "outputs/alerts.db")
        rows = con.execute("SELECT source, reviewed FROM alerts").fetchall()
        srcs = sorted({Path(r[0]).name for r in rows})
        hours = video_hours([find_video(v, a.videos_dir) for v in srcs], a.videos_dir)
        unrev = sum(r[1] == 0 for r in rows)
        fp = sum(r[1] == -1 for r in rows)
        res = dict(method="dashboard review", videos=srcs, hours=round(hours, 4), alerts=len(rows),
                   confirmed=sum(r[1] == 1 for r in rows), false_alarms=fp, unreviewed=unrev,
                   false_alarms_per_hour=round(fp / hours, 2) if hours else None,
                   note="review every alert first" if unrev else "all alerts reviewed")
        print(json.dumps(res, indent=2))
        Path("results").mkdir(exist_ok=True)
        Path("results/false_alarms.json").write_text(json.dumps(res, indent=2))
        raise SystemExit
    if not a.gt:
        ap.error("--gt is required unless --from-reviews")
    gt = [dict(r, start_s=float(r["start_s"]), end_s=float(r["end_s"]), used=False)
          for r in csv.DictReader(open(a.gt))]
    alerts = []
    for pat in a.stats:
        for f in glob.glob(pat):
            d = json.loads(Path(f).read_text())
            vid = Path(d["stats"]["video"]).name
            alerts += [dict(video=vid, t=al["t"], violation=al["violation"], track_id=al["track_id"]) for al in d["alerts"]]
    if a.db:
        con = sqlite3.connect(a.db)
        alerts += [dict(video=Path(v).name, t=t, violation=vi, track_id=tid)
                   for v, t, vi, tid in con.execute("SELECT source, video_t, violation, track_id FROM alerts")]

    tp = fp = dup = 0
    for al in sorted(alerts, key=lambda x: (x["video"], x["t"])):
        hit = [g for g in gt if g["video"] == al["video"] and g["violation"] == al["violation"]
               and g["start_s"] - a.tol <= al["t"] <= g["end_s"] + a.tol]
        free = [g for g in hit if not g["used"]]
        if free:
            free[0]["used"] = True
            tp += 1
        elif hit:
            dup += 1
        else:
            fp += 1
    videos = sorted({g["video"] for g in gt} | {al["video"] for al in alerts})
    hours = video_hours([find_video(v, a.videos_dir) for v in videos], a.videos_dir)
    missed = sum(not g["used"] for g in gt)
    res = dict(hours=round(hours, 4), alerts=len(alerts), true_alarms=tp, false_alarms=fp, duplicates=dup,
               missed_events=missed, gt_events=len(gt),
               false_alarms_per_hour=round((fp + dup) / hours, 2) if hours else None,
               event_recall=round(tp / len(gt), 3) if gt else None)
    print(json.dumps(res, indent=2))
    Path("results").mkdir(exist_ok=True)
    Path("results/false_alarms.json").write_text(json.dumps(res, indent=2))
