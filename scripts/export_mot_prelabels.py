"""Prepare a tracking clip for labelling in CVAT (D1 task 4: MOTA / IDF1 / ID switches).

Cuts the first --seconds of a run's video and writes the tracker's person boxes as
MOT 1.1 pre-labels, so the labeller only CORRECTS boxes and IDs instead of drawing
every box from scratch. Check every frame where an ID changes: pre-labels make it
tempting to accept the tracker's own mistakes, which would inflate the scores.

  python scripts/export_mot_prelabels.py --video videos/site_video_project.mp4 \
         --jsonl outputs/demo_site_d2.jsonl --seconds 10

Then in CVAT (free, app.cvat.ai or a local install; footage stays local if self-hosted):
  1. Create a task with labels "person", upload labels/clip01/clip01.mp4.
  2. Actions > Upload annotations > "MOT 1.1" > labels/clip01/clip01_prelabels.zip
  3. Fix boxes and IDs (track mode), then Export annotations > "MOT 1.1".
  4. Unzip to labels/clip01/ and run
       python scripts/run.py --source labels/clip01/clip01.mp4 --out outputs/clip01.mp4 --no-store
     (the tracker must be re-run on the clip itself so frame numbers match the labels)
       python scripts/mot_eval.py --gt labels/clip01/gt/gt.txt --pred outputs/clip01.jsonl
"""
import argparse
import json
import zipfile
from pathlib import Path

import cv2

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="videos/site_video_project.mp4")
    ap.add_argument("--jsonl", default="outputs/demo_site_d2.jsonl")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", default="labels/clip01")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c = cv2.VideoCapture(a.video)
    fps = c.get(cv2.CAP_PROP_FPS) or 25
    wh = (int(c.get(3)), int(c.get(4)))
    n_max = int(a.seconds * fps)
    w = cv2.VideoWriter(str(out / f"{out.name}.mp4"), cv2.VideoWriter_fourcc(*"avc1"), fps, wh)
    if not w.isOpened():
        w = cv2.VideoWriter(str(out / f"{out.name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, wh)
    start = 0                                   # skip a black lead-in (the site video starts with 2 s of black)
    while True:
        ok, f = c.read()
        if not ok or f.mean() > 5:
            break
        start += 1
    n = 0
    while ok and n < n_max:
        w.write(f)
        n += 1
        ok, f = c.read()
    w.release()
    lines = []
    for line in open(a.jsonl):
        r = json.loads(line)
        if r["frame"] < start:
            continue
        if r["frame"] >= start + n:
            break
        for wk in r["workers"]:
            x1, y1, x2, y2 = wk["box"]
            lines.append(f"{r['frame'] - start + 1},{wk['track_id']},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},1,1,1.0")
    with zipfile.ZipFile(out / f"{out.name}_prelabels.zip", "w") as z:
        z.writestr("gt/gt.txt", "\n".join(lines) + "\n")
        z.writestr("gt/labels.txt", "person\n")
    (out / "clip_info.json").write_text(json.dumps(dict(video=a.video, start_frame=start, frames=n, fps=fps)))
    print(f"frames {start}..{start + n - 1} ({n / fps:.1f} s), {len(lines)} pre-label boxes -> {out}")
