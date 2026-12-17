"""Tracking metrics (MOTA, IDF1, ID switches) on one labelled clip.

Ground truth: MOT-Challenge text file, one line per box:
    frame,id,x,y,w,h,1,-1,-1,-1          (frame is 1-based, as CVAT "MOT 1.1" export writes)
Label the clip in CVAT with the "person" track tool, export as MOT 1.1, and pass gt/gt.txt.

Prediction: the .jsonl written by scripts/run.py (one record per frame with tracked workers).

  python scripts/mot_eval.py --gt labels/clip01/gt/gt.txt --pred outputs/demo.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load_gt(path):
    gt = {}
    for line in Path(path).read_text().strip().splitlines():
        p = line.split(",")
        f, i, x, y, w, h = int(p[0]), int(p[1]), *map(float, p[2:6])
        if len(p) > 6 and float(p[6]) == 0:      # "ignore" flag
            continue
        gt.setdefault(f, []).append((i, [x, y, w, h]))
    return gt


def load_pred(path, frame_offset=1):
    pred = {}
    for line in Path(path).read_text().strip().splitlines():
        r = json.loads(line)
        pred[r["frame"] + frame_offset] = [(w["track_id"], [w["box"][0], w["box"][1], w["box"][2] - w["box"][0],
                                                           w["box"][3] - w["box"][1]]) for w in r["workers"]]
    return pred


def iou_dist(g, p, max_d):
    """1 - IoU between xywh boxes, NaN where 1 - IoU > max_d (motmetrics' own helper uses
    np.asfarray, which NumPy 2 removed, so it is computed here)."""
    g, p = np.asarray(g, float), np.asarray(p, float)
    gx2, gy2, px2, py2 = g[:, 0] + g[:, 2], g[:, 1] + g[:, 3], p[:, 0] + p[:, 2], p[:, 1] + p[:, 3]
    iw = np.clip(np.minimum(gx2[:, None], px2[None]) - np.maximum(g[:, None, 0], p[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(gy2[:, None], py2[None]) - np.maximum(g[:, None, 1], p[None, :, 1]), 0, None)
    inter = iw * ih
    union = (g[:, 2] * g[:, 3])[:, None] + (p[:, 2] * p[:, 3])[None] - inter
    d = 1 - inter / np.maximum(union, 1e-9)
    d[d > max_d] = np.nan
    return d


if __name__ == "__main__":
    import motmetrics as mm
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default="results/tracking.json")
    a = ap.parse_args()
    gt, pr = load_gt(a.gt), load_pred(a.pred)
    acc = mm.MOTAccumulator(auto_id=False)
    for f in sorted(set(gt) | set(pr)):
        g, p = gt.get(f, []), pr.get(f, [])
        d = iou_dist([b for _, b in g], [b for _, b in p], 1 - a.iou) if g and p else \
            np.empty((len(g), len(p)))
        acc.update([i for i, _ in g], [i for i, _ in p], d, frameid=f)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["num_frames", "mota", "motp", "idf1", "num_switches", "num_false_positives",
                                 "num_misses", "num_objects", "mostly_tracked", "mostly_lost"], name="clip")
    print(mm.io.render_summary(s, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({k: float(v) for k, v in s.loc["clip"].items()}, indent=2))
