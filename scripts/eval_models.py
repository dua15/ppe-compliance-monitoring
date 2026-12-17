"""Accuracy + speed of every model variant on the held-out test split (D2 task 1).

Writes results/optimisation.json and results/optimisation.md with mAP@0.5,
mAP@0.5:0.95, per-class recall at the operating threshold, detector latency and
the no_helmet recall drop against the FP32 baseline (acceptance: <= 5 points).

  python scripts/eval_models.py --data datasets/data.yaml --skip-tall-gt \
      --models weights/yolov8s_ppe_50ep_ov_fp32_640 weights/yolov8s_ppe_50ep_ov_int8_480
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import ROOT, load_cfg  # noqa: E402
from ppemon.detector import build_detector  # noqa: E402
from ppemon.metrics import dataset_names, evaluate, load_split  # noqa: E402


def speed(det, items, n=50, warm=5):
    imgs = [cv2.imread(str(p)) for p, _ in items[:n]]
    imgs = [cv2.resize(i, (1920, 1080)) for i in imgs if i is not None]   # time at deployment resolution
    for i in imgs[:warm]:
        det(i)
    t = []
    for i in imgs:
        s = time.perf_counter()
        det(i)
        t.append((time.perf_counter() - s) * 1000)
    return float(np.mean(t)), float(np.percentile(t, 95))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--conf", type=float, default=None, help="operating threshold (default: config)")
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--out", default="results/optimisation")
    ap.add_argument("--skip-tall-gt", action="store_true", help="D1 protocol: ignore body-shaped no_helmet labels")
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    op = a.conf if a.conf is not None else cfg["model"]["conf"]
    names, split = dataset_names(a.data, cfg["model"]["aliases"])
    items = load_split(split(a.split))
    print(f"{len(items)} images in {a.split}; classes {names}")

    rows = []
    for m in a.models:
        imgsz = 480 if "_480" in Path(m).stem else 640
        det = build_detector(cfg, m, conf=0.001, imgsz=imgsz)    # low conf for mAP; recall read at `op`
        res = evaluate(det, items, None, names, op_conf=op, skip_tall_gt=a.skip_tall_gt)
        det_fast = build_detector(cfg, m, imgsz=imgsz)
        ms, p95 = speed(det_fast, items)
        size = sum(f.stat().st_size for f in Path(m).rglob("*") if f.is_file()) if Path(m).is_dir() else Path(m).stat().st_size
        rows.append(dict(model=Path(m).name, size_mb=round(size / 2**20, 2),
                         imgsz=imgsz, det_ms=round(ms, 2), det_p95_ms=round(p95, 2),
                         det_fps=round(1000 / ms, 1), metrics=res))
        print(Path(m).name, f"{ms:.1f} ms", {k: v["R"] for k, v in res.items()})

    base = rows[0]["metrics"]
    for r in rows:
        r["no_helmet_drop_pts"] = round(100 * (base["no_helmet"]["R"] - r["metrics"]["no_helmet"]["R"]), 2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    meta = dict(skip_tall_gt=a.skip_tall_gt, data=a.data, device=cfg['model'].get('device', 'CPU'), cpu=platform.processor(), machine=platform.machine(), python=platform.python_version(),
                split=a.split, n_images=len(items), op_conf=op, timing_resolution="1920x1080")
    Path(a.out + ".json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2))
    cls = [c for c in names]
    lines = [f"Data {a.data} ({a.split}): {len(items)} images, operating conf {op}, skip_tall_gt={a.skip_tall_gt}, "
             f"timing on {meta['cpu']} at 1080p input, OpenVINO device {cfg['model'].get('device', 'CPU')}\n",
             "| Model | Size MB | Input | mAP50 | mAP50-95 | " + " | ".join(f"R {c}" for c in cls) +
             " | Det ms | Det FPS | no_helmet drop (pts) |",
             "|" + "---|" * (8 + len(cls))]
    for r in rows:
        m = r["metrics"]
        lines.append(f"| {r['model']} | {r['size_mb']} | {r['imgsz']} | {m['all']['AP50']:.3f} | {m['all']['AP50_95']:.3f} | "
                     + " | ".join(f"{m[c]['R']:.3f}" for c in cls)
                     + f" | {r['det_ms']} | {r['det_fps']} | {r['no_helmet_drop_pts']} |")
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
