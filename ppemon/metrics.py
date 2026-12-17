"""Detection metrics on a YOLO-format split, independent of the inference backend.

Matches Ultralytics' definition: per-class AP by 101-point interpolation of the
precision envelope, mAP@0.5 and mAP@0.5:0.95 (10 IoU thresholds). Per-class
recall/precision are reported at a fixed operating confidence (the one the
deployed pipeline uses), because that is what the safety officer experiences.
"""
from pathlib import Path

import cv2
import numpy as np

IOUS = np.linspace(0.5, 0.95, 10)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = a[:, None], b[None]
    iw = (np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])).clip(0)
    ih = (np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])).clip(0)
    inter = iw * ih
    ar = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (ar(a) + ar(b) - inter + 1e-9)


def load_split(images_dir):
    images_dir = Path(images_dir)
    labels_dir = images_dir.parent / "labels"
    items = []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            items.append((p, labels_dir / (p.stem + ".txt")))
    return items


def read_labels(path, w, h):
    if not path.exists():
        return np.zeros((0, 4)), np.zeros(0, int)
    rows = [r.split() for r in path.read_text().strip().splitlines() if r.strip()]
    rows = [r for r in rows if len(r) == 5]          # skip polygon rows
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int)
    a = np.array(rows, float)
    c, xc, yc, bw, bh = a.T
    boxes = np.stack([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], 1)
    return boxes, c.astype(int)


def match_image(pred_boxes, pred_cls, gt_boxes, gt_cls):
    """Return (n_pred, 10) bool TP matrix, greedy by score per IoU threshold, same class only."""
    tp = np.zeros((len(pred_boxes), len(IOUS)), bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    iou = box_iou(pred_boxes, gt_boxes)
    iou[pred_cls[:, None] != gt_cls[None, :]] = 0
    for k, thr in enumerate(IOUS):
        used = np.zeros(len(gt_boxes), bool)
        for i in range(len(pred_boxes)):              # preds are sorted by score
            cand = np.where((iou[i] >= thr) & ~used)[0]
            if len(cand):
                j = cand[iou[i, cand].argmax()]
                used[j] = True
                tp[i, k] = True
    return tp


def ap_101(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") else float(np.trapz(np.interp(x, mrec, mpre), x))


def tall_gt_mask(boxes, cls, ds_names, h_min=150, ratio=2.5):
    """Deliverable 1 protocol: no_helmet GT boxes that are body-shaped (h > 150 px and
    h > 2.5 w) are annotation errors (the head box was drawn over the whole body)."""
    if "no_helmet" not in ds_names or len(boxes) == 0:
        return np.zeros(len(boxes), bool)
    bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    return (cls == ds_names.index("no_helmet")) & (bh > h_min) & (bh > ratio * bw)


def evaluate(detector, items, class_names, ds_names, op_conf=0.25, transform=None, max_images=None,
             skip_tall_gt=False):
    """detector: callable(img)->Detections with names; ds_names: dataset class names (canonical).
    Returns dict with per-class AP50, AP50-95, P, R at op_conf, plus overall means.
    skip_tall_gt drops body-shaped no_helmet GT boxes before matching (D1 protocol)."""
    # map detector class index -> dataset class index by name
    det_to_ds = None
    rec = {c: dict(score=[], tp=[], n_gt=0) for c in range(len(ds_names))}
    for n, (img_p, lab_p) in enumerate(items):
        if max_images and n >= max_images:
            break
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_b, gt_c = read_labels(lab_p, w, h)
        if skip_tall_gt:
            keep_gt = ~tall_gt_mask(gt_b, gt_c, ds_names)
            gt_b, gt_c = gt_b[keep_gt], gt_c[keep_gt]
        if transform is not None:
            img = transform(img)
        d = detector(img)
        if det_to_ds is None:
            det_to_ds = np.array([ds_names.index(nm) if nm in ds_names else -1 for nm in d.names])
        pc = det_to_ds[d.cls] if len(d) else np.zeros(0, int)
        keep = pc >= 0
        pb, ps, pc = d.xyxy[keep], d.scores[keep], pc[keep]
        order = np.argsort(-ps)
        pb, ps, pc = pb[order], ps[order], pc[order]
        tp = match_image(pb, pc, gt_b, gt_c)
        for c in range(len(ds_names)):
            m = pc == c
            rec[c]["score"].append(ps[m])
            rec[c]["tp"].append(tp[m])
            rec[c]["n_gt"] += int((gt_c == c).sum())

    out = {}
    for c, r in rec.items():
        s = np.concatenate(r["score"]) if r["score"] else np.zeros(0)
        t = np.concatenate(r["tp"]) if r["tp"] else np.zeros((0, 10), bool)
        o = np.argsort(-s)
        s, t = s[o], t[o]
        n_gt = r["n_gt"]
        aps = []
        for k in range(10):
            ctp = np.cumsum(t[:, k])
            cfp = np.cumsum(~t[:, k])
            recall = ctp / max(n_gt, 1)
            precision = ctp / np.maximum(ctp + cfp, 1)
            aps.append(ap_101(recall, precision) if n_gt else 0.0)
        at = s >= op_conf
        tp_op = int(t[at, 0].sum())
        out[ds_names[c]] = dict(n_gt=n_gt, AP50=round(aps[0], 4), AP50_95=round(float(np.mean(aps)), 4),
                                P=round(tp_op / max(int(at.sum()), 1), 4), R=round(tp_op / max(n_gt, 1), 4))
    valid = [v for v in out.values() if v["n_gt"] > 0]
    out["all"] = dict(n_gt=sum(v["n_gt"] for v in valid),
                      AP50=round(float(np.mean([v["AP50"] for v in valid])), 4),
                      AP50_95=round(float(np.mean([v["AP50_95"] for v in valid])), 4),
                      P=round(float(np.mean([v["P"] for v in valid])), 4),
                      R=round(float(np.mean([v["R"] for v in valid])), 4))
    return out


def dataset_names(data_yaml, aliases):
    import yaml
    from . import canon
    d = yaml.safe_load(Path(data_yaml).read_text())
    names = d["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    base = Path(data_yaml).parent
    def split(key):
        # Roboflow writes "../test/images" although the folders sit next to data.yaml,
        # so try the path with leading "../" removed first, then as written.
        p = Path(d.get(key, ""))
        stripped = Path(*[q for q in p.parts if q not in ("..", ".")]) if p.parts else p
        for cand in (base / stripped, base / p):
            if str(p) and cand.exists():
                return cand.resolve()
        return None
    return [canon(n, aliases) for n in names], split
