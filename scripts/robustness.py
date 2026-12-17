"""Robustness stress test (D2 task 3).

Corruptions are applied in code to the clean test images (fixed seed):
  low_light    gamma 2.2 darkening x0.35 + sensor noise (sigma 6)   ~ dusk / shaded floor
  motion_blur  15 px linear kernel at a random angle                 ~ walking worker, slow shutter
  noise        Gaussian sigma 25 on 0..255                           ~ cheap CCTV sensor at night, dust
For each condition we report per-class recall at the operating threshold and mAP@0.5.
Then the condition with the lowest no_helmet recall gets the improvement methods:
  low_light   -> CLAHE on L channel + gamma lift (pre-processing, no retraining)
  motion_blur -> unsharp mask
  noise       -> fast non-local-means denoise
  any         -> test-time augmentation (orig + horizontal flip, boxes fused with NMS)
Outputs results/robustness.json/.md and example images in results/robustness_examples/.

  python scripts/robustness.py --model weights/yolov8n_ppe_best.onnx
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import load_cfg  # noqa: E402
from ppemon.detector import Detections, build_detector, nms_per_class  # noqa: E402
from ppemon.metrics import dataset_names, evaluate, load_split  # noqa: E402

SEED = 0


def _rng(img):
    # deterministic per image so every run and every model sees identical corruptions
    return np.random.default_rng(SEED + int(img[::37, ::41].sum()) % 100000)


def low_light(img):
    x = (img.astype(np.float32) / 255.0) ** 2.2 * 0.35 * 255
    x += _rng(img).normal(0, 6, img.shape)
    return x.clip(0, 255).astype(np.uint8)


def motion_blur(img, k=15):
    ang = _rng(img).uniform(0, 180)
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= ker.sum()
    return cv2.filter2D(img, -1, ker)


def noise(img, sigma=25):
    return (img.astype(np.float32) + _rng(img).normal(0, sigma, img.shape)).clip(0, 255).astype(np.uint8)


CONDITIONS = {"clean": None, "low_light": low_light, "motion_blur": motion_blur, "noise": noise}


# ---- improvement methods ------------------------------------------------------------
def enhance_low_light(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    mean = l.mean() / 255.0
    gamma = np.clip(np.log(0.45) / np.log(max(mean, 1e-3)), 0.3, 1.0)      # lift dark frames only
    lut = (((np.arange(256) / 255.0) ** gamma) * 255).astype(np.uint8)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.LUT(l, lut))
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def unsharp(img):
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.8, blur, -0.8, 0)


def denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)


FIXES = {"low_light": enhance_low_light, "motion_blur": unsharp, "noise": denoise}


class TTA:
    """Original + horizontal flip, merged by per-class NMS."""
    def __init__(self, det, iou=0.5):
        self.det, self.iou = det, iou

    def __call__(self, img):
        a = self.det(img)
        b = self.det(cv2.flip(img, 1))
        w = img.shape[1]
        bf = b.xyxy.copy()
        bf[:, [0, 2]] = w - b.xyxy[:, [2, 0]]
        xyxy = np.concatenate([a.xyxy, bf])
        sc = np.concatenate([a.scores, b.scores])
        cl = np.concatenate([a.cls, b.cls])
        if len(sc):
            k = nms_per_class(xyxy, sc, cl, self.iou)
            xyxy, sc, cl = xyxy[k], sc[k], cl[k]
        return Detections(xyxy, sc, cl, a.names)


def compose(*fs):
    def f(img):
        for g in fs:
            if g is not None:
                img = g(img)
        return img
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="weights/yolov8s_ppe_50ep_ov_int8_480")
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--all-gt", action="store_true", help="keep body-shaped no_helmet labels (default: D1 protocol)")
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    op = cfg["model"]["conf"]
    names, split = dataset_names(a.data, cfg["model"]["aliases"])
    items = load_split(split(a.split))
    det = build_detector(cfg, a.model, conf=0.001)

    ex = Path(a.out + "_examples")
    ex.mkdir(parents=True, exist_ok=True)
    sample = cv2.imread(str(items[0][0]))
    for k, f in CONDITIONS.items():
        cv2.imwrite(str(ex / f"{k}.jpg"), f(sample) if f else sample)
        if k in FIXES:
            cv2.imwrite(str(ex / f"{k}_fixed.jpg"), FIXES[k](f(sample)))

    results = {}
    for k, f in CONDITIONS.items():
        results[k] = evaluate(det, items, None, names, op_conf=op, skip_tall_gt=not a.all_gt, transform=f)
        print(k, {c: results[k][c]["R"] for c in names}, "mAP50", results[k]["all"]["AP50"])

    stressed = [k for k in CONDITIONS if k != "clean"]
    weakest = min(stressed, key=lambda k: (results[k]["no_helmet"]["R"], results[k]["all"]["R"]))
    print("weakest condition:", weakest)
    improved = {}
    improved[f"{weakest}+{FIXES[weakest].__name__}"] = evaluate(
        det, items, None, names, op_conf=op, skip_tall_gt=not a.all_gt, transform=compose(CONDITIONS[weakest], FIXES[weakest]))
    improved[f"{weakest}+TTA_flip"] = evaluate(TTA(det), items, None, names, op_conf=op, skip_tall_gt=not a.all_gt,
                                               transform=CONDITIONS[weakest])
    improved[f"clean+{FIXES[weakest].__name__}"] = evaluate(   # check the fix does not hurt clean frames
        det, items, None, names, op_conf=op, skip_tall_gt=not a.all_gt, transform=FIXES[weakest])
    for k, v in improved.items():
        print(k, {c: v[c]["R"] for c in names}, "mAP50", v["all"]["AP50"])

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(dict(model=a.model, op_conf=op, skip_tall_gt=not a.all_gt, seed=SEED, n_images=len(items),
                                                     conditions=results, weakest=weakest, improved=improved), indent=2))
    hdr = "| Condition | mAP50 | " + " | ".join(f"R {c}" for c in names) + " |"
    lines = [f"Model {Path(a.model).name}, {len(items)} test images, conf {op}, seed {SEED}\n", hdr,
             "|" + "---|" * (2 + len(names))]
    for k, v in list(results.items()) + list(improved.items()):
        lines.append(f"| {k} | {v['all']['AP50']:.3f} | " + " | ".join(f"{v[c]['R']:.3f}" for c in names) + " |")
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
