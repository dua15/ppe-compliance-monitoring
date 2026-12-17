"""Blur heads and faces in every photo figure before the repository is shared.

The privacy policy allows only blurred images of workers to be stored or shared.
Figures made from test frames (error-analysis crops, Ultralytics prediction mosaics,
the pose frame, robustness examples) show workers, so each is anonymised in place:

  1. person boxes from the PPE detector AND a general COCO YOLOv8s person detector
     (it finds workers the PPE model misses) -> head region (top 30 % of the box)
  2. its helmet / no_helmet boxes     -> blurred, padded 30 %
  3. YOLOv8n-pose head keypoints      -> box around nose/eyes/ears blurred
  4. OpenCV's Haar face detector      -> blurred (ppemon.privacy)

Detection runs at a high input size and low confidence, because heads in these
figures are small; over-blurring is the safe side. Charts (curves, confusion
matrices) have no photos and are skipped.

  python scripts/blur_figures.py                  # blur all photo figures in place
  python scripts/blur_figures.py --dry-run        # list them only
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppemon.privacy import _blur, blur_faces   # noqa: E402

# Figures drawn by our own scripts (error_analysis.py, eval_association.py) call anonymise()
# before drawing, so their captions stay sharp. The rest are blurred here, after the fact:
# Ultralytics' prediction mosaics, the pose demo frame and the robustness examples.
PHOTO_GLOBS = ["figures/pose_association_frame.jpg", "figures/*/val_batch*.jpg",
               "results/robustness_examples/*.jpg"]


def heads(img, det, pose, conf, imgsz, coco=None):
    boxes = []
    if coco is not None:
        r = coco.predict(img, imgsz=imgsz, conf=conf, classes=[0], verbose=False)[0].boxes
        for b in r.xyxy.cpu().numpy():
            w, h = b[2] - b[0], b[3] - b[1]
            boxes.append([b[0] - 0.1 * w, b[1] - 0.05 * h, b[2] + 0.1 * w, b[1] + 0.30 * h])
    r = det.predict(img, imgsz=imgsz, conf=conf, iou=0.5, verbose=False)[0].boxes
    names = det.names
    for b, c in zip(r.xyxy.cpu().numpy(), r.cls.cpu().numpy().astype(int)):
        n = names[c].replace(" ", "_")
        w, h = b[2] - b[0], b[3] - b[1]
        if n == "person":
            boxes.append([b[0] - 0.1 * w, b[1] - 0.05 * h, b[2] + 0.1 * w, b[1] + 0.30 * h])
        elif n in ("helmet", "no_helmet") and h < 3 * w:        # tall no_helmet boxes are bodies
            boxes.append([b[0] - 0.3 * w, b[1] - 0.3 * h, b[2] + 0.3 * w, b[3] + 0.3 * h])
    p = pose.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    if p.keypoints is not None and len(p.boxes):
        xy, kc = p.keypoints.xy.cpu().numpy(), p.keypoints.conf.cpu().numpy()
        for pb, k, c in zip(p.boxes.xyxy.cpu().numpy(), xy, kc):
            pts = k[:5][(c[:5] > 0.3) & (k[:5, 0] > 0)]
            if len(pts):
                s = max(8.0, 0.25 * (pb[2] - pb[0]))
                boxes.append([pts[:, 0].min() - s, pts[:, 1].min() - s, pts[:, 0].max() + s, pts[:, 1].max() + s])
    return boxes


_MODELS = None


def anonymise(img, conf=0.05):
    """Blurred copy of a photo (heads + faces), for figure scripts to call BEFORE drawing
    boxes and captions on it, so the text stays sharp."""
    global _MODELS
    if _MODELS is None:
        from ultralytics import YOLO
        _MODELS = (YOLO(str(ROOT / "weights/yolov8s_ppe_50ep.pt")), YOLO(str(ROOT / "weights/yolov8n-pose.pt")),
                   YOLO(str(ROOT / "weights/yolov8s_coco_pretrained.pt")))
    det, pose, coco = _MODELS
    h, w = img.shape[:2]
    imgsz = int(min(1920, max(640, round(max(h, w) / 32) * 32)))
    out = blur_faces(img, np.zeros((0, 4)), {"blur_kernel": 15, "use_haar": True})
    for b in heads(img, det, pose, conf, imgsz, coco):
        _blur(out, *b, max(5, int((b[2] - b[0]) / 4)) | 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights/yolov8s_ppe_50ep.pt"))
    ap.add_argument("--pose", default=str(ROOT / "weights/yolov8n-pose.pt"))
    ap.add_argument("--coco", default=str(ROOT / "weights/yolov8s_coco_pretrained.pt"))
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    files = sorted({p for g in PHOTO_GLOBS for p in ROOT.glob(g)})
    if a.dry_run:
        print("\n".join(str(f.relative_to(ROOT)) for f in files))
        sys.exit()
    from ultralytics import YOLO
    det, pose, coco = YOLO(a.weights), YOLO(a.pose), YOLO(a.coco)
    for f in files:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        imgsz = int(min(1920, max(640, round(max(h, w) / 32) * 32)))
        bx = heads(img, det, pose, a.conf, imgsz, coco)
        out = blur_faces(img, np.zeros((0, 4)), {"blur_kernel": 15, "use_haar": True})
        for b in bx:
            k = max(5, int((b[2] - b[0]) / 4)) | 1
            _blur(out, *b, k)
        cv2.imwrite(str(f), out, [cv2.IMWRITE_JPEG_QUALITY, 90] if f.suffix == ".jpg" else [])
        print(f"{f.relative_to(ROOT)}: {len(bx)} head regions blurred")
