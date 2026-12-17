"""Second PPE-to-person association method: pose keypoints (D1 task 3, bonus).

The box-overlap rule (association.py) uses fixed slices of the person box: the top
30 % is "head", 15-70 % is "torso". When two workers overlap, those slices overlap
too, and a bent or turned worker's head is not where the slice expects it.

Here a YOLOv8n-pose model (COCO keypoints, not fine-tuned) finds each person's
skeleton. Each detected person is matched to a skeleton by IoU, and the head and
torso regions are rebuilt from the keypoints:

  head  = box around nose/eyes/ears, padded by 18 % of person width sideways,
          22 % of person height upwards (the helmet sits above the eyes) and
          12 % downwards, extended to just below the shoulders
  torso = box around shoulders and hips, padded 16 % sideways, 6 % up, 12 % down,
          and reaching at least the box method's torso_bot line (vest labels here cover
          the whole upper body, so a hip-high region missed them)

(the padding values are the team's Deliverable 1 pose_ppe.py values). A person with
no matched skeleton, or too few confident keypoints, falls back to the box slices.
The regions then go through the same IoA gate and one-to-one Hungarian assignment
as the box method, so the two methods differ only in where the regions are.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import letterbox, nms_per_class

HEAD_KP = (0, 1, 2, 3, 4)          # nose, eyes, ears
SHOULDER_KP = (5, 6)
TORSO_KP = (5, 6, 11, 12)          # shoulders, hips


class PoseEstimator:
    """YOLOv8-pose on OpenVINO (folder with the .xml), or Ultralytics for a .pt file."""

    def __init__(self, weights, imgsz=480, conf=0.30, iou=0.5, device="CPU"):
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        p = Path(weights)
        self.ov = p.is_dir() or p.suffix == ".xml"
        if self.ov:
            import openvino as ov
            xml = p if p.suffix == ".xml" else next(p.glob("*.xml"))
            self.model = ov.Core().compile_model(str(xml), device, {"PERFORMANCE_HINT": "LATENCY"})
            self.req = self.model.create_infer_request()
            shp = self.model.inputs[0].get_partial_shape()
            self.imgsz = shp[2].get_length() if shp[2].is_static else imgsz
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(weights))

    def __call__(self, img):
        """Return (boxes (N,4) xyxy, kpts (N,17,3) x, y, conf) in original pixels."""
        if not self.ov:
            r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False)[0]
            if r.keypoints is None or len(r.boxes) == 0:
                return np.zeros((0, 4), np.float32), np.zeros((0, 17, 3), np.float32)
            k = np.concatenate([r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()[..., None]], 2)
            return r.boxes.xyxy.cpu().numpy().astype(np.float32), k.astype(np.float32)
        lb, r, dx, dy = letterbox(img, self.imgsz)
        x = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        out = self.req.infer({0: x})[self.model.outputs[0]][0].T          # (A, 4 + 1 + 51)
        m = out[:, 4] >= self.conf
        b, s, k = out[m, :4], out[m, 4], out[m, 5:].reshape(-1, 17, 3).copy()
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - dx) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - dy) / r
        k[..., 0] = (k[..., 0] - dx) / r
        k[..., 1] = (k[..., 1] - dy) / r
        if len(s):
            keep = nms_per_class(xyxy, s, np.zeros(len(s), int), self.iou)
            xyxy, k = xyxy[keep], k[keep]
        return xyxy.astype(np.float32), k.astype(np.float32)


def _iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    A, B = a[:, None], b[None]
    iw = (np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0])).clip(0)
    ih = (np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1])).clip(0)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(A) + area(B) - inter + 1e-6)


def _pts(kp, ids, kp_conf):
    sel = kp[list(ids)]
    return sel[(sel[:, 2] >= kp_conf) & (sel[:, 0] > 0) & (sel[:, 1] > 0), :2]


def pose_regions(persons, head, torso, pose, cfg):
    """Replace box-slice regions with keypoint regions where a skeleton matches.

    Returns (head, torso, used) where used[i] is True when person i got pose regions.
    """
    head, torso = head.copy(), torso.copy()
    used = np.zeros(len(persons), bool)
    pboxes, kpts = pose
    if len(persons) == 0 or len(pboxes) == 0:
        return head, torso, used
    iou = _iou(persons, pboxes)
    rows, cols = linear_sum_assignment(-iou)
    kc = cfg.get("kp_conf", 0.35)
    for i, j in zip(rows, cols):
        if iou[i, j] < cfg.get("pose_match_iou", 0.30):
            continue
        x1, y1, x2, y2 = persons[i]
        pw, ph = max(1.0, x2 - x1), max(1.0, y2 - y1)
        hp, sp, tp = _pts(kpts[j], HEAD_KP, kc), _pts(kpts[j], SHOULDER_KP, kc), _pts(kpts[j], TORSO_KP, kc)
        if len(hp):
            hy2 = hp[:, 1].max() + 0.12 * ph
            if len(sp):
                hy2 = max(hy2, sp[:, 1].min() + 0.04 * ph)
            head[i] = [hp[:, 0].min() - 0.18 * pw, hp[:, 1].min() - 0.22 * ph, hp[:, 0].max() + 0.18 * pw, hy2]
            used[i] = True
        if len(tp) >= 2 and cfg.get("pose_torso", True):
            # vest / no_vest labels in this dataset span the whole upper body (no_vest often the
            # whole body), so the region reaches at least the box method's torso_bot line
            torso[i] = [tp[:, 0].min() - 0.16 * pw, tp[:, 1].min() - 0.06 * ph, tp[:, 0].max() + 0.16 * pw,
                        max(tp[:, 1].max() + 0.12 * ph, y1 + cfg.get("torso_bot", 0.70) * ph)]
            used[i] = True
    return head, torso, used


def draw_skeleton(frame, kpts, kp_conf=0.35, color=(255, 240, 120)):
    edges = ((5, 6), (5, 11), (6, 12), (11, 12), (5, 7), (7, 9), (6, 8), (8, 10),
             (11, 13), (13, 15), (12, 14), (14, 16))
    for kp in kpts:
        ok = (kp[:, 2] >= kp_conf) & (kp[:, 0] > 0)
        for a, b in edges:
            if ok[a] and ok[b]:
                cv2.line(frame, tuple(int(v) for v in kp[a, :2]), tuple(int(v) for v in kp[b, :2]), color, 1)
    return frame
