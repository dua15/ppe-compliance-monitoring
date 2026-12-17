"""YOLOv8 detector backends.

OnnxDetector runs an exported YOLOv8 .onnx with ONNX Runtime and does its own
letterbox + NMS, so deployment needs only numpy, opencv and onnxruntime (no torch).
UltralyticsDetector wraps a .pt file and is used for comparison / accuracy checks.

Both return a Detections object: xyxy (N,4) float32 in original pixels,
scores (N,), cls (N,) int, and .names (list of canonical class names).
"""
import ast
from dataclasses import dataclass

import cv2
import numpy as np

from . import canon


@dataclass
class Detections:
    xyxy: np.ndarray
    scores: np.ndarray
    cls: np.ndarray
    names: list

    def of(self, name):
        if name not in self.names:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        m = self.cls == self.names.index(name)
        return self.xyxy[m], self.scores[m]

    def __len__(self):
        return len(self.scores)


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def nms_per_class(boxes, scores, cls, iou):
    keep = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        k = cv2.dnn.NMSBoxes(
            [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes[idx]],
            scores[idx].astype(float).tolist(), 0.0, iou)
        keep.extend(idx[np.array(k, dtype=int).reshape(-1)])
    return np.array(sorted(keep), dtype=int)


class OnnxDetector:
    def __init__(self, weights, imgsz=640, conf=0.25, iou=0.5, aliases=None,
                 providers=("CPUExecutionProvider",), threads=0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(weights), so, providers=list(providers))
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.fp16 = "float16" in inp.type
        shape = inp.shape
        self.imgsz = shape[2] if isinstance(shape[2], int) else imgsz
        self.conf, self.iou = conf, iou
        meta = self.sess.get_modelmeta().custom_metadata_map
        raw = ast.literal_eval(meta["names"]) if "names" in meta else {}
        aliases = aliases or {}
        self.names = [canon(raw[i], aliases) for i in sorted(raw)] if raw else None

    def __call__(self, img):
        lb, r, dx, dy = letterbox(img, self.imgsz)
        x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float16 if self.fp16 else np.float32) / 255.0
        out = self.sess.run(None, {self.input_name: np.ascontiguousarray(x)})[0][0]  # (4+nc, A)
        xyxy, scores, cls, nc = decode_yolo(out, img.shape, r, dx, dy, self.conf, self.iou)
        return Detections(xyxy, scores, cls, self.names or [str(i) for i in range(nc)])


def decode_yolo(out, img_shape, r, dx, dy, conf, iou):
    """Raw YOLOv8 head output (4+nc, A) -> boxes in original image pixels after NMS."""
    out = out.astype(np.float32).T
    cls_scores = out[:, 4:]
    cls = cls_scores.argmax(1)
    scores = cls_scores[np.arange(len(cls)), cls]
    m = scores >= conf
    b, scores, cls = out[m, :4], scores[m], cls[m]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - dx) / r
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - dy) / r
    h, w = img_shape[:2]
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    if len(scores):
        k = nms_per_class(xyxy, scores, cls, iou)
        xyxy, scores, cls = xyxy[k], scores[k], cls[k]
    return xyxy.astype(np.float32), scores.astype(np.float32), cls.astype(int), cls_scores.shape[1]


class OpenVinoDetector:
    """OpenVINO IR (.xml/.bin, or the export folder holding them + metadata.yaml).
    Used on Intel laptops; FP32, FP16 and NNCF-INT8 IRs share this code path."""

    def __init__(self, weights, imgsz=640, conf=0.25, iou=0.5, aliases=None, device="CPU", threads=0, **_):
        import openvino as ov
        import yaml
        from pathlib import Path
        p = Path(weights)
        xml = p if p.suffix == ".xml" else next(p.glob("*.xml"))
        core = ov.Core()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if threads and device == "CPU":
            cfg["INFERENCE_NUM_THREADS"] = threads
        self.model = core.compile_model(core.read_model(str(xml)), device, cfg)
        self.req = self.model.create_infer_request()
        shp = self.model.inputs[0].get_partial_shape()
        self.imgsz = shp[2].get_length() if shp[2].is_static else imgsz
        self.conf, self.iou = conf, iou
        meta = xml.parent / "metadata.yaml"
        aliases = aliases or {}
        self.names = None
        if meta.exists():
            raw = yaml.safe_load(meta.read_text())["names"]
            self.names = [canon(raw[i], aliases) for i in sorted(raw)]

    def __call__(self, img):
        lb, r, dx, dy = letterbox(img, self.imgsz)
        x = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        out = self.req.infer({0: x})[self.model.outputs[0]][0]
        xyxy, scores, cls, nc = decode_yolo(out, img.shape, r, dx, dy, self.conf, self.iou)
        return Detections(xyxy, scores, cls, self.names or [str(i) for i in range(nc)])


class UltralyticsDetector:
    def __init__(self, weights, imgsz=640, conf=0.25, iou=0.5, aliases=None, device="cpu", **_):
        from ultralytics import RTDETR, YOLO
        # RT-DETR checkpoints need their own wrapper (transformer head, no NMS)
        self.model = RTDETR(str(weights)) if "rtdetr" in str(weights).lower() else YOLO(str(weights))
        self.imgsz, self.conf, self.iou, self.device = imgsz, conf, iou, device
        aliases = aliases or {}
        self.names = [canon(self.model.names[i], aliases) for i in sorted(self.model.names)]

    def __call__(self, img):
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                               device=self.device, verbose=False)[0].boxes
        return Detections(r.xyxy.cpu().numpy().astype(np.float32), r.conf.cpu().numpy(),
                          r.cls.cpu().numpy().astype(int), self.names)


def build_detector(cfg, weights=None, **over):
    m = dict(cfg["model"])
    m.update({k: v for k, v in over.items() if v is not None})
    w = str(weights or m["weights"])
    kw = dict(imgsz=m["imgsz"], conf=m["conf"], iou=m["iou"], aliases=m.get("aliases", {}))
    if w.endswith(".onnx"):
        return OnnxDetector(w, providers=m.get("providers", ["CPUExecutionProvider"]),
                            threads=m.get("threads", 0), **kw)
    from pathlib import Path
    if w.endswith(".xml") or (Path(w).is_dir() and any(Path(w).glob("*.xml"))):
        return OpenVinoDetector(w, device=m.get("device", "CPU"), threads=m.get("threads", 0), **kw)
    return UltralyticsDetector(w, **kw)
