"""Export the trained detector and build optimised variants (D2 task 1).

Two deployment runtimes are supported; pick with --runtime.

openvino (default; used on our Intel laptop)
  weights/<stem>_ov_fp32_640/   FP32 IR, 640x640        baseline
  weights/<stem>_ov_fp32_480/   FP32 IR, 480x480        smaller input size
  weights/<stem>_ov_fp16_640/   FP16-compressed weights (halves disk/RAM; CPU computes in FP32, iGPU in FP16)
  weights/<stem>_ov_int8_640/   INT8 post-training quantisation with NNCF, calibrated on --n-calib images

onnx (ONNX Runtime; needs the `onnx` package, which Smart App Control blocked on our laptop,
      so we ran this variant on Colab)
  <stem>.onnx, <stem>_480.onnx, <stem>_int8.onnx (static QDQ, Conv only), <stem>_fp16.onnx

Calibration images are a seeded random sample from every train folder given with
--calib (public train split + local frames), never from the test split.

  python scripts/export_models.py --pt weights/yolov8n_ppe_best.pt
  python scripts/export_models.py --runtime onnx --pt weights/yolov8n_ppe_best.pt
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon.detector import letterbox  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def calib_images(dirs, n, seed):
    imgs = sorted(p for d in dirs for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)
    random.Random(seed).shuffle(imgs)
    return imgs[:n]


def preprocess(path, size):
    lb, *_ = letterbox(cv2.imread(str(path)), size)
    return np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


# ----------------------------------------------------------------------------- OpenVINO
def ov_export(pt, imgsz, dst, half=False):
    from ultralytics import YOLO
    p = YOLO(str(pt)).export(format="openvino", imgsz=imgsz, half=half)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.move(p, dst)
    print("exported", dst)


def ov_int8(fp32_dir, dst, images, imgsz):
    import nncf
    import openvino as ov
    xml = next(Path(fp32_dir).glob("*.xml"))
    model = ov.Core().read_model(str(xml))
    ds = nncf.Dataset(images, lambda p: preprocess(p, imgsz))
    # Keep the detection head's final concat/box-decoding in FP32: it carries the
    # box coordinates, and quantising it costs localisation accuracy for little speed.
    q = nncf.quantize(model, ds, preset=nncf.QuantizationPreset.MIXED, subset_size=len(images),
                      model_type=None, ignored_scope=nncf.IgnoredScope(types=["Concat", "Sigmoid", "Multiply"],
                                                                      validate=False))
    dst = Path(dst)
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    ov.save_model(q, str(dst / xml.name))
    shutil.copy2(Path(fp32_dir) / "metadata.yaml", dst / "metadata.yaml")
    print("quantized", dst, f"({len(images)} calibration images)")


# ----------------------------------------------------------------------------- ONNX Runtime
def onnx_export(pt, imgsz, out):
    from ultralytics import YOLO
    p = YOLO(str(pt)).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
    shutil.move(p, out)
    print("exported", out)


class _Calib:
    def __init__(self, images, input_name, imgsz):
        self.it, self.name, self.size = iter(images), input_name, imgsz

    def get_next(self):
        p = next(self.it, None)
        return None if p is None else {self.name: preprocess(p, self.size)}


def onnx_int8(fp32, out, images, imgsz):
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = Path(out).with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    name = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    quantize_static(str(pre), str(out), _Calib(images, name, imgsz), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv"], calibrate_method=CalibrationMethod.MinMax)
    pre.unlink(missing_ok=True)
    _copy_meta(fp32, out)
    print("quantized", out)


def onnx_fp16(fp32, out):
    import onnx
    from onnxconverter_common import float16
    onnx.save(float16.convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(out))
    _copy_meta(fp32, out)
    print("fp16", out)


def _copy_meta(src, dst):
    import onnx
    s, d = onnx.load(str(src)), onnx.load(str(dst))
    have = {p.key for p in d.metadata_props}
    for p in s.metadata_props:
        if p.key not in have:
            d.metadata_props.append(p)
    onnx.save(d, str(dst))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="weights/yolov8s_ppe_50ep.pt")
    ap.add_argument("--runtime", choices=["openvino", "onnx"], default="openvino")
    ap.add_argument("--calib", nargs="+", default=["datasets/train/images"])   # train only, never test frames
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--small", type=int, default=480)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=["fp32", "small", "fp16", "int8", "int8_small"])
    a = ap.parse_args()
    imgs = calib_images([d for d in a.calib if Path(d).exists()], a.n_calib, a.seed)
    pt = Path(a.pt)
    if a.runtime == "openvino":
        w = pt.parent / pt.stem          # e.g. weights/yolov8s_ppe_50ep_ov_int8_480
        if "fp32" in a.only:
            ov_export(pt, 640, Path(f"{w}_ov_fp32_640"))
        if "small" in a.only:
            ov_export(pt, a.small, Path(f"{w}_ov_fp32_{a.small}"))
        if "fp16" in a.only:
            ov_export(pt, 640, Path(f"{w}_ov_fp16_640"), half=True)
        if "int8" in a.only:
            ov_int8(Path(f"{w}_ov_fp32_640"), Path(f"{w}_ov_int8_640"), imgs, 640)
        if "int8_small" in a.only:                # both optimisations combined
            ov_int8(Path(f"{w}_ov_fp32_{a.small}"), Path(f"{w}_ov_int8_{a.small}"), imgs, a.small)
    else:
        stem = pt.with_suffix("")
        fp32 = Path(f"{stem}.onnx")
        if "fp32" in a.only:
            onnx_export(pt, 640, fp32)
        if "small" in a.only:
            onnx_export(pt, a.small, Path(f"{stem}_{a.small}.onnx"))
        if "int8" in a.only:
            onnx_int8(fp32, Path(f"{stem}_int8.onnx"), imgs, 640)
        if "fp16" in a.only:
            onnx_fp16(fp32, Path(f"{stem}_fp16.onnx"))
