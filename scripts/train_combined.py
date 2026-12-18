"""Train YOLOv8s on our frames + the public Construction-PPE data (D1 task 1).

Every training setting is copied from the 50-epoch run on our frames only
(runs/yolov8s_ppe_50ep/args.yaml), so the only change is the training data.
Build the data first with scripts/merge_public.py.

  python scripts/train_combined.py --device 0        # Colab GPU (~30-60 min on a T4)
  python scripts/train_combined.py                   # laptop CPU (~10 h)
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
KEEP = ["epochs", "batch", "imgsz", "seed", "deterministic", "optimizer", "lr0", "lrf", "momentum",
        "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "box", "cls", "dfl",
        "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud",
        "fliplr", "mosaic", "mixup", "copy_paste", "erasing", "close_mosaic", "cos_lr", "patience",
        "workers", "nbs", "amp", "rect", "single_cls", "auto_augment"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-args", default=str(ROOT / "runs/yolov8s_ppe_50ep/args.yaml"))
    ap.add_argument("--weights", default=str(ROOT / "weights/yolov8s_coco_pretrained.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--name", default="yolov8s_ppe_50ep_combined")
    a = ap.parse_args()
    base = yaml.safe_load(Path(a.base_args).read_text())
    kw = {k: base[k] for k in KEEP if k in base}
    if a.epochs:
        kw["epochs"] = a.epochs
    d = yaml.safe_load((ROOT / "datasets/data_combined.yaml").read_text())
    d["path"] = (ROOT / "datasets").as_posix()
    d.pop("sources", None)
    data = ROOT / "runs/data_combined_abs.yaml"
    data.parent.mkdir(exist_ok=True)
    data.write_text(yaml.safe_dump(d, sort_keys=False))
    kw.update(data=str(data), device=a.device, project=str(ROOT / "runs"), name=a.name, exist_ok=True)
    print(kw)
    YOLO(a.weights).train(**kw)
