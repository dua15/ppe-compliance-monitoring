"""Class-imbalance fix by loss weighting (D1 task 1).

Why not resampling: all 75 training frames come from one site video, so a rare class
appears in almost every frame (vest in 73/75, no_helmet in 74/75). Repeating the
frames that contain a rare class repeats every class equally and leaves the balance
unchanged (checked with scripts/prepare_data.py). Instead the classification loss is
weighted per class by inverse training frequency raised to `--cls-pw` (Ultralytics'
built-in cls_pw; weights normalised to mean 1). cls_pw=0.5 (square-root weighting) is
a damped compromise: full inverse frequency (1.0) would weight vest ~12x helmet.

Everything else is copied from the deployed 50-epoch run (runs/yolov8s_ppe_50ep/args.yaml),
so the only change is the loss weighting.

  python scripts/train_weighted.py                  # cls_pw 0.5, 50 epochs, CPU
  python scripts/train_weighted.py --device 0       # on a GPU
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
    ap.add_argument("--cls-pw", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="yolov8s_ppe_50ep_clsw")
    a = ap.parse_args()
    base = yaml.safe_load(Path(a.base_args).read_text())
    kw = {k: base[k] for k in KEEP if k in base}
    d = yaml.safe_load((ROOT / "datasets/data.yaml").read_text())
    data = ROOT / "runs/data_abs.yaml"
    data.write_text(yaml.safe_dump(dict(path=(ROOT / "datasets").as_posix(), train="train/images",
                                        val="valid/images", test="test/images", nc=d["nc"], names=d["names"])))
    kw.update(data=str(data), cls_pw=a.cls_pw, device=a.device, project=str(ROOT / "runs"), name=a.name,
              exist_ok=True)
    print(kw)
    YOLO(a.weights).train(**kw)
