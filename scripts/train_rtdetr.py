"""Train the second detector family (RT-DETR-L, transformer) for the D1 comparison.

Fair setup: every training hyper-parameter is copied from the YOLOv8s run
(runs/yolov8s_ppe_50ep/args.yaml): same data, epochs, image size, batch, seed and
augmentation. Only the model and its optimiser settings change: with YOLO's
"optimizer=auto" (AdamW lr 1.1e-3) and warmup_bias_lr=0.1 the transformer's losses
went to NaN in the first epoch. Two changes fix it, and they are the only differences:
  * deterministic=False: with PyTorch's deterministic algorithms on (CPU, torch 2.15) the
    transformer's deformable-attention backward pass returns NaN from the first batch.
    The seed is still 0, so runs are repeatable up to tiny floating-point differences.
  * AdamW, lr0 = 1e-4, no bias warm-up boost: the optimiser setting the RT-DETR authors and
    Ultralytics recommend (YOLO's auto rule picks lr 1.1e-3 with a 0.1 bias warm-up).
  * Non-finite-gradient guard: even so, some batches give NaN gradients on CPU (the weights
    turned NaN within 5 steps while lr was still 2e-5, so it is not an exploding step). As
    mixed-precision training does, an optimiser step whose gradients are not all finite is
    skipped; skipped steps are counted in runs/<name>/skipped_steps.csv.

  python scripts/train_rtdetr.py                 # 50 epochs, CPU
  python scripts/train_rtdetr.py --epochs 30 --device 0   # e.g. on Colab GPU
"""
import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import RTDETR

ROOT = Path(__file__).resolve().parents[1]
KEEP = ["epochs", "patience", "batch", "imgsz", "workers", "optimizer", "seed", "deterministic", "close_mosaic",
        "amp", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "nbs",
        "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr",
        "mosaic", "mixup", "copy_paste", "auto_augment", "erasing", "cos_lr"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="runs/yolov8s_ppe_50ep/args.yaml", help="YOLO run whose settings are copied")
    ap.add_argument("--weights", default="weights/rtdetr-l_coco_pretrained.pt")
    ap.add_argument("--epochs", type=int, default=None, help="override (default: same as the reference run)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="rtdetr_l_ppe_50ep")
    a = ap.parse_args()

    ref = yaml.safe_load(open(ROOT / a.ref))
    kw = {k: ref[k] for k in KEEP if k in ref and ref[k] is not None}
    # absolute-path data file (the Roboflow data.yaml uses ../ paths)
    names = yaml.safe_load(open(ROOT / "datasets/data.yaml"))["names"]
    data = ROOT / "runs" / "data_abs.yaml"
    data.parent.mkdir(exist_ok=True)
    data.write_text(yaml.safe_dump({"path": str(ROOT / "datasets").replace("\\", "/"), "train": "train/images",
                                    "val": "valid/images", "test": "test/images", "nc": len(names), "names": names}))
    kw.update(data=str(data), project=str(ROOT / "runs"), name=a.name, exist_ok=True, device=a.device)
    kw.update(optimizer="AdamW", lr0=1e-4, warmup_bias_lr=0.0, deterministic=False)   # see docstring
    if a.epochs:
        kw["epochs"] = a.epochs
    print("training with", kw)
    model = RTDETR(str(ROOT / a.weights))
    stats = {"skipped": 0, "steps": 0}

    def guard(trainer):
        orig = trainer.optimizer_step

        def safe_step():
            stats["steps"] += 1
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in trainer.model.parameters()):
                stats["skipped"] += 1
                trainer.optimizer.zero_grad()
                return
            orig()
        trainer.optimizer_step = safe_step

    def log_epoch(trainer):
        f = Path(trainer.save_dir) / "skipped_steps.csv"
        if not f.exists():
            f.write_text("epoch,optimizer_steps,skipped\n")
        with open(f, "a") as h:
            h.write(f"{trainer.epoch + 1},{stats['steps']},{stats['skipped']}\n")
        print(f"[guard] epoch {trainer.epoch + 1}: {stats['skipped']} of {stats['steps']} steps skipped so far", flush=True)

    model.add_callback("on_pretrain_routine_end", guard)
    model.add_callback("on_train_epoch_end", log_epoch)
    model.train(**kw)
