"""Fine-tune the two detector families on the same data, same seed, same epochs
(D1 task 2). Run on Colab/Kaggle GPU:

  !pip install -q ultralytics==8.3.*
  !python scripts/train.py --data datasets/merged/data.yaml --model yolov8s.pt --name yolov8s_ppe
  !python scripts/train.py --data datasets/merged/data.yaml --model rtdetr-l.pt --name rtdetr_l_ppe --batch 8

Then compare both with:
  !yolo val model=runs/yolov8s_ppe/weights/best.pt data=datasets/merged/data.yaml split=test
  python scripts/eval_models.py --models runs/yolov8s_ppe/weights/best.pt runs/rtdetr_l_ppe/weights/best.pt
"""
import argparse

from ultralytics import RTDETR, YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/merged/data.yaml")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--name", default="yolov8s_ppe")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    M = RTDETR if "rtdetr" in a.model.lower() else YOLO
    M(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed, deterministic=True,
                     project="runs", name=a.name, exist_ok=True, patience=20,
                     # augmentation that targets the site conditions: dust/haze (hsv_v), small far heads (scale),
                     # mirrored views (fliplr), crowding (mosaic, copy_paste is seg-only so not used)
                     hsv_h=0.015, hsv_s=0.6, hsv_v=0.5, degrees=5, scale=0.5, fliplr=0.5, mosaic=1.0,
                     close_mosaic=10)
