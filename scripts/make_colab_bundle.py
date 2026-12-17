"""Pack what the Colab notebook needs to train RT-DETR-L on a free GPU (D1 detector comparison).

The bundle holds the labelled frames (train / valid / test / test_clean), the RT-DETR
training script, the YOLOv8s run settings it copies, and the trained YOLOv8s weights
(so both detectors are timed on the same GPU). No video is included.

  python scripts/make_colab_bundle.py           # -> colab/colab_bundle.zip
Then open colab/rtdetr_colab.ipynb in Google Colab and follow its cells.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["scripts/train_rtdetr.py", "runs/yolov8s_ppe_50ep/args.yaml", "weights/yolov8s_ppe_50ep.pt",
         "datasets/data.yaml"]
DIRS = ["datasets/train", "datasets/valid", "datasets/test", "datasets/test_clean"]

if __name__ == "__main__":
    out = ROOT / "colab" / "colab_bundle.zip"
    out.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(ROOT / f, f)
            n += 1
        for d in DIRS:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".txt", ".yaml"}:
                    z.write(p, p.relative_to(ROOT).as_posix())
                    n += 1
    print(f"{n} files, {out.stat().st_size / 2**20:.1f} MB -> {out}")
