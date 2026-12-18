"""Combine a public PPE dataset with the team's own labelled frames (D1 task 1).

Public dataset: Ultralytics Construction-PPE (1,000 images, 800 train / 200 val, CC BY 4.0,
https://docs.ultralytics.com/datasets/detect/construction-ppe). Of its 12 classes, the five we
use are remapped to our ids; gloves, boots, goggles, forklift and their "no_" classes are dropped.
Images are shrunk so the longest side is at most 1024 px (training runs at 640 px, so nothing
is lost); labels are normalised, so they need no change.

Output:
  datasets/public_cppe/{train,val}/{images,labels}   remapped public data
  datasets/data_combined.yaml                          train = ours + public train,
                                                       val   = ours + public val,
                                                       test  = our held-out test set (unchanged)

  python scripts/merge_public.py --zip "%USERPROFILE%/Downloads/construction-ppe.zip"
"""
import argparse
import io
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OURS = ["helmet", "no helmet", "no vest", "person", "vest"]          # datasets/data.yaml order
# Construction-PPE id -> our id
MAP = {0: 0,    # helmet
       6: 1,    # no_helmet
       11: 2,   # no_vest
       5: 3,    # Person
       2: 4}    # vest
MAX_SIDE = 1024

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(Path.home() / "Downloads/construction-ppe.zip"))
    ap.add_argument("--out", default=str(ROOT / "datasets/public_cppe"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    counts = {s: Counter() for s in ("train", "val")}
    n_img = Counter()
    with zipfile.ZipFile(a.zip) as z:
        names = z.namelist()
        labels = {n for n in names if "/labels/" in n and n.endswith(".txt")}
        for n in sorted(names):
            if "/images/" not in n or n.endswith("/"):
                continue
            split = n.split("/images/")[1].split("/")[0]
            stem = Path(n).stem
            lab = n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            rows = []
            if lab in labels:
                for line in z.read(lab).decode().splitlines():
                    p = line.split()
                    if len(p) == 5 and int(p[0]) in MAP:
                        rows.append(" ".join([str(MAP[int(p[0])])] + p[1:]))
                        counts[split][OURS[MAP[int(p[0])]]] += 1
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            s = MAX_SIDE / max(h, w)
            if s < 1:
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            for sub in ("images", "labels"):
                (out / split / sub).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / split / "images" / f"cppe_{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / split / "labels" / f"cppe_{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            n_img[split] += 1

    ds = ROOT / "datasets"
    cfg = dict(path=".", train=["train/images", "public_cppe/train/images"],
               val=["valid/images", "public_cppe/val/images"], test="test/images",
               nc=len(OURS), names=OURS,
               sources={"own": "178 frames labelled by the team (Roboflow ppe-5class-clean v2)",
                        "public": "Ultralytics Construction-PPE, CC BY 4.0, 5 of 12 classes remapped"})
    (ds / "data_combined.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for s in ("train", "val"):
        print(f"public {s}: {n_img[s]} images", dict(sorted(counts[s].items())))
    print("wrote", ds / "data_combined.yaml")
