"""Merge the public PPE dataset with the team's locally labelled frames, report the
class balance, and fix imbalance by resampling (D1 task 1).

* Local labels use the order in their classes.txt; they are remapped by NAME to the
  public dataset's order, so the existing trained weights stay compatible.
* Local frames are split 70/15/15 with a fixed seed. Consecutive frames from one
  video are near-duplicates, so the split is made on contiguous blocks, not random
  frames, to avoid leaking test frames into training.
* Imbalance: train images containing a rare class (instance share < 1/(2*nc)) are
  repeated so each rare class reaches at least `--target` x its original count
  (capped at 5x). Repetition is file-level (hard links/copies) so any trainer works;
  Ultralytics' mosaic/HSV/flip augmentation then makes the copies differ.

  python scripts/prepare_data.py --public datasets --out datasets/merged                 # resampling only
  python scripts/prepare_data.py --public datasets --local <raw_frames_dir> --out datasets/merged
"""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png"}


def canon(n):
    return n.strip().lower().replace(" ", "_").replace("-", "_")


def counts(label_dir, nc):
    c = Counter()
    for f in Path(label_dir).glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    return [c.get(i, 0) for i in range(nc)]


def copy_pair(img, lab, dst_split, name=None, remap=None):
    name = name or img.stem
    (dst_split / "images").mkdir(parents=True, exist_ok=True)
    (dst_split / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dst_split / "images" / (name + img.suffix))
    lines = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                c = int(p[0])
                lines.append(" ".join([str(remap[c] if remap else c)] + p[1:]))
    (dst_split / "labels" / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="datasets")
    ap.add_argument("--local", default=None, help="optional folder with images/raw + labels/raw (+classes.txt)")
    ap.add_argument("--out", default="datasets/merged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", type=float, default=2.0)
    a = ap.parse_args()
    pub, loc, out = Path(a.public), (Path(a.local) if a.local else None), Path(a.out)
    d = yaml.safe_load((pub / "data.yaml").read_text())
    names = d["names"]
    cn = [canon(n) for n in names]
    nc = len(names)
    if out.exists():
        shutil.rmtree(out)

    # public splits
    for s in ("train", "valid", "test"):
        for img in sorted((pub / s / "images").iterdir()):
            if img.suffix.lower() in IMG_EXT:
                copy_pair(img, pub / s / "labels" / (img.stem + ".txt"), out / s)

    local_split = {}
    if a.local:
        # local frames, remapped by name, split in contiguous blocks
        local_names = [canon(n) for n in (loc / "labels" / "raw" / "classes.txt").read_text().split()]
        remap = {i: cn.index(n) for i, n in enumerate(local_names)}
        imgs = sorted(p for p in (loc / "images" / "raw").iterdir() if p.suffix.lower() in IMG_EXT)
        blocks = [imgs[i:i + 10] for i in range(0, len(imgs), 10)]
        random.Random(a.seed).shuffle(blocks)
        nb = len(blocks)
        n_test, n_val = max(1, round(0.15 * nb)), max(1, round(0.15 * nb))
        plan = {"test": blocks[:n_test], "valid": blocks[n_test:n_test + n_val], "train": blocks[n_test + n_val:]}
        for s, bl in plan.items():
            for img in [p for b in bl for p in b]:
                copy_pair(img, loc / "labels" / "raw" / (img.stem + ".txt"), out / s, name="local_" + img.stem, remap=remap)
            local_split[s] = sum(len(b) for b in bl)

    before = {s: counts(out / s / "labels", nc) for s in ("train", "valid", "test")}

    # resample rare classes in train
    tr = out / "train"
    tot = sum(before["train"])
    rare = [i for i, c in enumerate(before["train"]) if c / max(tot, 1) < 1 / (2 * nc)]
    added = 0
    if rare:
        files = list((tr / "labels").glob("*.txt"))
        with_rare = [f for f in files if any(int(l.split()[0]) in rare for l in f.read_text().splitlines() if l.strip())]
        cur = before["train"][:]
        goal = {i: min(a.target, 5.0) * before["train"][i] for i in rare}
        rep = 1
        while any(cur[i] < goal[i] for i in rare) and rep <= 4:
            for f in with_rare:
                img = next((tr / "images").glob(f.stem + ".*"))
                copy_pair(img, f, tr, name=f"{f.stem}_rs{rep}")
                for l in f.read_text().splitlines():
                    if l.strip():
                        cur[int(l.split()[0])] += 1
                added += 1
            rep += 1
    after = counts(tr / "labels", nc)

    (out / "data.yaml").write_text(yaml.safe_dump(dict(path=str(out.resolve()), train="train/images",
                                                       val="valid/images", test="test/images",
                                                       nc=nc, names=names), sort_keys=False))
    report = dict(classes=names, local_frames=local_split, instances_before=before, train_after_resampling=after,
                  rare_classes=[names[i] for i in rare], resampled_images_added=added, seed=a.seed)
    (out / "class_balance.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("\n| class | train | train (resampled) | valid | test |\n|---|---|---|---|---|")
    for i, n in enumerate(names):
        print(f"| {n} | {before['train'][i]} | {after[i]} | {before['valid'][i]} | {before['test'][i]} |")
