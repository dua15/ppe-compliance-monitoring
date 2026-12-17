"""Build a leak-free test subset (D2 honesty check).

Roboflow exports name files <source>_jpg.rf.<hash>.jpg. The same source frame can
appear in train and test under different hashes, which inflates test scores.
This keeps only test images whose source frame is in neither train nor valid.

  python scripts/make_clean_test.py --root datasets --out datasets/test_clean
"""
import argparse
import re
import shutil
from pathlib import Path

src = lambda p: re.sub(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", "", Path(p).stem)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--out", default="datasets/test_clean")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    seen = {src(p) for s in ("train", "valid") for p in (root / s / "images").iterdir()}
    test = sorted((root / "test" / "images").iterdir())
    keep = [p for p in test if src(p) not in seen]
    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)
    for p in keep:
        shutil.copy2(p, out / "images" / p.name)
        lab = root / "test" / "labels" / (p.stem + ".txt")
        if lab.exists():
            shutil.copy2(lab, out / "labels" / lab.name)
    (out / "data.yaml").write_text((root / "data.yaml").read_text().replace("../test/images", "images"))
    print(f"test images {len(test)}, leak-free {len(keep)} ({len({src(p) for p in keep})} source frames) -> {out}")
