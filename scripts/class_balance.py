"""Report the class balance of every split (D1 task 1) and draw figures/class_balance.png.

Counts label instances and images-containing-class per split, flags rare classes
(instance share < 1/(2*nc), the same rule scripts/prepare_data.py resamples on) and
writes results/class_balance.{json,md}.

  python scripts/class_balance.py
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"
SPLITS = ["train", "valid", "test", "test_clean"]
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def count(split, nc):
    inst, imgs = Counter(), Counter()
    files = list((DS / split / "labels").glob("*.txt"))
    for f in files:
        ids = [int(l.split()[0]) for l in f.read_text().splitlines() if l.strip()]
        inst.update(ids)
        imgs.update(set(ids))
    return len(files), [inst.get(i, 0) for i in range(nc)], [imgs.get(i, 0) for i in range(nc)]


if __name__ == "__main__":
    names = [n.replace(" ", "_") for n in yaml.safe_load(open(DS / "data.yaml"))["names"]]
    nc = len(names)
    out = {"classes": names, "splits": {}}
    for s in SPLITS:
        if (DS / s / "labels").exists():
            n, inst, imgs = count(s, nc)
            out["splits"][s] = {"images": n, "instances": inst, "images_with_class": imgs}
    tr = out["splits"]["train"]["instances"]
    tot = sum(tr)
    out["rare_in_train"] = [names[i] for i in range(nc) if tr[i] / tot < 1 / (2 * nc)]
    out["imbalance_ratio_max_min"] = round(max(tr) / max(min(tr), 1), 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/class_balance.json").write_text(json.dumps(out, indent=2))

    md = ["| split | images | " + " | ".join(names) + " |", "|---|---|" + "---|" * nc]
    for s, d in out["splits"].items():
        t = sum(d["instances"])
        md.append(f"| {s} | {d['images']} | " + " | ".join(f"{c} ({100 * c / t:.1f} %)" for c in d["instances"]) + " |")
    md.append("")
    md.append(f"Rare classes in train (share < 1/(2*nc) = {100 / (2 * nc):.0f} %): {', '.join(out['rare_in_train']) or 'none'}; "
              f"largest/smallest class ratio {out['imbalance_ratio_max_min']}:1.")
    (ROOT / "results/class_balance.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 160, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(nc)
    sp = [s for s in ("train", "valid", "test") if s in out["splits"]]
    w = 0.8 / len(sp)
    for k, s in enumerate(sp):
        v = out["splits"][s]["instances"]
        ax.bar(x + (k - (len(sp) - 1) / 2) * w, v, w * 0.92, color=S[k], label=f"{s} ({out['splits'][s]['images']} images)")
        if s == "train":
            for xi, vi in zip(x, v):
                ax.text(xi + (k - (len(sp) - 1) / 2) * w, vi + 12, str(vi), ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, names)
    ax.set(ylabel="labelled boxes", title="")
    ax.set_title("Class balance: labelled boxes per class and split", loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/class_balance.png")
    print("figure -> figures/class_balance.png")
