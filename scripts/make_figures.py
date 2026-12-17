"""Draw the report figures from results/*.json and the training log.

Writes PNGs to figures/:
  training_curves.png      validation mAP per epoch (50-epoch run)
  per_class_recall.png     recall per class, full test vs leak-free test, with the spec targets
  optimisation_tradeoff.png  detection time vs no_helmet recall for each model variant
  robustness.png           recall per stress condition (and the fixes)
  latency_breakdown.png    per-stage latency per frame, CPU vs iGPU
  scaling.png              total FPS and peak RAM for 1, 2, 4 camera streams

  python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "figures"
OUT.mkdir(exist_ok=True)

# validated default categorical slots (light surface), used in fixed order
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def pretty(model):
    m = model.replace("yolov8s_ppe_50ep_ov_", "")
    prec, size = m.split("_")
    return f"{prec.upper()} {size}"


def grouped_bars(ax, labels, series, names, colors, ylim=(0, 1.05)):
    n = len(series)
    x = np.arange(len(labels))
    w = 0.8 / n
    for i, (vals, name, c) in enumerate(zip(series, names, colors)):
        ax.bar(x + (i - (n - 1) / 2) * w, vals, w, color=c, edgecolor="white", linewidth=1.5, label=name)
    ax.set_xticks(x, labels)
    ax.set_ylim(*ylim)
    return x, w


# 1. training curves -----------------------------------------------------------------
csv = ROOT / "runs" / "yolov8s_ppe_50ep" / "results.csv"
if csv.exists():
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.plot(df["epoch"], df["metrics/mAP50(B)"], color=S[0], lw=2, label="mAP@0.5")
    a.plot(df["epoch"], df["metrics/mAP50-95(B)"], color=S[1], lw=2, label="mAP@0.5:0.95")
    for col, c in (("metrics/mAP50(B)", S[0]), ("metrics/mAP50-95(B)", S[1])):
        a.annotate(f"{df[col].iloc[-1]:.3f}", (df["epoch"].iloc[-1], df[col].iloc[-1]), xytext=(4, 0),
                   textcoords="offset points", va="center", color=TEXT, fontsize=9)
    a.set(title="Validation accuracy per epoch", xlabel="epoch", ylim=(0, 1))
    a.legend(loc="lower right")
    b.plot(df["epoch"], df["train/box_loss"], color=S[0], lw=2, label="train box loss")
    b.plot(df["epoch"], df["val/box_loss"], color=S[1], lw=2, label="val box loss")
    b.set(title="Box loss per epoch", xlabel="epoch")
    b.legend(loc="upper right")
    fig.savefig(OUT / "training_curves.png")
    plt.close(fig)

# 2. per-class recall ------------------------------------------------------------------
full = load("optimisation_test_d1protocol")
clean = load("optimisation_test_clean")
dep = "yolov8s_ppe_50ep_ov_int8_480"
rf = next(r for r in full["rows"] if r["model"] == dep)["metrics"]
rc = next(r for r in clean["rows"] if r["model"] == dep)["metrics"]
fig, ax = plt.subplots(figsize=(8, 3.8))
x, w = grouped_bars(ax, [c.replace("_", " ") for c in CLASSES],
                    [[rf[c]["R"] for c in CLASSES], [rc[c]["R"] for c in CLASSES]],
                    [f"full test ({full['meta']['n_images']} images)", f"leak-free test ({clean['meta']['n_images']} images)"],
                    S[:2])
for i, c in enumerate(CLASSES):
    for j, m in enumerate((rf, rc)):
        ax.text(x[i] + (j - 0.5) * w, m[c]["R"] + 0.01, f"{m[c]['R']:.2f}", ha="center", va="bottom",
                fontsize=8, color=TEXT)
for k, (c, t) in enumerate((("person", 0.90), ("no_helmet", 0.85))):
    i = CLASSES.index(c)
    ax.hlines(t, x[i] - 0.45, x[i] + 0.45, colors=TEXT, linestyles="--", lw=1.2,
              label="spec minimum (person 0.90, no_helmet 0.85)" if k == 0 else None)
ax.set(title="Recall per class: deployed model (YOLOv8s 50 ep, INT8, 480 px, conf 0.10)", ylabel="recall")
ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, -0.28), fontsize=9)
fig.savefig(OUT / "per_class_recall.png")
plt.close(fig)

# 3. optimisation trade-off ------------------------------------------------------------
# detection time from the dedicated speed run (results/speed_variants.json, 1 stream, 1080p),
# not from the accuracy run, whose timing shares the CPU with metric computation
speed = {r["model"]: r["latency_ms"]["detect"] for r in load("speed_variants")["rows"]} \
    if (RES / "speed_variants.json").exists() else {r["model"]: r["det_ms"] for r in full["rows"]}
order = sorted(full["rows"], key=lambda r: speed[r["model"]])
names = [pretty(r["model"]) + ("  (deployed)" if r["model"] == dep else "") for r in order]
y = np.arange(len(order))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.55 * len(order) + 1.6), sharey=True,
                             gridspec_kw={"wspace": 0.08})
ms = [speed[r["model"]] for r in order]
rec = [r["metrics"]["no_helmet"]["R"] for r in order]
a1.barh(y, ms, color=S[0], height=0.6, edgecolor="white", linewidth=1.5)
for yi, v, r in zip(y, ms, order):
    a1.text(v + 4, yi, f"{v:.0f} ms  ({r['size_mb']:.0f} MB)", va="center", fontsize=8, color=TEXT)
a1.axvline(100, color=TEXT2, ls="--", lw=1)
a1.text(102, len(order) - 0.45, "100 ms = 10 fps", fontsize=8, color=TEXT2, va="bottom")
a1.set(title="Detection time per 1080p frame (CPU)", xlabel="milliseconds (lower is faster)",
       xlim=(0, max(ms) * 1.35))
a2.barh(y, rec, color=S[1], height=0.6, edgecolor="white", linewidth=1.5)
for yi, v, r in zip(y, rec, order):
    a2.text(v + 0.005, yi, f"{v:.3f}  (mAP50 {r['metrics']['all']['AP50']:.3f})", va="center", fontsize=8, color=TEXT)
a2.axvline(0.85, color=TEXT2, ls="--", lw=1)
a2.text(0.851, len(order) - 0.45, "0.85 minimum", fontsize=8, color=TEXT2, va="bottom")
a2.set(title="no_helmet recall (full test)", xlabel="recall", xlim=(0, 1.25))
a1.set_yticks(y, names)
a1.invert_yaxis()
for ax_ in (a1, a2):
    ax_.grid(axis="x", color=GRID)
    ax_.grid(axis="y", visible=False)
fig.savefig(OUT / "optimisation_tradeoff.png")
plt.close(fig)

# 4. robustness ------------------------------------------------------------------------
rob = load("robustness")
conds = list(rob["conditions"].items()) + list(rob["improved"].items())
labels = [k.replace("_", " ").replace("+", " +\n") for k, _ in conds]
fig, ax = plt.subplots(figsize=(10, 4))
grouped_bars(ax, labels, [[v["person"]["R"] for _, v in conds], [v["no_helmet"]["R"] for _, v in conds],
                          [v["all"]["AP50"] for _, v in conds]],
             ["person recall", "no_helmet recall", "mAP@0.5"], S[:3])
ax.set(title=f"Robustness: deployed model under simulated site conditions (weakest: {rob['weakest'].replace('_', ' ')})",
       ylabel="score")
ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, -0.33))
fig.savefig(OUT / "robustness.png")
plt.close(fig)

# 5. latency breakdown -----------------------------------------------------------------
rows = []
for f, dev in (("benchmark", "CPU"), ("benchmark_gpu", "iGPU")):
    if (RES / f"{f}.json").exists():
        rows += [(dev, r) for r in load(f)["rows"] if r["streams"] == 1]
stages = ["decode", "detect", "track", "logic"]
fig, ax = plt.subplots(figsize=(8, 0.7 * len(rows) + 1.4))
names = [f"{dev}, {pretty(r['model'])}" for dev, r in rows]
left = np.zeros(len(rows))
for s, c in zip(stages, S):
    v = np.array([r["latency_ms"][s] for _, r in rows])
    ax.barh(names, v, left=left, color=c, edgecolor="white", linewidth=1.5, height=0.6,
            label={"track": "associate + track"}.get(s, s))
    left += v
for i, (_, r) in enumerate(rows):
    ax.text(left[i] + 2, i, f"{r['end_to_end_ms']:.0f} ms  ({r['per_stream_fps']:.1f} fps)", va="center",
            fontsize=8, color=TEXT)
ax.invert_yaxis()
ax.grid(axis="x", color=GRID)
ax.grid(axis="y", visible=False)
ax.set(title="Per-stage latency, one 1080p stream", xlabel="milliseconds per frame", xlim=(0, left.max() * 1.3))
ax.legend(loc="lower left", ncol=4, bbox_to_anchor=(0, -0.5 if len(rows) < 4 else -0.35))
fig.savefig(OUT / "latency_breakdown.png")
plt.close(fig)

# 6. scaling ---------------------------------------------------------------------------
series = []
for f, dev in (("benchmark", "CPU"), ("benchmark_gpu", "iGPU")):
    if (RES / f"{f}.json").exists():
        rs = load(f)["rows"]
        for m in dict.fromkeys(r["model"] for r in rs):
            series.append((f"{dev}, {pretty(m)}", [r for r in rs if r["model"] == m]))
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"wspace": 0.3})
for (name, rs), c in zip(series, S):
    st = [r["streams"] for r in rs]
    a.plot(st, [r["aggregate_fps"] for r in rs], color=c, lw=2, marker="o", ms=7, mec="white", mew=2, label=name)
    b.plot(st, [r["peak_rss_mb"] for r in rs], color=c, lw=2, marker="o", ms=7, mec="white", mew=2, label=name)
a.axhline(10, color=TEXT2, ls="--", lw=1)
a.text(1.0, 10.2, "10 fps target", fontsize=8, color=TEXT2, va="bottom")
for ax_, t, yl in ((a, "Total throughput vs camera streams", "frames per second (all streams)"),
                   (b, "Peak memory vs camera streams", "peak RAM (MB)")):
    ax_.set(title=t, xlabel="number of 1080p streams", ylabel=yl, xticks=[1, 2, 4])
    ax_.set_ylim(bottom=0)
a.legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=4, fontsize=9, frameon=False)
b.text(4, b.get_ylim()[1] * 0.02, "4 GB limit is far above (4096 MB)", fontsize=8, color=TEXT2, ha="right", va="bottom")
fig.savefig(OUT / "scaling.png")
plt.close(fig)

# detector comparison: YOLOv8s vs RT-DETR-L, same data and settings ------------------------
if (RES / "detector_comparison_test.json").exists() and (RES / "gpu_comparison.json").exists():
    dc = load("detector_comparison_test")["rows"]
    gpu = load("gpu_comparison")
    names_ = ["YOLOv8s (CNN)", "RT-DETR-L (transformer)"]
    cls_ = ["person", "helmet", "no_helmet", "vest", "no_vest"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.25})
    x = np.arange(len(cls_) + 1)
    for k, r in enumerate(dc):
        vals = [r["metrics"]["all"]["AP50"]] + [r["metrics"][c]["R"] for c in cls_]
        a1.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=S[k], label=names_[k], edgecolor="white", linewidth=1.5)
        for xi, v in zip(x, vals):
            a1.text(xi + (k - 0.5) * 0.38, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=TEXT)
    a1.set_xticks(x, ["mAP@0.5"] + [f"R {c}" for c in cls_])
    a1.set(ylim=(0, 1.12), ylabel="score (full test set)")
    a1.set_title("Accuracy: same data, 50 epochs, 640 px, seed 0", loc="left", fontsize=11, fontweight="bold", color=TEXT)
    a1.grid(axis="y", color=GRID)
    a1.set_axisbelow(True)
    a1.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    sp = [gpu["yolov8s_50ep"]["ms_per_image"], gpu["rtdetr_l_50ep"]["ms_per_image"]]
    cpu = [r["det_ms"] for r in dc]
    y = np.arange(2)
    a2.barh(y + 0.2, sp, 0.36, color=S[0:2], edgecolor="white")
    a2.barh(y - 0.2, cpu, 0.36, color=S[0:2], alpha=0.45, edgecolor="white")
    for yi, g, c in zip(y, sp, cpu):
        a2.text(g + 15, yi + 0.2, f"{g:.0f} ms GPU ({1000 / g:.0f} fps)", va="center", fontsize=8, color=TEXT)
        a2.text(c + 15, yi - 0.2, f"{c:.0f} ms CPU", va="center", fontsize=8, color=TEXT)
    a2.set_yticks(y, ["YOLOv8s", "RT-DETR-L"])
    a2.invert_yaxis()
    a2.set(xlim=(0, max(cpu) * 1.6), xlabel="ms per image (PyTorch, batch 1)")
    a2.set_title("Speed per image", loc="left", fontsize=11, fontweight="bold", color=TEXT)
    a2.grid(axis="x", color=GRID)
    a2.grid(axis="y", visible=False)
    fig.savefig(OUT / "detector_comparison.png")
    plt.close(fig)

print("figures written to", OUT)
for p in sorted(OUT.glob("*.png")):
    print(" ", p.name)
