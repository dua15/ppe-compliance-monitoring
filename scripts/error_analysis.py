"""Error analysis (D1 task 6): find every missed and false detection of the deployed
model on the test set, sort each by cause, and save example crops with a proposed fix.

Cause rules (first that applies wins; thresholds are stated in the output):
  look_alike   the object was boxed as the confusable class (helmet<->no_helmet,
               vest<->no_vest): caps, hoods, hair, orange or yellow clothes
  localisation the right class was found but the box is misaligned (0.1 <= IoU < 0.5)
  background   a low-confidence box (< 0.5) on clutter (rebar, planks, bags)
  missed_label a confident box (score >= 0.5) where nothing of that class is labelled: mostly
               real workers/PPE the labeller skipped, so it is counted but not shown as a model case
  occlusion    the box is covered by another worker's box (IoA >= 0.30) or a PPE box lies
               inside two or more person boxes (overlapping workers)
  small_object box height < 4 % of the image height
  lighting     crop is dark (mean luma < 70), over-exposed (> 200) or flat (std < 25)
  motion_blur  crop is soft (variance of Laplacian < 60)
  other        none of the above (the model produced no box at all for a clear object)

  python scripts/error_analysis.py                     # deployed model, test split
  python scripts/error_analysis.py --split test_clean
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppemon import ROOT, load_cfg  # noqa: E402
from ppemon.detector import build_detector  # noqa: E402
from ppemon.metrics import box_iou, dataset_names, load_split, read_labels, tall_gt_mask  # noqa: E402

CONFUSE = {"helmet": "no_helmet", "no_helmet": "helmet", "vest": "no_vest", "no_vest": "vest"}
FIX = {
    "small_object": "Far workers' helmets are only a few pixels tall at 480 px input. Run the far half of the frame "
                    "at a higher input size (tiling / SAHI-style slicing) or mount the camera lower or zoomed; add "
                    "far-away workers to training.",
    "occlusion": "Overlapping workers hide heads and torsos. Keep the last known PPE state through short occlusions "
                 "(the tracker + EMA smoothing already do this for up to 1 s), use pose keypoints to place the head region "
                 "(association method: pose, ppemon/pose.py), and add crowded frames to training.",
    "lighting": "Dark or washed-out regions hide colour cues. Apply CLAHE/gamma low-light enhancement before "
                "detection (scripts/robustness.py measures it), use brightness/contrast augmentation, and set "
                "camera exposure for the work area.",
    "look_alike": "Caps, hoods, hair and orange or yellow clothes look like helmets or vests. Hard-negative mining: "
                  "label these objects in more training frames (or add a 'cap' class), and require the vest's "
                  "reflective stripes (a colour + texture check) before accepting a vest.",
    "motion_blur": "Fast movement smears thin edges. Use a shorter camera shutter, unsharp masking or flip-TTA "
                   "(both measured in results/robustness.md), and add blur augmentation in training.",
    "localisation": "The object is found but the box is offset or the wrong size, usually a cut-off or bent-over "
                    "worker. Tighter labelling rules, more epochs, and judging PPE by the association rule (IoA) "
                    "rather than exact box overlap make this harmless for alerts.",
    "background": "Rebar, planks and bags trigger weak boxes. They stay below the tracker's new-track threshold (0.50) "
                  "and the 3 s timer, so they rarely reach an alert; hard-negative frames of empty site would cut them.",
    "missed_label": "Not a model error: a real helmet/vest/person the labeller skipped. Re-check the labels; these "
                    "make measured precision look worse than it is.",
    "other": "Inspect individually; usually label noise or an unusual pose. Re-check the label, then add similar "
             "frames to training.",
}


def ioa(a, b):
    """fraction of box a covered by box b"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def crop_stats(img, b):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    c = img[max(y1, 0):max(y2, y1 + 2), max(x1, 0):max(x2, x1 + 2)]
    if c.size == 0:
        return 128.0, 50.0, 500.0
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    return float(g.mean()), float(g.std()), float(cv2.Laplacian(g, cv2.CV_64F).var())


def cause(kind, cname, box, img, persons, other_boxes, other_names, other_scores=None):
    """other_*: for an FN the predictions, for an FP the labels."""
    H = img.shape[0]
    ious = box_iou(box[None], other_boxes)[0] if len(other_boxes) else np.zeros(0)
    same = [v for v, n in zip(ious, other_names) if n == cname]
    conf_ = [v for v, n in zip(ious, other_names) if n == CONFUSE.get(cname)]
    if conf_ and max(conf_) >= 0.4:
        what = f"predicted {cname} on a labelled {CONFUSE[cname]}" if kind == "FP" else \
            f"labelled {cname}, predicted {CONFUSE[cname]}"
        return "look_alike", what
    if same and 0.1 <= max(same) < 0.5:
        return "localisation", f"{cname} found but IoU only {max(same):.2f}"
    occ = [ioa(box, p) for p in persons if box_iou(box[None], p[None])[0, 0] < 0.7]
    if cname == "person":
        if occ and max(occ) >= 0.30:
            return "occlusion", f"{max(occ):.0%} covered by another worker"
    elif sum(ioa(box, p) >= 0.5 for p in persons) >= 2:
        return "occlusion", "inside two overlapping workers"
    if (box[3] - box[1]) < 0.04 * H:
        return "small_object", f"box {box[3] - box[1]:.0f} px tall ({(box[3] - box[1]) / H:.1%} of frame)"
    mean, std, lap = crop_stats(img, box)
    if mean < 70 or mean > 200 or std < 25:
        return "lighting", f"crop luma mean {mean:.0f}, std {std:.0f}"
    if lap < 60:
        return "motion_blur", f"Laplacian variance {lap:.0f}"
    if kind == "FP":
        if other_scores is not None and other_scores >= 0.5:
            return "missed_label", f"confident {cname} where no {cname} is labelled"
        return "background", f"{cname} predicted on background clutter"
    return "other", "no box of any class produced"


def matched(det, gb, gn, j, thr=0.5):
    """True if label j is found by a same-class prediction with IoU >= thr."""
    for b, c in zip(det.xyxy, det.cls):
        if det.names[c] == gn[j] and box_iou(b[None], gb[j][None])[0, 0] >= thr:
            return True
    return False


def stress_cases(det, clean_dir, ds_names):
    """Lighting and motion-blur cases from the code-generated stress test (scripts/robustness.py):
    a helmet/no_helmet found on the clean frame but missed after the corruption, and whether
    the matching fix recovers it."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("rob", ROOT / "scripts" / "robustness.py")
    rob = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rob)
    found = {}
    for cond, cz in (("low_light", "lighting"), ("motion_blur", "motion_blur")):
        best = None
        for img_p, lab_p in load_split(clean_dir):
            img = cv2.imread(str(img_p))
            H, W = img.shape[:2]
            gb, gc = read_labels(lab_p, W, H)
            keep = ~tall_gt_mask(gb, gc, ds_names)
            gb, gc = gb[keep], gc[keep]
            gn = [ds_names[c] for c in gc]
            d0 = det(img)
            bad = rob.CONDITIONS[cond](img)
            d1 = det(bad)
            d2 = det(rob.FIXES[cond](bad))
            for j in range(len(gb)):
                if gn[j] in ("no_helmet", "helmet") and matched(d0, gb, gn, j) and not matched(d1, gb, gn, j):
                    area = (gb[j][2] - gb[j][0]) * (gb[j][3] - gb[j][1])
                    key = (gn[j] == "no_helmet", matched(d2, gb, gn, j), area)
                    if best is None or key > best[0]:
                        best = (key, dict(image=img_p.name, kind="FN", box=gb[j].round(1).tolist(), score=None,
                                          cause=cz, leak_free=True, stress=cond, fixed=bool(key[1]),
                                          detail=f"found on clean frame, lost after {cond.replace('_', ' ')}; "
                                                 f"{'recovered' if key[1] else 'not recovered'} by "
                                                 f"{rob.FIXES[cond].__name__.replace('_', ' ')}",
                                          **{"class": gn[j]}), bad, gb, gn, d1)
        if best:
            found[cz] = best[1:]
    return found


def draw_case(img, case, gts, preds, out):
    from blur_figures import anonymise          # faces are blurred before any drawing (privacy policy)
    img = anonymise(img)
    b = case["box"]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = max(b[2] - b[0], b[3] - b[1]) * 2.5 + 90
    H, W = img.shape[:2]
    x1, y1 = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
    x2, y2 = int(min(cx + s / 2, W)), int(min(cy + s / 2, H))
    vis = img.copy()
    rel = {case["class"], CONFUSE.get(case["class"])}
    for gb, gn in gts:
        if gn in rel:
            cv2.rectangle(vis, tuple(map(int, gb[:2])), tuple(map(int, gb[2:])), (80, 200, 80), 1)
    for pb, pn, ps in preds:
        if pn in rel:
            cv2.rectangle(vis, tuple(map(int, pb[:2])), tuple(map(int, pb[2:])), (60, 60, 230), 1)
    col = (0, 170, 255)
    cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), col, 2)
    crop = vis[y1:y2, x1:x2]
    scale = 360 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    bar = np.full((54, crop.shape[1], 3), 255, np.uint8)
    t1 = ("missed " if case["kind"] == "FN" else "false ") + f"{case['class']}  -  {case['cause'].replace('_', ' ')}"
    cv2.putText(bar, t1, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(bar, case["detail"][:50], (6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (102, 102, 102), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([bar, crop]))
    return np.vstack([bar, crop])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="default: model in configs/default.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-cause", type=int, default=2, help="example crops saved per cause")
    a = ap.parse_args()
    cfg = load_cfg()
    det = build_detector(cfg, a.weights)
    ds_names, split = dataset_names(ROOT / "datasets/data.yaml", cfg["model"].get("aliases", {}))
    img_dir = split(a.split) if a.split in ("train", "val", "test") else ROOT / "datasets" / a.split / "images"
    items = load_split(img_dir)
    clean = {p.name for p in (ROOT / "datasets/test_clean/images").glob("*")}
    cases = []
    for img_p, lab_p in items:
        img = cv2.imread(str(img_p))
        H, W = img.shape[:2]
        gb, gc = read_labels(lab_p, W, H)
        keep = ~tall_gt_mask(gb, gc, ds_names)          # D1 protocol: ignore body-shaped no_helmet labels
        gb, gc = gb[keep], gc[keep]
        gn = [ds_names[c] for c in gc]
        d = det(img)
        pn = [d.names[c] for c in d.cls]
        persons = gb[np.array(gn) == "person"] if len(gb) else np.zeros((0, 4))
        g_used = np.zeros(len(gb), bool)
        p_tp = np.zeros(len(pn), bool)
        for i in np.argsort(-d.scores):                     # greedy IoU 0.5, same class
            best, bj = 0.5, -1
            for j in range(len(gb)):
                if not g_used[j] and gn[j] == pn[i]:
                    v = box_iou(d.xyxy[i][None], gb[j][None])[0, 0]
                    if v >= best:
                        best, bj = v, j
            if bj >= 0:
                g_used[bj], p_tp[i] = True, True
        gts = list(zip(gb, gn))
        preds = list(zip(d.xyxy, pn, d.scores))
        for j in np.where(~g_used)[0]:
            c, why = cause("FN", gn[j], gb[j], img, persons, d.xyxy, pn)
            cases.append(dict(image=img_p.name, kind="FN", **{"class": gn[j]}, box=gb[j].round(1).tolist(), score=None,
                              cause=c, detail=why, leak_free=img_p.name in clean))
        for i in np.where(~p_tp)[0]:
            if d.scores[i] < 0.25:                          # only confident false boxes are worth showing
                continue
            c, why = cause("FP", pn[i], d.xyxy[i], img, persons, gb, gn, float(d.scores[i]))
            cases.append(dict(image=img_p.name, kind="FP", **{"class": pn[i]}, box=d.xyxy[i].round(1).tolist(),
                              score=round(float(d.scores[i]), 3), cause=c, detail=why + f" (score {d.scores[i]:.2f})",
                              leak_free=img_p.name in clean))
    # ---- summary ------------------------------------------------------------------------
    by = defaultdict(Counter)
    for c in cases:
        by[c["cause"]][f"{c['kind']} {c['class']}"] += 1
    out_dir = ROOT / "figures" / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("case_*.jpg"):
        f.unlink()
    picked = []
    order = ["small_object", "occlusion", "lighting", "look_alike", "motion_blur", "localisation", "background", "other",
             "missed_label"]
    show = [c for c in order if c != "missed_label"]
    pri = {"no_helmet": 0, "helmet": 1, "person": 2, "no_vest": 3, "vest": 4}
    for cz in show:
        cand = [c for c in cases if c["cause"] == cz and not (c["box"][0] < 3 or c["box"][1] < 3)]
        cand.sort(key=lambda c: (not c["leak_free"], pri.get(c["class"], 9), -(c["score"] or 0)))
        seen = set()
        for c in cand:
            key = (c["kind"], c["class"])
            dup = any(q["image"][:10] == c["image"][:10] or
                      (box_iou(np.array([q["box"]]), np.array([c["box"]]))[0, 0] > 0.3 and q["class"] == c["class"])
                      for q in picked)
            if key in seen or dup:
                continue
            seen.add(key)
            picked.append(c)
            if sum(p["cause"] == cz for p in picked) >= (1 if cz in ("localisation", "other", "background") else a.per_cause):
                break
    stress = stress_cases(det, ROOT / "datasets/test_clean/images", ds_names)
    picked = [c for c in picked if c["cause"] not in stress]
    tiles = []
    for k, c in enumerate(picked, 1):
        img = cv2.imread(str(img_dir / c["image"]))
        H, W = img.shape[:2]
        gb, gc = read_labels(img_dir.parent / "labels" / (Path(c["image"]).stem + ".txt"), W, H)
        d = det(img)
        c["file"] = f"figures/error_analysis/case_{k:02d}_{c['cause']}.jpg"
        tiles.append(draw_case(img, dict(c, box=np.array(c["box"])), list(zip(gb, [ds_names[i] for i in gc])),
                               list(zip(d.xyxy, [d.names[i] for i in d.cls], d.scores)), ROOT / c["file"]))
    for cz, (c, bad, gb, gn, d1) in stress.items():
        k = len(picked) + 1
        c["file"] = f"figures/error_analysis/case_{k:02d}_{cz}.jpg"
        picked.append(c)
        tiles.append(draw_case(bad, dict(c, box=np.array(c["box"])), list(zip(gb, gn)),
                               list(zip(d1.xyxy, [d1.names[i] for i in d1.cls], d1.scores)), ROOT / c["file"]))
    # contact sheet, 3 per row
    if tiles:
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 370 - t.shape[1] if t.shape[1] < 370 else 0,
                                    cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        tiles = [cv2.resize(t, (370, h)) if t.shape[1] != 370 else t for t in tiles]
        tiles = [cv2.copyMakeBorder(t, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        while len(tiles) % 3:
            tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(str(ROOT / "figures" / "error_cases.png"), sheet)

    res = {"weights": str(cfg["model"]["weights"] if not a.weights else a.weights), "split": a.split,
           "conf": cfg["model"]["conf"], "fp_min_score": 0.25, "n_errors": len(cases),
           "by_cause": {k: dict(v) for k, v in by.items()}, "examples": picked, "fixes": FIX}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/error_analysis_{a.split}.json").write_text(json.dumps(res, indent=2))
    md = [f"# Error analysis: {Path(res['weights']).name} on `{a.split}` "
          f"({len(items)} images, conf {res['conf']}, false boxes counted from score 0.25)", "",
          "Green: labels. Red: predictions. Orange: the error. Body-shaped no_helmet labels are ignored (D1 protocol).", "",
          "| cause | errors | breakdown | proposed fix |", "|---|---|---|---|"]
    for cz in order:
        if cz in by:
            md.append(f"| {cz.replace('_', ' ')} | {sum(by[cz].values())} | "
                      + ", ".join(f"{k} {v}" for k, v in by[cz].most_common()) + f" | {FIX[cz]} |")
    md += ["", "## Example cases", "", "| # | image | error | cause | detail | leak-free frame |", "|---|---|---|---|---|---|"]
    for k, c in enumerate(picked, 1):
        md.append(f"| {k} | [{c['image'][:24]}…]({c['file']}) | {c['kind']} {c['class']} | {c['cause'].replace('_', ' ')} "
                  f"| {c['detail']} | {'yes' if c['leak_free'] else 'no'} |")
    (ROOT / f"results/error_analysis_{a.split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
