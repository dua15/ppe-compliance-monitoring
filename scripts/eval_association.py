"""Compare the two PPE-to-person association methods (box slices vs pose keypoints).

There is no "which helmet belongs to whom" label, so the comparison uses what the
labels do say: every labelled helmet / no_helmet / vest / no_vest box sits on some
worker. Run on the ground-truth boxes (so detector errors don't mix in):

  coverage   share of labelled PPE boxes the method assigns to a person
             (an unassigned item is lost evidence: the worker gets no state)
  decided    share of people that get a helmet state / a vest state
  overlap    the same numbers on people whose box overlaps another person's (IoU > 0.1),
             the case the pose method is meant for
  agree      how often both methods give a person the same helmet and vest state
             (the cases they disagree on are drawn to figures/association_disagreements.png)

  python scripts/eval_association.py --data datasets/data.yaml --split test
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from ppemon import canon                                     # noqa: E402
from ppemon.association import _assign, associate            # noqa: E402
from ppemon.detector import Detections                       # noqa: E402
from ppemon.pose import PoseEstimator, _iou                  # noqa: E402

PPE = ["helmet", "no_helmet", "vest", "no_vest"]


def load_gt(img, lab, names):
    h, w = img.shape[:2]
    rows = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
    if not rows:
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int), names)
    a = np.array(rows, float)
    c, x, y, bw, bh = a.T
    xyxy = np.stack([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h], 1).astype(np.float32)
    return Detections(xyxy, np.ones(len(a), np.float32), c.astype(int), names)


def run(det, cfg, pose):
    people = associate(det, cfg, pose)
    # count assigned items: associate() calls _assign twice (helmet group, vest group)
    return people


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results/association_comparison")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    acfg = cfg["association"]
    d = yaml.safe_load((ROOT / a.data).read_text())
    names = [canon(n, cfg["model"].get("aliases", {})) for n in d["names"]]
    split_dir = (ROOT / a.data).parent / a.split
    pe = PoseEstimator(ROOT / acfg["pose_weights"], imgsz=acfg.get("pose_imgsz", 480))

    stats = {m: dict(items=0, assigned=0, people=0, helmet_decided=0, vest_decided=0,
                     ov_people=0, ov_helmet=0, ov_vest=0, ov_items_assigned=0) for m in ("box", "pose", "pose_head")}
    agree = dict(people=0, same=0, ov_people=0, ov_same=0, pose_used=0)
    ov_items = 0
    disagreements = []
    for img_p in sorted(split_dir.glob("images/*")):
        img = cv2.imread(str(img_p))
        det = load_gt(img, split_dir / "labels" / (img_p.stem + ".txt"), names)
        # gt rule from D1: body-shaped no_helmet labels are skipped (they never reach association either)
        persons, _ = det.of("person")
        if len(persons) == 0:
            continue
        piou = _iou(persons, persons)
        np.fill_diagonal(piou, 0)
        overl = piou.max(1) > 0.1
        n_items = sum(len(det.of(n)[0]) for n in PPE)
        pose = pe(img)
        res = {}
        for m, ps in (("box", None), ("pose", pose), ("pose_head", pose)):
            people = associate(det, dict(acfg, pose_torso=(m != "pose_head")), ps)
            # re-run the two _assign calls' bookkeeping by calling associate per group is internal;
            # instead count items assigned = people with a decided state per group (one item per person per group)
            h_dec = np.array([p["helmet"] is not None for p in people])
            v_dec = np.array([p["vest"] is not None for p in people])
            st = stats[m]
            st["items"] += n_items
            st["assigned"] += int(h_dec.sum() + v_dec.sum())
            st["people"] += len(people)
            st["helmet_decided"] += int(h_dec.sum())
            st["vest_decided"] += int(v_dec.sum())
            st["ov_people"] += int(overl.sum())
            st["ov_helmet"] += int(h_dec[overl].sum())
            st["ov_vest"] += int(v_dec[overl].sum())
            res[m] = people
        for i, (pb, pp) in enumerate(zip(res["box"], res["pose"])):
            same = pb["helmet"] == pp["helmet"] and pb["vest"] == pp["vest"]
            agree["people"] += 1
            agree["same"] += int(same)
            agree["pose_used"] += int(pp["pose"])
            if overl[i]:
                agree["ov_people"] += 1
                agree["ov_same"] += int(same)
            if not same:
                disagreements.append((img_p, i, persons[i], pb, pp, pose))

    out = {}
    for m, st in stats.items():
        out[m] = dict(ppe_items=st["items"], items_assigned=st["assigned"],
                      coverage=round(st["assigned"] / max(st["items"], 1), 3),
                      people=st["people"],
                      helmet_decided=round(st["helmet_decided"] / max(st["people"], 1), 3),
                      vest_decided=round(st["vest_decided"] / max(st["people"], 1), 3),
                      overlap_people=st["ov_people"],
                      overlap_helmet_decided=round(st["ov_helmet"] / max(st["ov_people"], 1), 3),
                      overlap_vest_decided=round(st["ov_vest"] / max(st["ov_people"], 1), 3))
    out["agreement"] = dict(people=agree["people"], same_state=round(agree["same"] / max(agree["people"], 1), 3),
                            overlap_people=agree["ov_people"],
                            overlap_same_state=round(agree["ov_same"] / max(agree["ov_people"], 1), 3),
                            people_with_pose_regions=round(agree["pose_used"] / max(agree["people"], 1), 3),
                            disagreements=len(disagreements))
    out["setup"] = dict(data=a.data, split=a.split, boxes="ground truth", pose_model=acfg["pose_weights"],
                        kp_conf=acfg.get("kp_conf"), pose_match_iou=acfg.get("pose_match_iou"))
    (ROOT / f"{a.out}.json").write_text(json.dumps(out, indent=2))
    md = ["| Method | PPE boxes assigned | Helmet state decided | Vest state decided | Overlapping people: helmet / vest decided |",
          "|---|---|---|---|---|"]
    for m, lab in (("box", "Box overlap (slices)"), ("pose", "Pose keypoints (head + torso)"),
                   ("pose_head", "Pose keypoints (head only)")):
        o = out[m]
        md.append(f"| {lab} | {o['items_assigned']}/{o['ppe_items']} ({o['coverage']:.1%}) | {o['helmet_decided']:.1%} | "
                  f"{o['vest_decided']:.1%} | {o['overlap_helmet_decided']:.1%} / {o['overlap_vest_decided']:.1%} "
                  f"(n={o['overlap_people']}) |")
    g = out["agreement"]
    md.append("")
    md.append(f"People: {g['people']} (overlapping another person: {g['overlap_people']}). "
              f"Pose regions used for {g['people_with_pose_regions']:.1%} of people. "
              f"Both methods give the same helmet and vest state for {g['same_state']:.1%} of people "
              f"({g['overlap_same_state']:.1%} of overlapping people); {g['disagreements']} disagreements.")
    (ROOT / f"{a.out}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # figure: up to 8 disagreements, box regions (orange) vs pose regions (blue)
    from ppemon.association import regions
    from ppemon.pose import pose_regions, draw_skeleton
    tiles = []
    sym = lambda v: "?" if v is None else ("Y" if v else "N")
    sys.path.insert(0, str(ROOT / "scripts"))
    from blur_figures import anonymise
    for img_p, i, pbox, pb, pp, pose in disagreements[:8]:
        img = cv2.imread(str(img_p))
        det = load_gt(img, split_dir / "labels" / (img_p.stem + ".txt"), names)
        persons, _ = det.of("person")
        hb, tb = regions(persons, acfg)
        hp, tp, _ = pose_regions(persons, hb, tb, pose, acfg)
        img = anonymise(img)                         # blur faces before drawing (privacy policy)
        for n, col in (("helmet", (0, 200, 0)), ("no_helmet", (0, 0, 255)), ("vest", (0, 200, 0)), ("no_vest", (0, 0, 255))):
            for b in det.of(n)[0]:
                cv2.rectangle(img, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), col, 1)
        draw_skeleton(img, pose[1])
        for r, col in ((hb[i], (48, 114, 244)), (tb[i], (48, 114, 244)), (hp[i], (224, 125, 37)), (tp[i], (224, 125, 37))):
            cv2.rectangle(img, tuple(int(v) for v in r[:2]), tuple(int(v) for v in r[2:]), col, 2)
        x1, y1, x2, y2 = pbox
        pw, ph = x2 - x1, y2 - y1
        cx1, cy1 = int(max(0, x1 - 0.6 * pw)), int(max(0, y1 - 0.3 * ph))
        cx2, cy2 = int(min(img.shape[1], x2 + 0.6 * pw)), int(min(img.shape[0], y2 + 0.2 * ph))
        crop = cv2.resize(img[cy1:cy2, cx1:cx2], (260, 300))
        bar = np.full((44, 260, 3), 255, np.uint8)
        cv2.putText(bar, f"box:  H {sym(pb['helmet'])}  V {sym(pb['vest'])}", (6, 17), 0, 0.5, (48, 114, 244), 1, cv2.LINE_AA)
        cv2.putText(bar, f"pose: H {sym(pp['helmet'])}  V {sym(pp['vest'])}", (6, 37), 0, 0.5, (224, 125, 37), 1, cv2.LINE_AA)
        tiles.append(np.vstack([crop, bar]))
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        cv2.imwrite(str(ROOT / "figures/association_disagreements.png"), grid)
        print("figure: figures/association_disagreements.png")
