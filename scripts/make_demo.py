"""Build the ~2-minute demo video (tracking IDs + alerts) from several site clips.

Each clip is scaled to 1080p (the site's CCTV resolution), run through the full
deployed pipeline with its own danger zone, then the annotated parts are joined into
outputs/demo_2min.mp4 (H.264, 30 fps) with a caption bar naming the camera and zone.
Alerts and blurred snapshots of every part go to outputs/alerts.db, so the dashboard
shows a multi-camera log. The site video's part is also saved as outputs/demo_site_d2.mp4.

  python scripts/make_demo.py                       # clips listed in CLIPS below
  python scripts/make_demo.py --clips-dir C:/path/to/clips
"""
import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import ROOT, load_cfg  # noqa: E402
from ppemon.pipeline import run_video  # noqa: E402
from ppemon.store import AlertStore  # noqa: E402

FULL = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
# (file, caption, zone polygon or None = configs/default.yaml zone, zone name)
CLIPS = [
    ("videos/site_video_project.mp4", "Site camera 1 - concrete pour", None, None),
    ("{d}/14428903_2560_1440_30fps.mp4", "Camera 2 - slab formwork (high mount)", FULL, "site_wide"),
    ("{d}/b7cba5ed-11e9-40fb-9b37-45dd41280583.mp4", "Camera 3 - crane lift, city site", FULL, "site_wide"),
    ("{d}/8964933-uhd_3840_2160_25fps.mp4", "Camera 4 - earthworks", FULL, "site_wide"),
    ("{d}/14117669-uhd_3840_2160_30fps.mp4", "Site camera 1 - concrete pour (longer take)", None, None),
]


def to_1080p(src, dst):
    c = cv2.VideoCapture(str(src))
    fps = c.get(cv2.CAP_PROP_FPS) or 25
    w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080))
    while True:
        ok, f = c.read()
        if not ok:
            break
        w.write(cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA))
    w.release()
    return fps


def caption(frame, text, zone_name):
    cv2.rectangle(frame, (0, frame.shape[0] - 56), (frame.shape[1], frame.shape[0]), (25, 25, 25), -1)
    cv2.putText(frame, f"{text}   |   danger zone: {zone_name}", (20, frame.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", default=str(Path.home() / "Downloads"))
    ap.add_argument("--out", default="outputs/demo_2min.mp4")
    a = ap.parse_args()
    base = load_cfg()
    parts = ROOT / "outputs" / "demo_parts"
    parts.mkdir(parents=True, exist_ok=True)
    s = base["storage"]
    for p in (ROOT / s["db"],):
        p.unlink(missing_ok=True)
    shutil.rmtree(ROOT / s["snapshot_dir"], ignore_errors=True)
    AlertStore(ROOT / s["db"], ROOT / s["snapshot_dir"], s["retention_days"]).close()

    done, summary = [], []
    for k, (f, cap_txt, zone, zname) in enumerate(CLIPS):
        src = Path(f.format(d=a.clips_dir))
        if not src.is_absolute():
            src = ROOT / src
        if not src.exists():
            print("skip (missing)", src)
            continue
        cfg = copy.deepcopy(base)
        if zone is not None:
            cfg["violation"]["zone"], cfg["violation"]["zone_name"] = zone, zname
        name = "site_video_project" if src.name == "site_video_project.mp4" else f"cam{k + 1}_{src.stem[:12]}"
        scaled = parts / f"{name}_1080p.mp4"
        c = cv2.VideoCapture(str(src))
        if (int(c.get(3)), int(c.get(4))) == (1920, 1080):
            scaled = src
        else:
            to_1080p(src, scaled)
        ann = parts / f"{name}_annotated.mp4"
        stats, alerts, frames = run_video(cfg, scaled, None, ann, store=True)
        (parts / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in frames) + "\n")
        (parts / f"{name}.stats.json").write_text(json.dumps(dict(stats=stats, alerts=alerts), indent=2, default=str))
        summary.append(dict(part=name, caption=cap_txt, zone=cfg["violation"]["zone_name"], frames=len(frames),
                            alerts=len(alerts), core_fps=stats.get("core_fps")))
        print(summary[-1])
        done.append((ann, cap_txt, cfg["violation"]["zone_name"]))
        if name == "site_video_project":
            shutil.copy2(ann, ROOT / "outputs" / "demo_site_d2.mp4")
            shutil.copy2(parts / f"{name}.jsonl", ROOT / "outputs" / "demo_site_d2.jsonl")
            shutil.copy2(parts / f"{name}.stats.json", ROOT / "outputs" / "demo_site_d2.stats.json")

    out = ROOT / a.out
    w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), 30, (1920, 1080))
    if not w.isOpened():
        w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080))
    total = 0
    for ann, cap_txt, zname in done:
        c = cv2.VideoCapture(str(ann))
        fps = c.get(cv2.CAP_PROP_FPS) or 30
        acc = 0.0
        while True:
            ok, fr = c.read()
            if not ok:
                break
            caption(fr, cap_txt, zname)
            acc += 30 / fps                     # resample 25 fps parts to 30 fps by repeating frames
            while acc >= 1:
                w.write(fr)
                acc -= 1
                total += 1
    w.release()
    (ROOT / "outputs" / "demo_2min.summary.json").write_text(json.dumps(dict(parts=summary, seconds=round(total / 30, 1)), indent=2))
    print(f"demo -> {out}  ({total / 30:.1f} s)")
