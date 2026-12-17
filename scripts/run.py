"""Run the full pipeline on a video file or camera (the deployment entry point).

  python scripts/run.py --source videos/site.mp4 --out outputs/demo.mp4
  python scripts/run.py --source 0 --show            # webcam / USB camera
  python scripts/run.py --source rtsp://<camera-ip>/stream1 --show

Writes: annotated video (optional), alerts to outputs/alerts.db + blurred snapshots,
per-frame worker records to <out>.jsonl and run statistics to <out>.stats.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import load_cfg  # noqa: E402
from ppemon.pipeline import run_video  # noqa: E402
from ppemon.store import AlertStore  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--device", default=None, help="OpenVINO device: CPU or GPU")
    ap.add_argument("--out", default=None, help="annotated output video (.mp4)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-store", action="store_true", help="do not write alerts/snapshots")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--association", choices=["box", "pose"], default=None,
                    help="PPE-to-person method (default from config: box)")
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    if a.device:
        cfg["model"]["device"] = a.device
    if a.association:
        cfg["association"]["method"] = a.association
    src = int(a.source) if a.source.isdigit() else a.source
    s = cfg["storage"]
    if not a.no_store:
        st = AlertStore(s["db"], s["snapshot_dir"], s["retention_days"])
        n = st.purge()
        st.close()
        if n:
            print(f"retention: purged {n} alerts older than {s['retention_days']} days")
    stats, alerts, frames = run_video(cfg, src, a.weights, a.out, store=not a.no_store,
                                      max_frames=a.max_frames, show=a.show)
    base = Path(a.out).with_suffix("") if a.out else Path("outputs") / f"run_{Path(str(src)).stem}"
    base.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{base}.jsonl", "w") as f:
        for r in frames:
            f.write(json.dumps(r) + "\n")
    stats["weights"] = a.weights or cfg["model"]["weights"]
    Path(f"{base}.stats.json").write_text(json.dumps(dict(stats=stats, alerts=alerts), indent=2, default=str))
    print(json.dumps(stats, indent=2))
    for al in alerts:
        print("ALERT", {k: al[k] for k in ("t", "track_id", "violation", "zone", "duration")})
