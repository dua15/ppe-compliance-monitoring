"""Draw the danger-zone polygon on the first frame of a camera/video.

Left-click to add points, right-click to undo, Enter to save, Esc to cancel.
Writes the normalised polygon into a copy of the config (configs/<name>.yaml).

  python scripts/draw_zone.py --source videos/site.mp4 --name cam01 --zone-name scaffold_east
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import ROOT, load_cfg  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--name", default="site")
    ap.add_argument("--zone-name", default="zone_A")
    a = ap.parse_args()
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    ok, frame = cap.read()
    if not ok:
        sys.exit("cannot read source")
    h, w = frame.shape[:2]
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow("zone", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("zone", cb)
    while True:
        img = frame.copy()
        if pts:
            cv2.polylines(img, [np.array(pts)], len(pts) > 2, (0, 170, 255), 2)
            for p in pts:
                cv2.circle(img, p, 5, (0, 0, 255), -1)
        cv2.putText(img, "L-click add | R-click undo | Enter save | Esc cancel", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("zone", img)
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            sys.exit("cancelled")
        if k in (13, 10) and len(pts) >= 3:
            break
    cv2.destroyAllWindows()
    cfg = load_cfg()
    cfg["violation"]["zone"] = [[round(x / w, 4), round(y / h, 4)] for x, y in pts]
    cfg["violation"]["zone_name"] = a.zone_name
    out = ROOT / "configs" / f"{a.name}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("saved", out)
