"""Convert the SVG plots Ultralytics writes (confusion matrix, PR/P/R/F1 curves, training
curves) to PNG for the report, using headless Microsoft Edge (already on Windows).

  python scripts/svg_to_png.py runs/val_test figures/test
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]
SCALE = 2  # 2x pixels for sharp figures


def convert(svg, png, edge):
    head = svg.read_text(encoding="utf-8", errors="ignore")[:2000]
    vb = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', head)
    w, h = (float(vb.group(1)), float(vb.group(2))) if vb else (864, 648)
    W, H = int(w * SCALE), int(h * SCALE)
    with tempfile.TemporaryDirectory() as td:
        html = Path(td) / "page.html"
        html.write_text(f'<html><body style="margin:0;background:#fff">'
                        f'<img src="{svg.resolve().as_uri()}" style="width:{W}px;height:{H}px;display:block"></body></html>')
        subprocess.run([edge, "--headless", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={td}/prof",
                        f"--window-size={W},{H}", f"--screenshot={png.resolve()}", html.resolve().as_uri()],
                       check=True, capture_output=True, timeout=60)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    edge = next(e for e in EDGE if Path(e).exists())
    for svg in sorted(src.glob("*.svg")):
        convert(svg, dst / (svg.stem + ".png"), edge)
        print("png ", dst / (svg.stem + ".png"))
    for jpg in sorted(src.glob("*pred.jpg")) + sorted(src.glob("*labels.jpg")):
        shutil.copy2(jpg, dst / jpg.name)
        print("copy", dst / jpg.name)
