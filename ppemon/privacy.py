"""Face anonymisation for every stored snapshot.

Two layers, so a face is blurred even when one layer misses it:
 1. Head region of every detected person (top `head_frac` of the box) -- works for
    side/back views and small far-away heads where face detectors fail.
 2. OpenCV Haar frontal-face cascade (ships with opencv, no download) -- catches
    faces of people the PPE detector missed (e.g. a passer-by).
Blurring is applied to the copy written to disk only; the live frame is untouched.
"""
import cv2
import numpy as np

_haar = None


def _cascade():
    """Haar cascade if this OpenCV build has it (OpenCV 5 moved it out of the main
    package). Returns None when unavailable; the head-region blur still runs."""
    global _haar
    if _haar is None:
        try:
            _haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        except AttributeError:
            _haar = False
    return _haar or None


def _blur(img, x1, y1, x2, y2, k):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    # pixelate then blur: irreversible and robust to small ROIs
    small = cv2.resize(roi, (max(1, (x2 - x1) // 8), max(1, (y2 - y1) // 8)), interpolation=cv2.INTER_LINEAR)
    roi = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    k = k | 1
    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def blur_faces(img, person_boxes, cfg):
    out = img.copy()
    k = cfg.get("blur_kernel", 51)
    for b in np.asarray(person_boxes).reshape(-1, 4):
        h = b[3] - b[1]
        pad = 0.1 * (b[2] - b[0])
        _blur(out, b[0] - pad, b[1] - 0.05 * h, b[2] + pad, b[1] + cfg.get("head_frac", 0.3) * h, k)
    if cfg.get("use_haar", True) and _cascade() is not None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for (x, y, w, h) in _cascade().detectMultiScale(gray, 1.1, 5, minSize=(16, 16)):
            _blur(out, x - 0.2 * w, y - 0.2 * h, x + 1.2 * w, y + 1.2 * h, k)
    return out
