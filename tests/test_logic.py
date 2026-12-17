"""Model-free tests for association, tracking and violation logic.  Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import load_cfg  # noqa: E402
from ppemon.association import associate  # noqa: E402
from ppemon.detector import Detections  # noqa: E402
from ppemon.tracker import ByteTracker  # noqa: E402
from ppemon.violations import ViolationEngine  # noqa: E402

NAMES = ["helmet", "no_helmet", "no_vest", "person", "vest"]
CFG = load_cfg()


def dets(items):
    b = np.array([x[1] for x in items], np.float32).reshape(-1, 4)
    return Detections(b, np.array([x[2] for x in items], np.float32),
                      np.array([NAMES.index(x[0]) for x in items]), NAMES)


def test_overlapping_workers_each_get_own_helmet():
    # two people overlapping 50 %; A wears a helmet, B does not
    d = dets([("person", [100, 100, 200, 400], .9), ("person", [150, 110, 250, 410], .9),
              ("helmet", [125, 100, 175, 140], .8), ("no_helmet", [180, 112, 225, 150], .8),
              ("vest", [110, 170, 190, 280], .8), ("no_vest", [165, 180, 245, 290], .7)])
    out = associate(d, CFG["association"])
    assert out[0]["helmet"] is True and out[1]["helmet"] is False
    assert out[0]["vest"] is True and out[1]["vest"] is False


def test_helmet_not_shared_between_people():
    d = dets([("person", [100, 100, 200, 400], .9), ("person", [120, 100, 220, 400], .9),
              ("helmet", [140, 100, 180, 140], .8)])
    out = associate(d, CFG["association"])
    assert sum(o["helmet"] is True for o in out) == 1
    assert sum(o["helmet"] is None for o in out) == 1


def test_tall_no_helmet_filtered():
    d = dets([("person", [100, 100, 200, 400], .9), ("no_helmet", [130, 100, 170, 350], .8)])
    assert associate(d, CFG["association"])[0]["helmet"] is None


def test_tracker_keeps_id_through_occlusion():
    ByteTracker.reset_ids()
    tr = ByteTracker(frame_rate=25, **CFG["tracker"])
    ids = []
    for f in range(40):
        x = 100 + 3 * f
        score = 0.2 if 15 <= f < 20 else 0.9           # low-score (occluded) frames
        boxes = [[x, 100, x + 80, 300]] if not 20 <= f < 24 else []   # fully lost for 4 frames
        out = tr.update(np.array(boxes, float).reshape(-1, 4), np.array([score] * len(boxes)))
        ids += [t.id for t in out]
    assert set(ids) == {1}


def test_one_alert_per_event_after_3s():
    full = dict(CFG["violation"], zone=[[0, 0], [1, 0], [1, 1], [0, 1]])   # logic test: whole-frame zone
    eng = ViolationEngine(full, (1920, 1080))
    alerts = []
    fps = 25
    for f in range(fps * 10):
        flicker = f % 7 == 0                            # detector flickers to "helmet" 1 frame in 7
        w = [dict(track_id=1, box=np.array([500, 300, 600, 700]), helmet=flicker, vest=True)]
        alerts += eng.update(f / fps, w)
    assert len(alerts) == 1
    assert alerts[0]["violation"] == "no_helmet" and alerts[0]["t"] >= 3.0


def test_no_alert_outside_zone_or_short():
    cfg = dict(CFG["violation"], zone=[[0, 0], [0.2, 0], [0.2, 0.2], [0, 0.2]])
    eng = ViolationEngine(cfg, (1920, 1080))
    alerts = []
    for f in range(250):
        alerts += eng.update(f / 25, [dict(track_id=1, box=np.array([900, 300, 1000, 700]), helmet=False, vest=False)])
    eng2 = ViolationEngine(CFG["violation"], (1920, 1080))
    for f in range(50):                                 # 2 s only
        alerts += eng2.update(f / 25, [dict(track_id=2, box=np.array([900, 300, 1000, 700]), helmet=False, vest=True)])
    assert alerts == []
