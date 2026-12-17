"""PPE-to-person association by box overlap.

Each person box is split into a head region (top `head_frac` of its height) and a
torso region (`torso_top`..`torso_bot`). A PPE box can belong to a person only if
at least `min_ioa` of the PPE box's area lies inside that person's region
(intersection-over-PPE-area, not IoU, because PPE boxes are much smaller than people).

Overlapping workers: when two people's regions both cover the same helmet, we do
NOT give the helmet to both. All (ppe, person) pairs above the gate are scored by
IoA + a small centre-alignment bonus and solved as a one-to-one assignment
(Hungarian algorithm), so each item goes to at most one person and each person
gets at most one helmet-type and one vest-type item. The centre bonus breaks ties
in favour of the person whose head/torso centre is horizontally closest, which is
what separates a worker standing in front of another.

Result per person: helmet in {True, False, None}, vest in {True, False, None}
(None = no evidence either way, e.g. head occluded).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def ioa(boxes_a, boxes_b):
    """Intersection over area of each box in A, against each box in B -> (len(A), len(B))."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), np.float32)
    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    iw = (np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])).clip(0)
    ih = (np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])).clip(0)
    area_a = ((boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])).clip(1e-6)
    return (iw * ih) / area_a[:, None]


def regions(persons, cfg):
    x1, y1, x2, y2 = persons.T
    h = y2 - y1
    head = np.stack([x1, y1, x2, y1 + cfg["head_frac"] * h], 1)
    torso = np.stack([x1, y1 + cfg["torso_top"] * h, x2, y1 + cfg["torso_bot"] * h], 1)
    return head, torso


def filter_tall_no_helmet(boxes, scores, cfg):
    """Deliverable 1 rule: drop no_helmet boxes that are body-shaped, not head-shaped."""
    if len(boxes) == 0:
        return boxes, scores
    bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    keep = ~((bh > cfg["tall_no_helmet_h"]) & (bh > cfg["tall_no_helmet_ratio"] * bw))
    return boxes[keep], scores[keep]


def _assign(items, item_scores, item_is_pos, region_boxes, min_ioa):
    """One-to-one assignment of PPE items to person regions. Returns per-person (bool|None, conf)."""
    n = len(region_boxes)
    state = [None] * n
    conf = np.zeros(n, np.float32)
    _assign.last_assigned = 0
    if len(items) == 0 or n == 0:
        return state, conf
    ov = ioa(items, region_boxes)                                     # (items, persons)
    icx = (items[:, 0] + items[:, 2]) / 2
    rcx = (region_boxes[:, 0] + region_boxes[:, 2]) / 2
    rw = (region_boxes[:, 2] - region_boxes[:, 0]).clip(1)
    centre = 1 - np.abs(icx[:, None] - rcx[None, :]) / rw[None, :]    # 1 = perfectly centred
    score = ov + 0.25 * centre.clip(0)
    score[ov < min_ioa] = -1
    rows, cols = linear_sum_assignment(-score)
    for r, c in zip(rows, cols):
        if score[r, c] > 0:
            state[c] = bool(item_is_pos[r])
            conf[c] = item_scores[r]
    _assign.last_assigned = int(sum(score[r, c] > 0 for r, c in zip(rows, cols)))   # for eval_association.py
    return state, conf


def associate(det, cfg, pose=None):
    """Return list of dicts: {box, score, helmet, helmet_conf, vest, vest_conf, pose} for each person.

    pose: optional (boxes, keypoints) from ppemon.pose.PoseEstimator. When given, head and
    torso regions come from the keypoints (second method, see pose.py); else box slices.
    """
    persons, pscores = det.of("person")
    if len(persons) == 0:
        return []
    head, torso = regions(persons, cfg)
    used = np.zeros(len(persons), bool)
    if pose is not None:
        from .pose import pose_regions
        head, torso, used = pose_regions(persons, head, torso, pose, cfg)

    hb, hs = det.of("helmet")
    nb, ns = filter_tall_no_helmet(*det.of("no_helmet"), cfg)
    vb, vs = det.of("vest")
    xb, xs = det.of("no_vest")

    helmet, hconf = _assign(np.concatenate([hb, nb]), np.concatenate([hs, ns]),
                            np.r_[np.ones(len(hb)), np.zeros(len(nb))], head, cfg["min_ioa"])
    vest, vconf = _assign(np.concatenate([vb, xb]), np.concatenate([vs, xs]),
                          np.r_[np.ones(len(vb)), np.zeros(len(xb))], torso, cfg["min_ioa"])
    return [dict(box=persons[i], score=float(pscores[i]), helmet=helmet[i], helmet_conf=float(hconf[i]),
                 vest=vest[i], vest_conf=float(vconf[i]), pose=bool(used[i])) for i in range(len(persons))]
