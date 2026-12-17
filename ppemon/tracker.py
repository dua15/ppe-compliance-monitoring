"""ByteTrack (Zhang et al., ECCV 2022), self-contained numpy implementation.

Why ByteTrack: it needs no re-ID network (DeepSORT does), so it adds well under
1 ms per frame on CPU, and its second association pass with LOW-score boxes keeps
tracks alive through partial occlusion -- exactly when PPE workers overlap.

State per track: constant-velocity Kalman filter on (cx, cy, aspect, h).
Each update() takes person boxes + scores and returns active tracks.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


class KalmanXYAH:
    def __init__(self):
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)
        self.wp, self.wv = 1 / 20, 1 / 160

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.wp * h, 2 * self.wp * h, 1e-2, 2 * self.wp * h,
               10 * self.wv * h, 10 * self.wv * h, 1e-5, 10 * self.wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        q = np.diag(np.square([self.wp * h, self.wp * h, 1e-2, self.wp * h,
                               self.wv * h, self.wv * h, 1e-5, self.wv * h]))
        return self.F @ mean, self.F @ cov @ self.F.T + q

    def update(self, mean, cov, z):
        h = mean[3]
        r = np.diag(np.square([self.wp * h, self.wp * h, 1e-1, self.wp * h]))
        s = self.H @ cov @ self.H.T + r
        k = cov @ self.H.T @ np.linalg.inv(s)
        return mean + k @ (z - self.H @ mean), (np.eye(8) - k @ self.H) @ cov


def xyxy2xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah2xyxy(m):
    cx, cy, a, h = m[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]
    iw = (np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])).clip(0)
    ih = (np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])).clip(0)
    inter = iw * ih
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def match(cost, thresh):
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    r, c = linear_sum_assignment(cost)
    pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] <= thresh]
    mr = {i for i, _ in pairs}
    mc = {j for _, j in pairs}
    return pairs, [i for i in range(cost.shape[0]) if i not in mr], [j for j in range(cost.shape[1]) if j not in mc]


class Track:
    _next_id = 1

    def __init__(self, box, score, kf, frame):
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy2xyah(box))
        self.score = score
        self.id = None
        self.start_frame = self.last_frame = frame
        self.hits = 1
        self.state = "new"          # new -> tracked -> lost -> removed
        self.det_index = None       # index into the current frame's detections

    def activate(self):
        self.id = Track._next_id
        Track._next_id += 1

    def predict(self):
        if self.state != "tracked":
            self.mean[7] = 0
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)

    def update(self, box, score, frame, det_index):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy2xyah(box))
        self.score, self.last_frame, self.det_index = score, frame, det_index
        self.hits += 1
        self.state = "tracked"

    @property
    def box(self):
        return xyah2xyxy(self.mean)


class ByteTracker:
    def __init__(self, track_high_thresh=0.45, track_low_thresh=0.1, new_track_thresh=0.5,
                 match_thresh=0.8, track_buffer=30, frame_rate=25):
        self.hi, self.lo, self.new = track_high_thresh, track_low_thresh, new_track_thresh
        self.match_thresh = match_thresh
        self.max_lost = int(frame_rate / 30.0 * track_buffer) or 1
        self.kf = KalmanXYAH()
        self.tracked, self.lost = [], []
        self.frame = 0

    @staticmethod
    def reset_ids():
        Track._next_id = 1

    def update(self, boxes, scores):
        """boxes (N,4) xyxy, scores (N,). Returns list of active Track (with .id, .box, .det_index)."""
        self.frame += 1
        boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
        idx_all = np.arange(len(scores))
        hi_m = scores >= self.hi
        lo_m = (scores >= self.lo) & ~hi_m
        for t in self.tracked + self.lost:
            t.det_index = None
            t.predict()

        confirmed = [t for t in self.tracked if t.state == "tracked"]
        unconfirmed = [t for t in self.tracked if t.state == "new"]
        pool = confirmed + self.lost

        # 1st association: high-score detections vs confirmed + lost tracks
        hb, hs, hi_idx = boxes[hi_m], scores[hi_m], idx_all[hi_m]
        cost = 1 - iou_matrix([t.box for t in pool], hb)
        pairs, u_trk, u_det = match(cost, self.match_thresh)
        for i, j in pairs:
            pool[i].update(hb[j], hs[j], self.frame, int(hi_idx[j]))

        # 2nd association: remaining tracked tracks vs LOW-score detections (occluded people)
        rem = [pool[i] for i in u_trk if pool[i].state == "tracked"]
        lb, ls, lo_idx = boxes[lo_m], scores[lo_m], idx_all[lo_m]
        pairs2, u_trk2, _ = match(1 - iou_matrix([t.box for t in rem], lb), 0.5)
        for i, j in pairs2:
            rem[i].update(lb[j], ls[j], self.frame, int(lo_idx[j]))
        for i in u_trk2:
            rem[i].state = "lost"

        # unconfirmed tracks vs leftover high detections
        left_b, left_s, left_idx = hb[u_det], hs[u_det], hi_idx[u_det]
        pairs3, u_unc, u_det3 = match(1 - iou_matrix([t.box for t in unconfirmed], left_b), 0.7)
        for i, j in pairs3:
            unconfirmed[i].update(left_b[j], left_s[j], self.frame, int(left_idx[j]))
            unconfirmed[i].activate()
        for i in u_unc:
            unconfirmed[i].state = "removed"

        # new tracks
        new_tracks = []
        for j in u_det3:
            if left_s[j] >= self.new:
                t = Track(left_b[j], left_s[j], self.kf, self.frame)
                t.det_index = int(left_idx[j])
                if self.frame == 1:
                    t.state = "tracked"
                    t.activate()
                new_tracks.append(t)

        everyone = confirmed + self.lost + unconfirmed + new_tracks
        for t in everyone:
            if t.state == "lost" and self.frame - t.last_frame > self.max_lost:
                t.state = "removed"
        self.tracked = [t for t in everyone if t.state in ("tracked", "new")]
        self.lost = [t for t in everyone if t.state == "lost"]
        return [t for t in self.tracked if t.state == "tracked" and t.id is not None and t.last_frame == self.frame]
