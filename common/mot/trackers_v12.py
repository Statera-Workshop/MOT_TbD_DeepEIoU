"""
MOT v1.2 (2026-12-09): trackers added after v1.0, re-implemented after the official code, official defaults.
Importing this module registers them in common.mot.trackers.TRACKERS / SCORE_KW (tools/mot/run_tracker.py imports it).

Same [Unified] rules as trackers.py: per-class instances (PerClass), 30 fps frame counts scaled to the sequence
frame rate, no output box filtering, online only (the causality check of run_tracker.py --causal applies).

Each port is checked against the official tracker class on random detection streams (tools/mot/check_port.py):
identical ids and boxes frame by frame.

Sources:
  Deep-EIoU   hsiangwei0903/Deep-EIoU  Deep-EIoU/tracker/Deep_EIoU.py, matching.py; defaults from tools/sport_track.py:
              high 0.6, low 0.1, new track 0.7, track_buffer 60, match 0.8, proximity 0.5, appearance 0.25, ReID on.
              Expansion IoU on the last observed box (no motion model in matching): 2 iterations with expansion
              0.7 / 0.8 for high-score detections, 0.5 for low-score detections and unconfirmed tracks.
              Kept as in the official code: the Kalman filter is initiated and updated only on re-activation, never
              predicted; it is used only by the duplicate-removal step. The output box is the last observation.
  BoostTrack  vukasin-stanojevic/BoostTrack  tracker/boost_track.py, assoc.py, kalmanfilter.py, ecc.py,
              default_settings.py (generic values, not the MOT17/MOT20 overrides): det_thresh 0.5, iou 0.3,
              min_hits 3, max_age 30 (GeneralSettings.max_age for a sequence outside its MOT table), lambda iou / mhd / shape 0.5 / 0.25 / 0.25, DLO boost
              coef 0.6, DUO boost on, ReID on, ECC camera motion (Euclidean, width 350, eps 1e-4, 100 iterations).
              BoostTrack = the three BoostTrack++ options off (plain IoU for the DLO boost).
  BoostTrack++ same code with use_rich_s, use_sb, use_vt on (the repository default).
              Deviations: a cv2.findTransformECC failure (no convergence) gives the identity transform instead of
              stopping the run. [Unified] ReID features exist only for detections with score >= 0.1 (dump_reid.py);
              the official code embeds every detection it keeps. A boosted detection without a feature (zero vector)
              has zero appearance similarity, and a track started from one gets its embedding from its first
              detection that has a feature.
  Deep OC-SORT GerardMaggiolino/Deep-OC-SORT  trackers/integrated_ocsort_embedding (ocsort.py, association.py,
              kalmanfilter.py KalmanFilterNew) with main.py defaults: det_thresh 0.6, iou 0.3, min_hits 3, delta_t 3,
              inertia 0.2, embedding weight 0.75 with adaptive weighting (aw_param 0.5), embedding EMA alpha 0.95,
              new Kalman filter (x, y, w, h with size-proportional noise) with OC-SORT re-update (ORU) and OCR.
              [Unified] max_age 30 -> 10 at 10 fps (as OC-SORT in trackers.py). Deviations: one global ReID
              embedding per detection (the official --grid_off path; the default splits each crop into a 3-patch
              grid of its own ReID model); camera motion = sparseOptFlow (the official default "file" reads
              precomputed MOT17/DanceTrack motion, which are BoT-SORT GMC files).
  SparseTrack hustvl/SparseTrack  tracker/sparse_tracker.py, matching.py, kalman_filter.py; mot17_track_cfg.py:
              track_thresh 0.6, new track 0.65 (track_thresh + 0.05, the non-"_half" annotation case), track_buffer
              30, match 0.75 (score fused), low-score match 0.3 (not fused), unconfirmed 0.8, depth levels 1 (high)
              and 3 (low), pseudo-depth = 2000 - bottom y; BoT-SORT xywh Kalman filter, IoU with the +1 convention,
              no duplicate removal (as the official update). Deviation: the official camera motion is a compiled
              OpenCV videostab KeypointBasedMotionEstimator (GFTT + pyramidal LK + similarity RANSAC on the frame
              downscaled by 4), which has no Python binding; GMCVideostab rebuilds the same pipeline with
              cv2.estimateAffinePartial2D (similarity, RANSAC), so the warps are close but not bit-identical.
  StrongSORT  dyhBUPT/StrongSORT  deep_sort/ (tracker, track, kalman_filter, linear_assignment, nn_matching,
              iou_matching), opts.py, deep_sort_app.py with the paper setting --BoT --ECC --NSA --EMA --MC --woC:
              min confidence 0.6, cosine gate 0.45 (0.4 BoT + 0.05 MC), EMA 0.9 (nn_budget 1), cost 0.98 appearance +
              0.02 Mahalanobis, chi2 gate 9.4877, no matching cascade, IoU 0.7 for tentative / just-missed tracks,
              n_init 3, NSA Kalman (measurement noise x (1 - confidence)), output confirmed tracks with
              time_since_update <= 1 (Kalman box). ECC as others/ecc.py (Euclidean, scale 0.1, eps 1e-5, 100 iterations,
              previous -> current frame), used when ||I - M|| < 100. [Unified] max_age 30 -> 10 at 10 fps.
              Deviations: frames in sorted order (others/ecc.py lists them unsorted); ECC failure -> identity;
              scipy Hungarian for sklearn's removed linear_assignment (same optimum).
"""

from copy import deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment

from common.mot import trackers as T
from common.mot.core import KalmanXYWH, assign, iou_plus1, xywh_to_xyxy, xyxy_to_xywh
from common.mot.trackers import LOST, REMOVED, TRACKED, _joint, _out, _sub


# Lost-track bookkeeping (Deep-EIoU, SparseTrack), as their official update(): lost = sub(lost, removed) uses the
# removed list from before this frame, so a track removed in this frame stays in the lost list (state Removed) for
# one more frame and can still be matched there; removed ids are kept for the whole sequence.

# ====================================================================== Deep-EIoU
def _expand(b, e):
    """matching.expand: each side grows by (2*w*e + w)//2 (floor division on floats, as the official code)."""
    w, h = b[2] - b[0], b[3] - b[1]
    ew, eh = 2 * w * e + w, 2 * h * e + h
    return [b[0] - ew // 2, b[1] - eh // 2, b[2] + ew // 2, b[3] + eh // 2]


def _eiou_dist(a, b, e):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    return 1.0 - iou_plus1([_expand(t.last, e) for t in a], [_expand(t.last, e) for t in b])


class _ETrack:
    def __init__(self, det, feat=None):
        self.last, self.score = det[:4].astype(np.float64), float(det[4])
        self.mean = self.cov = None
        self.state, self.is_activated = TRACKED, False
        self.id = self.frame_id = self.start_frame = self.tracklet_len = 0
        self.smooth_feat = self.curr_feat = None
        if feat is not None:
            self.update_features(feat)

    def update_features(self, f):
        f = f / np.linalg.norm(f)
        self.curr_feat = f
        self.smooth_feat = f if self.smooth_feat is None else 0.9 * self.smooth_feat + 0.1 * f
        self.smooth_feat = self.smooth_feat / np.linalg.norm(self.smooth_feat)

    def kf_box(self):
        """official STrack.tlbr (Kalman mean, or the detection before activation)."""
        return self.last.copy() if self.mean is None else xywh_to_xyxy(self.mean[:4])

    def activate(self, kf, frame_id, tid):
        self.id, self.kf = tid, kf
        self.mean, self.cov = kf.initiate(xyxy_to_xywh(self.last))
        self.tracklet_len, self.state = 0, TRACKED
        self.is_activated = frame_id == 1
        self.frame_id = self.start_frame = frame_id

    def update(self, det, frame_id):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.last = det.last.copy()
        if det.curr_feat is not None:
            self.update_features(det.curr_feat)
        self.state, self.is_activated, self.score = TRACKED, True, det.score

    def re_activate(self, det, frame_id):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_xywh(det.last))
        self.last = det.last.copy()
        if det.curr_feat is not None:
            self.update_features(det.curr_feat)
        self.tracklet_len, self.state, self.is_activated = 0, TRACKED, True
        self.frame_id, self.score = frame_id, det.score


class DeepEIoU:
    needs_feats = True

    def __init__(self, frame_rate=10, track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7,
                 track_buffer=60, match_thresh=0.8, proximity_thresh=0.5, appearance_thresh=0.25):
        self.high, self.low, self.new_thr = track_high_thresh, track_low_thresh, new_track_thresh
        self.match_thresh, self.prox, self.app = match_thresh, proximity_thresh, appearance_thresh
        self.max_time_lost = int(frame_rate / 30.0 * track_buffer)
        self.kf = KalmanXYWH()
        self.tracked, self.lost, self.removed, self.frame_id, self.next_id = [], [], [], 0, 0

    def _dist(self, tracks, dets, e):
        d = _eiou_dist(tracks, dets, e)
        if not d.size:
            return d
        mask = d > self.prox
        emb = T._emb_dist(tracks, dets) / 2.0
        emb[emb > self.app] = 1.0
        emb[mask] = 1.0
        return np.minimum(d, emb)

    def update(self, dets, feats=None):
        self.frame_id += 1
        dets = dets.reshape(-1, 6)
        keep = dets[:, 4] > self.low
        dets, feats = dets[keep], feats[keep]
        hi = dets[:, 4] > self.high
        detections = [_ETrack(d, f) for d, f in zip(dets[hi], feats[hi])]
        sec = dets[:, 4] < self.high                       # (> low already)
        second = [_ETrack(d, f) for d, f in zip(dets[sec], feats[sec])]
        activated, refind, lost, removed = [], [], [], []
        unconfirmed = [t for t in self.tracked if not t.is_activated]
        tracked = [t for t in self.tracked if t.is_activated]

        pool = _joint(tracked, self.lost)
        for it in range(2):
            m, u_track, u_det = assign(self._dist(pool, detections, 0.7 + 0.1 * it), self.match_thresh)
            for i, j in m:
                t = pool[i]
                if t.state == TRACKED:
                    t.update(detections[j], self.frame_id)
                    activated.append(t)
                else:
                    t.re_activate(detections[j], self.frame_id)
                    refind.append(t)
            pool = [pool[i] for i in u_track if pool[i].state == TRACKED]
            detections = [detections[j] for j in u_det]

        m, u_track, _ = assign(_eiou_dist(pool, second, 0.5), 0.5)
        for i, j in m:
            t = pool[i]
            if t.state == TRACKED:
                t.update(second[j], self.frame_id)
                activated.append(t)
            else:
                t.re_activate(second[j], self.frame_id)
                refind.append(t)
        for i in u_track:
            t = pool[i]
            if t.state != LOST:
                t.state = LOST
                lost.append(t)

        m, u_unconf, u_det = assign(self._dist(unconfirmed, detections, 0.5), 0.7)
        for i, j in m:
            unconfirmed[i].update(detections[j], self.frame_id)
            activated.append(unconfirmed[i])
        for i in u_unconf:
            unconfirmed[i].state = REMOVED
            removed.append(unconfirmed[i])
        for j in u_det:
            t = detections[j]
            if t.score < self.new_thr:
                continue
            self.next_id += 1
            t.activate(self.kf, self.frame_id, self.next_id)
            activated.append(t)

        for t in self.lost:
            if self.frame_id - t.frame_id > self.max_time_lost:
                t.state = REMOVED
                removed.append(t)
        self.tracked = [t for t in self.tracked if t.state == TRACKED]
        self.tracked = _joint(_joint(self.tracked, activated), refind)
        self.lost = _sub(self.lost, self.tracked)
        self.lost.extend(lost)
        self.lost = _sub(self.lost, self.removed)                # official: the list before this frame's removals,
        self.removed.extend(removed)                             # so a track removed now stays in lost one frame more
        self.tracked, self.lost = self._remove_duplicates(self.tracked, self.lost)
        return _out([[*t.last, t.id, -1, t.score] for t in self.tracked])

    @staticmethod
    def _remove_duplicates(a, b):
        """official remove_duplicate_stracks: IoU (bbox_ious, +1 convention) of STrack.tlbr (Kalman box)."""
        if not len(a) or not len(b):
            return a, b
        d = 1.0 - iou_plus1([t.kf_box() for t in a], [t.kf_box() for t in b])
        dup_a, dup_b = set(), set()
        for p, q in zip(*np.where(d < 0.15)):
            ta, tb = a[p].frame_id - a[p].start_frame, b[q].frame_id - b[q].start_frame
            (dup_b.add(q) if ta > tb else dup_a.add(p))
        return [t for i, t in enumerate(a) if i not in dup_a], [t for i, t in enumerate(b) if i not in dup_b]


# ====================================================================== BoostTrack / BoostTrack++
class GMCECC:
    """BoostTrack tracker/ecc.py ECC(scale=350): Euclidean ECC between the previous and the current frame on gray
    images resized to width 350, translation rescaled. Returns a 3x3 transform (identity on the first frame)."""

    def __init__(self, scale=350, eps=1e-4, max_iter=100):
        import cv2
        self.cv2, self.scale, self.eps, self.max_iter, self.prev = cv2, scale, eps, max_iter, None

    def apply(self, bgr):
        cv2 = self.cv2
        if self.prev is None:
            self.prev = bgr.copy()
            return np.eye(3)
        src = cv2.cvtColor(self.prev, cv2.COLOR_BGR2GRAY) if self.prev.ndim == 3 else self.prev
        dst = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        sc = self.scale / src.shape[1]
        src_r = cv2.resize(src, (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        dst_r = cv2.resize(dst, (0, 0), fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        W = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, self.max_iter, self.eps)
        try:
            _, W = cv2.findTransformECC(src_r, dst_r, W, cv2.MOTION_EUCLIDEAN, crit, None, 1)
            W[0, 2] /= sc
            W[1, 2] /= sc
        except cv2.error:
            W = np.eye(2, 3, dtype=np.float32)
        self.prev = bgr.copy()
        return np.vstack((W, [[0, 0, 1]])).astype(float)


def _unit_rows(f):
    """rows scaled to unit length; zero rows (no ReID feature) stay zero."""
    n = np.linalg.norm(f, axis=1, keepdims=True)
    return np.where(n > 0, f / np.where(n > 0, n, 1.0), 0.0)


def _bt_z(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2.0, b[1] + h / 2.0, h, w / float(h + 1e-6)])


def _bt_box(x):
    h, r = x[2], x[3]
    w = 0 if r <= 0 else r * h
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0])


class _BTKalman:
    """BoostTrack kalmanfilter.py with ConstantNoise: state x, y, h, r + velocities; P0 = 10 I (velocities 1e4),
    Q = I (velocities 0.01), R = diag(1, 1, 10, 0.01); Cholesky update."""
    F = np.eye(8) + np.eye(8, k=4)
    H = np.eye(4, 8)
    Q = np.diag([1.0, 1, 1, 1, 0.01, 0.01, 0.01, 0.01])
    R = np.diag([1.0, 1, 10, 0.01])

    def __init__(self, z):
        import scipy.linalg
        self.sl = scipy.linalg
        self.x = np.r_[z, np.zeros(4)]
        self.P = np.eye(8)
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0

    def predict(self):
        self.x = self.F @ self.x
        self.P = np.linalg.multi_dot((self.F, self.P, self.F.T)) + self.Q

    def update(self, z):
        S = np.linalg.multi_dot((self.H, self.P, self.H.T)) + self.R
        c = self.sl.cho_factor(S, lower=True, check_finite=False)
        K = self.sl.cho_solve(c, np.dot(self.P, self.H.T).T, check_finite=False).T
        self.x = self.x + np.dot(z - self.H @ self.x, K.T)
        self.P = self.P - np.linalg.multi_dot((K, S, K.T))


class _BTTrack:
    def __init__(self, box, emb, tid):
        self.kf, self.emb, self.id = _BTKalman(_bt_z(box)), emb, tid
        self.time_since_update = self.hit_streak = self.age = 0

    def conf(self, coef=0.9):
        return coef ** (7 - self.age) if self.age < 7 else coef ** (self.time_since_update - 1)

    def box(self):
        return _bt_box(self.kf.x)

    def predict(self):
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

    def camera_update(self, M):
        x1, y1, x2, y2 = self.box()
        x1_, y1_, _ = M @ np.array([x1, y1, 1])
        x2_, y2_, _ = M @ np.array([x2, y2, 1])
        w, h = x2_ - x1_, y2_ - y1_
        self.kf.x[:4] = [x1_ + w / 2, y1_ + h / 2, h, w / h]


def _bt_iou(a, b):
    """assoc.iou_batch (SORT): no +1, no guard against zero area."""
    a, b = a[:, None], b[None]
    w = np.maximum(0.0, np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]))
    h = np.maximum(0.0, np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]))
    wh = w * h
    return wh / ((a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - wh)


def _bt_soft_biou(a, b):
    """assoc.soft_biou_batch (BoostTrack++): boxes buffered by (1 - track confidence) * k, k1 0.25 det, k2 0.5 trk."""
    a, b = a[:, None], b[None]
    c = 1 - b[..., 4]
    aw, ah, bw, bh = a[..., 2] - a[..., 0], a[..., 3] - a[..., 1], b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]
    a1x, a1y, a2x, a2y = a[..., 0] - aw * c * 0.25, a[..., 1] - ah * c * 0.25, a[..., 2] + aw * c * 0.25, a[..., 3] + ah * c * 0.25
    b1x, b1y, b2x, b2y = b[..., 0] - bw * c * 0.5, b[..., 1] - bh * c * 0.5, b[..., 2] + bw * c * 0.5, b[..., 3] + bh * c * 0.5
    w = np.maximum(0.0, np.minimum(a2x, b2x) - np.maximum(a1x, b1x))
    h = np.maximum(0.0, np.minimum(a2y, b2y) - np.maximum(a1y, b1y))
    wh = w * h
    return wh / ((a2x - a1x) * (a2y - a1y) + (b2x - b1x) * (b2y - b1y) - wh)


def _bt_shape(d, t):
    """assoc.shape_similarity_v1 (s_sim_corr False: the height term is divided by max width, as the official)."""
    if d.size == 0 or t.size == 0:
        return np.zeros((0, 0))
    dw, dh = (d[:, 2] - d[:, 0])[:, None], (d[:, 3] - d[:, 1])[:, None]
    tw, th = (t[:, 2] - t[:, 0])[None], (t[:, 3] - t[:, 1])[None]
    return np.exp(-(np.abs(dw - tw) / np.maximum(dw, tw) + np.abs(dh - th) / np.maximum(dw, tw)))


def _bt_mhd_sim(m, temp=1.0):
    lim = 13.2767
    m = m.copy()
    mask = m > lim
    m[mask] = lim
    m = lim - m
    e = np.exp(m / temp)
    m = e / e.sum(0).reshape((1, -1))
    return np.where(mask, 0, m)


def _bt_match(cost, thr):
    """assoc.match: unique pairs above thr directly, otherwise a full assignment maximising cost (lapjv)."""
    if cost.size == 0:
        return np.empty((0, 2), int)
    a = (cost > thr).astype(np.int32)
    if a.sum(1).max() == 1 and a.sum(0).max() == 1:
        return np.stack(np.where(a), axis=1)
    r, c = linear_sum_assignment(-cost)
    return np.stack([r, c], 1).astype(int)


class BoostTrack:
    needs_feats = needs_gmc = True
    gmc_kind = "ecc"
    rich_s = soft_boost = varying_th = False

    def __init__(self, frame_rate=10, det_thresh=0.5, iou_threshold=0.3, min_hits=3, lambda_iou=0.5,
                 lambda_mhd=0.25, lambda_shape=0.25, dlo_boost_coef=0.6):
        self.det_thresh, self.iou_thr, self.min_hits = det_thresh, iou_threshold, min_hits
        self.max_age = 30
        self.l_iou, self.l_mhd, self.l_shape, self.dlo_coef = lambda_iou, lambda_mhd, lambda_shape, dlo_boost_coef
        self.trackers, self.frame_count, self.next_id = [], 0, 0

    def _trk_array(self, conf=True):
        return np.array([[*t.box(), t.conf() if conf else 0] for t in self.trackers]).reshape(-1, 5)

    def _mh(self, dets):
        if not self.trackers:
            return np.zeros((0, 0))
        z = np.array([_bt_z(d) for d in dets]).reshape(-1, 4)
        x = np.array([t.kf.x[:4] for t in self.trackers])
        si = np.array([np.reciprocal(np.diag(t.kf.P[:4, :4])) for t in self.trackers])
        return ((z[:, None] - x[None]) ** 2 * si[None]).sum(2)

    def _duo(self, d):
        m = self._mh(d)
        if m.size > 0 and self.frame_count > 1:
            mask = (m.min(1) > 13.2767) & (d[:, 4] < self.det_thresh)
            bd, bargs = d[mask], np.argwhere(mask).reshape(-1)
            if len(bd) > 0:
                bdiou = _bt_iou(bd, bd) - np.eye(len(bd))
                bmax = bdiou.max(1)
                remaining = bargs[bmax <= 0.3]
                args = np.argwhere(bmax > 0.3).reshape(-1)
                for i in range(len(args)):
                    bi = args[i]
                    tmp = np.argwhere(bdiou[bi] > 0.3).reshape(-1)
                    at = np.append(np.intersect1d(bargs[args], bargs[tmp]), bargs[bi])
                    if d[bargs[bi], 4] == np.max(d[at, 4]):
                        remaining = np.array(remaining.tolist() + [bargs[bi]])
                mask = np.zeros_like(d[:, 4], dtype=np.bool_)
                mask[remaining] = True
            d[:, 4] = np.where(mask, self.det_thresh + 1e-4, d[:, 4])
        return d

    def _dlo(self, d):
        if not self.trackers or not len(d):
            return d
        trk = np.array([[*t.box(), 0, t.time_since_update - 1] for t in self.trackers])
        if self.rich_s:
            S = (_bt_mhd_sim(self._mh(d), 1) + _bt_shape(d, trk) + _bt_soft_biou(d, self._trk_array())) / 3
        else:
            S = _bt_iou(d, self._trk_array())
        if not self.soft_boost and not self.varying_th:
            d[:, 4] = np.maximum(d[:, 4], S.max(1) * self.dlo_coef)
        else:
            if self.soft_boost:
                d[:, 4] = np.maximum(d[:, 4], 0.65 * d[:, 4] + 0.35 * S.max(1) ** 1.5)
            if self.varying_th:
                tmp = (S > np.maximum(0.95 - trk[:, 5] * (0.15 / 20), 0.8)).max(1)
                sc = d[:, 4].copy()
                sc[tmp] = np.maximum(sc[tmp], self.det_thresh + 1e-5)
                d[:, 4] = sc
        return d

    def update(self, dets, feats=None, warp=None):
        self.frame_count += 1
        d = dets.reshape(-1, 6)[:, :5].copy()
        fe = None if feats is None else np.asarray(feats, np.float64)
        if warp is not None:
            for t in self.trackers:
                t.camera_update(warp)
        for t in self.trackers:
            t.predict()
        trks = self._trk_array()
        confs = trks[:, 4:5].copy()
        d = self._dlo(d)
        d = self._duo(d)
        keep = d[:, 4] >= self.det_thresh
        d = d[keep]
        scores = d[:, 4]
        embs = np.ones((len(d), 1))
        emb_cost = None
        if fe is not None and len(d):
            embs = _unit_rows(fe[keep])
            if self.trackers:
                emb_cost = embs @ np.array([t.emb for t in self.trackers]).T
        m, u_det = self._associate(d, trks, confs, scores, emb_cost)
        trust = (d[:, 4] - self.det_thresh) / (1 - self.det_thresh)
        alpha = 0.95 + 0.05 * (1 - trust)
        for i, j in m:
            t = self.trackers[j]
            t.time_since_update = 0
            t.hit_streak += 1
            t.kf.update(_bt_z(d[i]))
            t.emb = _unit_rows((alpha[i] * t.emb + (1 - alpha[i]) * embs[i])[None])[0]
        for i in u_det:
            if d[i, 4] >= self.det_thresh:
                self.next_id += 1
                self.trackers.append(_BTTrack(d[i, :4], embs[i], self.next_id))
        out, i = [], len(self.trackers)
        for t in reversed(self.trackers):
            if t.time_since_update < 1 and (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                out.append([*t.box(), t.id, -1, t.conf()])
            i -= 1
            if t.time_since_update > self.max_age:
                self.trackers.pop(i)
        return _out(out)

    def _associate(self, d, trks, confs, scores, emb_cost):
        if not len(trks):
            return np.empty((0, 2), int), list(range(len(d)))
        iou = _bt_iou(d, trks)
        cost = iou.copy()
        conf = scores.reshape(-1, 1) * confs.reshape(1, -1)
        conf[iou < self.iou_thr] = 0
        cost += self.l_iou * conf * _bt_iou(d, trks)
        mh = self._mh(d)
        if mh.size > 0:
            cost += self.l_mhd * _bt_mhd_sim(mh)
            cost += self.l_shape * conf * _bt_shape(d, trks)
        if emb_cost is not None:
            cost += (1 + self.l_iou + self.l_shape + self.l_mhd) * 1.5 * emb_cost
        mi = _bt_match(cost, self.iou_thr)
        u_det = [k for k in range(len(d)) if k not in mi[:, 0]]
        m = []
        for a, b in mi:
            ok = iou[a, b] >= self.iou_thr or (emb_cost is not None and iou[a, b] >= self.iou_thr / 2
                                               and emb_cost[a, b] >= 0.75)
            if ok:
                m.append((a, b))
            else:
                u_det.append(a)
        return m, u_det


class BoostTrackPP(BoostTrack):
    rich_s = soft_boost = varying_th = True


# ====================================================================== SparseTrack
class GMCVideostab:
    """SparseTrack python_module.cpp GMC(curr, prev, downscale=4): both frames resized by 1/4, GFTT corners on the
    previous frame (OpenCV defaults: 1000 corners, quality 0.01, min distance 1), pyramidal LK (21x21, 3 levels),
    similarity model by RANSAC; translation scaled back. Identity on the first frame or when estimation fails."""

    def __init__(self, downscale=4):
        import cv2
        self.cv2, self.ds, self.prev = cv2, downscale, None

    def apply(self, bgr):
        cv2 = self.cv2
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        g = cv2.resize(g, (g.shape[1] // self.ds, g.shape[0] // self.ds), interpolation=cv2.INTER_LINEAR)
        prev, self.prev = self.prev, g
        W = np.eye(3)
        if prev is None:
            return W
        p0 = cv2.goodFeaturesToTrack(prev, 1000, 0.01, 1, blockSize=3, useHarrisDetector=False, k=0.04)
        if p0 is None or len(p0) < 2:
            return W
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 2:
            return W
        M, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC)
        if M is None:
            return W
        W[:2] = M
        W[0, 2] *= self.ds
        W[1, 2] *= self.ds
        return W


class _SPTrack(T._BTrack):
    """SparseTrack STrack: BoT-SORT xywh state, pseudo-depth 2000 - bottom y of the Kalman box (detection box
    before activation). Kalman arithmetic exactly as the official kalman_filter.py (Cholesky update, batched
    prediction), since depth bins and thresholds are sensitive to the last bit."""

    def depth(self):
        return 2000 - self.xyxy()[3]

    def update(self, det, frame_id, reactivate=False):
        import scipy.linalg as sl
        self.frame_id = frame_id
        self.tracklet_len = 0 if reactivate else self.tracklet_len + 1
        kf, m, c = self.kf, self.mean, self.cov
        p = kf.w_pos
        std = [p * m[2], p * m[3], p * m[2], p * m[3]]
        pm = np.dot(kf.H, m)
        pc = np.linalg.multi_dot((kf.H, c, kf.H.T)) + np.diag(np.square(std))
        cf = sl.cho_factor(pc, lower=True, check_finite=False)
        K = sl.cho_solve(cf, np.dot(c, kf.H.T).T, check_finite=False).T
        self.mean = m + np.dot(xyxy_to_xywh(det.box) - pm, K.T)
        self.cov = c - np.linalg.multi_dot((K, pc, K.T))
        self.state, self.is_activated, self.score = TRACKED, True, det.score


def _sp_multi_predict(tracks, kf):
    """kalman_filter.multi_predict (batched, velocities of non-tracked tracks zeroed)."""
    if not tracks:
        return
    mean = np.asarray([t.mean.copy() for t in tracks])
    cov = np.asarray([t.cov for t in tracks])
    for i, t in enumerate(tracks):
        if t.state != TRACKED:
            mean[i][6] = mean[i][7] = 0
    p, v = kf.w_pos, kf.w_vel
    sqr = np.square(np.r_[[p * mean[:, 2], p * mean[:, 3], p * mean[:, 2], p * mean[:, 3]],
                          [v * mean[:, 2], v * mean[:, 3], v * mean[:, 2], v * mean[:, 3]]]).T
    mc = np.asarray([np.diag(sqr[i]) for i in range(len(mean))])
    mean = np.dot(mean, kf.F.T)
    cov = np.dot(np.dot(kf.F, cov).transpose((1, 0, 2)), kf.F.T) + mc
    for t, m, c in zip(tracks, mean, cov):
        t.mean, t.cov = m, c


def _sp_dist(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    return 1.0 - iou_plus1([t.xyxy() for t in a], [t.xyxy() for t in b])


def _sp_masks(objs, step):
    """get_deep_range + get_sub_mask: split the depth range [min, max] into `step` bins (first floored, last ceiled)."""
    col = [o.depth() for o in objs]
    mx, mn = max(col), min(col)
    if mx != mn:
        rng = np.arange(mn, mx, (mx - mn + 1) / step)
        if rng[-1] < mx:
            rng = np.concatenate([rng, np.array([mx])])
            rng[0] = np.floor(rng[0])
            rng[-1] = np.ceil(rng[-1])
    else:
        rng = [mn]
    col = np.array(col)
    lc, masks = rng[0], []
    for d in rng:
        if rng[0] < d < rng[-1]:
            masks.append((col >= lc) & (col < d))
            lc = d
        elif d == rng[-1]:
            masks.append((col >= lc) & (col <= d))
            lc = d
        else:
            lc = d
    return masks


class SparseTrack:
    needs_gmc = True
    gmc_kind = "videostab"

    def __init__(self, frame_rate=10, track_thresh=0.6, track_buffer=30, match_thresh=0.75, confirm_thresh=0.8,
                 depth_levels=1, depth_levels_low=3):
        self.track_thresh, self.det_thresh = track_thresh, track_thresh + 0.05
        self.match_thresh, self.confirm_thresh = match_thresh, confirm_thresh
        self.levels, self.levels_low = depth_levels, depth_levels_low
        self.max_time_lost = int(frame_rate / 30.0 * track_buffer)
        self.kf = KalmanXYWH()
        self.tracked, self.lost, self.removed, self.frame_id, self.next_id = [], [], [], 0, 0

    def _dcm(self, dets, tracks, activated, refind, levels, thr, fuse):
        dm = _sp_masks(dets, levels) if len(dets) else []
        tm = _sp_masks(tracks, levels) if len(tracks) else []
        u_det, u_trk, res_det, res_trk = [], [], [], []
        if len(tm) == 0:
            return dets, []
        if len(tm) < len(dm):
            for k in range(len(dm) - len(tm)):
                res_det += [dets[j] for j in np.where(dm[len(tm) + k])[0]]
        elif len(tm) > len(dm):
            for k in range(len(tm) - len(dm)):
                res_trk += [tracks[j] for j in np.where(tm[len(dm) + k])[0]]
        for a, b in zip(dm, tm):
            d_ = [dets[j] for j in np.where(a)[0]] + u_det
            t_ = [tracks[j] for j in np.where(b)[0]] + u_trk
            cost = _sp_dist(t_, d_)
            if fuse:
                cost = T._fuse_score(cost, d_)
            m, ut, ud = assign(cost, thr)
            for i, j in m:
                t = t_[i]
                if t.state == TRACKED:
                    t.update(d_[j], self.frame_id)
                    activated.append(t)
                else:
                    t.update(d_[j], self.frame_id, reactivate=True)
                    refind.append(t)
            u_trk, u_det = [t_[i] for i in ut], [d_[j] for j in ud]
        return u_det + res_det, u_trk + res_trk

    def update(self, dets, warp=None):
        self.frame_id += 1
        dets = dets.reshape(-1, 6)
        s = dets[:, 4]
        high = [_SPTrack(d) for d in dets[s > self.track_thresh]]
        second = [_SPTrack(d) for d in dets[(s > 0.1) & (s < self.track_thresh)]]
        activated, refind, lost, removed = [], [], [], []
        unconfirmed = [t for t in self.tracked if not t.is_activated]
        pool = _joint([t for t in self.tracked if t.is_activated], self.lost)
        _sp_multi_predict(pool, self.kf)
        if warp is not None:
            H = np.asarray(warp, float)[:2]
            for t in pool + unconfirmed:
                t.apply_warp(H)
        u_high, u_trk = self._dcm(high, pool, activated, refind, self.levels, self.match_thresh, True)
        r_tracked = [t for t in u_trk if t.state == TRACKED]
        _, u_trk2 = self._dcm(second, r_tracked, activated, refind, self.levels_low, 0.3, False)
        for t in u_trk2:
            if t.state != LOST:
                t.state = LOST
                lost.append(t)
        cost = T._fuse_score(_sp_dist(unconfirmed, u_high), u_high)
        m, u_unconf, u_det = assign(cost, self.confirm_thresh)
        for i, j in m:
            unconfirmed[i].update(u_high[j], self.frame_id)
            activated.append(unconfirmed[i])
        for i in u_unconf:
            unconfirmed[i].state = REMOVED
            removed.append(unconfirmed[i])
        for j in u_det:
            t = u_high[j]
            if t.score < self.det_thresh:
                continue
            self.next_id += 1
            t.activate(self.kf, self.frame_id, self.next_id)
            activated.append(t)
        for t in self.lost:
            if self.frame_id - t.frame_id > self.max_time_lost:
                t.state = REMOVED
                removed.append(t)
        self.tracked = [t for t in self.tracked if t.state == TRACKED]
        self.tracked = _joint(_joint(self.tracked, activated), refind)
        self.lost = _sub(self.lost, self.tracked)
        self.lost.extend(lost)
        self.lost = _sub(self.lost, self.removed)                # official: the list before this frame's removals,
        self.removed.extend(removed)                             # so a track removed now stays in lost one frame more
        return _out([[*t.xyxy(), t.id, -1, t.score] for t in self.tracked if t.is_activated])


# ====================================================================== StrongSORT
class GMCECCRatio(GMCECC):
    """StrongSORT others/ecc.py ECC: Euclidean, both frames resized by a ratio (0.1), eps 1e-5, 100 iterations."""

    def __init__(self, ratio=0.1, eps=1e-5, max_iter=100):
        super().__init__(eps=eps, max_iter=max_iter)
        self.ratio = ratio

    def apply(self, bgr):
        cv2 = self.cv2
        if self.prev is None:
            self.prev = bgr.copy()
            return np.eye(3)
        src = cv2.cvtColor(self.prev, cv2.COLOR_BGR2GRAY) if self.prev.ndim == 3 else self.prev
        dst = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        src_r = cv2.resize(src, (0, 0), fx=self.ratio, fy=self.ratio, interpolation=cv2.INTER_LINEAR)
        dst_r = cv2.resize(dst, (0, 0), fx=self.ratio, fy=self.ratio, interpolation=cv2.INTER_LINEAR)
        W = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, self.max_iter, self.eps)
        try:
            _, W = cv2.findTransformECC(src_r, dst_r, W, cv2.MOTION_EUCLIDEAN, crit, None, 1)
            W[0, 2] = W[0, 2] / self.ratio
            W[1, 2] = W[1, 2] / self.ratio
        except cv2.error:
            W = np.eye(2, 3, dtype=np.float32)
        self.prev = bgr.copy()
        return np.array([W[0], W[1], [0, 0, 1]]).astype(float)


class _SSKalman:
    """deep_sort/kalman_filter.py (x, y, a, h) with NSA: measurement noise scaled by (1 - confidence)."""
    _F = np.eye(8) + np.eye(8, k=4)
    _H = np.eye(4, 8)
    wp, wv = 1. / 20, 1. / 160
    chi2_4 = 9.4877

    def initiate(self, z):
        std = [2 * self.wp * z[3], 2 * self.wp * z[3], 1e-2, 2 * self.wp * z[3],
               10 * self.wv * z[3], 10 * self.wv * z[3], 1e-5, 10 * self.wv * z[3]]
        return np.r_[z, np.zeros_like(z)], np.diag(np.square(std))

    def predict(self, m, c):
        sp = [self.wp * m[3], self.wp * m[3], 1e-2, self.wp * m[3]]
        sv = [self.wv * m[3], self.wv * m[3], 1e-5, self.wv * m[3]]
        mc = np.diag(np.square(np.r_[sp, sv]))
        return np.dot(self._F, m), np.linalg.multi_dot((self._F, c, self._F.T)) + mc

    def project(self, m, c, conf=0.0):
        std = [self.wp * m[3], self.wp * m[3], 1e-1, self.wp * m[3]]
        std = [(1 - conf) * x for x in std]
        return np.dot(self._H, m), np.linalg.multi_dot((self._H, c, self._H.T)) + np.diag(np.square(std))

    def update(self, m, c, z, conf=0.0):
        import scipy.linalg as sl
        pm, pc = self.project(m, c, conf)
        cf, low = sl.cho_factor(pc, lower=True, check_finite=False)
        K = sl.cho_solve((cf, low), np.dot(c, self._H.T).T, check_finite=False).T
        return m + np.dot(z - pm, K.T), c - np.linalg.multi_dot((K, pc, K.T))

    def gating_distance(self, m, c, zs):
        import scipy.linalg as sl
        m, c = self.project(m, c)
        L = np.linalg.cholesky(c)
        z = sl.solve_triangular(L, (zs - m).T, lower=True, check_finite=False, overwrite_b=True)
        return np.sum(z * z, axis=0)


def _tlwh_xyah(t):
    r = np.asarray(t, float).copy()
    r[:2] += r[2:] / 2
    r[2] /= r[3]
    return r


class _SSTrack:
    TENT, CONF, DEL = 1, 2, 3

    def __init__(self, tlwh, tid, n_init, max_age, feat, kf):
        self.id, self.hits, self.age, self.time_since_update, self.state = tid, 1, 1, 0, self.TENT
        self.features = [feat / np.linalg.norm(feat)]
        self.n_init, self.max_age, self.kf = n_init, max_age, kf
        self.mean, self.cov = kf.initiate(_tlwh_xyah(tlwh))

    def tlwh(self):
        r = self.mean[:4].copy()
        r[2] *= r[3]
        r[:2] -= r[2:] / 2
        return r

    def predict(self):
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)
        self.age += 1
        self.time_since_update += 1

    def camera_update(self, M):
        if np.linalg.norm(np.eye(3) - M) >= 100:
            return
        x1, y1, w, h = self.tlwh()
        x1_, y1_, _ = M @ np.array([x1, y1, 1]).T
        x2_, y2_, _ = M @ np.array([x1 + w, y1 + h, 1]).T
        w, h = x2_ - x1_, y2_ - y1_
        self.mean[:4] = [x1_ + w / 2, y1_ + h / 2, w / h, h]

    def update(self, tlwh, conf, feat, alpha):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, _tlwh_xyah(tlwh), conf)
        f = feat / np.linalg.norm(feat)
        sm = alpha * self.features[-1] + (1 - alpha) * f
        self.features = [sm / np.linalg.norm(sm)]
        self.hits += 1
        self.time_since_update = 0
        if self.state == self.TENT and self.hits >= self.n_init:
            self.state = self.CONF

    def mark_missed(self):
        if self.state == self.TENT or self.time_since_update > self.max_age:
            self.state = self.DEL


def _ss_min_cost(cost, max_d, rows, cols):
    """linear_assignment.min_cost_matching on a precomputed cost (rows x cols index lists)."""
    if not len(rows) or not len(cols):
        return [], list(rows), list(cols)
    cost = cost.copy()
    cost[cost > max_d] = max_d + 1e-5
    r, c = linear_sum_assignment(cost)
    pairs = list(zip(r, c))
    m, ut, ud = [], [], []
    ud = [cols[j] for j in range(len(cols)) if j not in c]
    ut = [rows[i] for i in range(len(rows)) if i not in r]
    for i, j in pairs:
        if cost[i, j] > max_d:
            ut.append(rows[i])
            ud.append(cols[j])
        else:
            m.append((rows[i], cols[j]))
    return m, ut, ud


class StrongSORT:
    needs_feats = needs_gmc = True
    gmc_kind = "ecc_strong"

    def __init__(self, frame_rate=10, min_confidence=0.6, max_cosine_distance=0.45, ema_alpha=0.9, mc_lambda=0.98,
                 max_iou_distance=0.7, max_age=30, n_init=3):
        self.min_conf, self.max_cos, self.alpha, self.lam = min_confidence, max_cosine_distance, ema_alpha, mc_lambda
        self.max_iou, self.max_age, self.n_init = max_iou_distance, int(frame_rate / 30.0 * max_age), n_init
        self.kf, self.tracks, self.samples, self.next_id = _SSKalman(), [], {}, 1

    def update(self, dets, feats=None, warp=None):
        d = dets.reshape(-1, 6)
        keep = d[:, 4] >= self.min_conf
        d, fe = d[keep], np.asarray(feats, float)[keep]
        tlwh = np.c_[d[:, :2], d[:, 2:4] - d[:, :2]]
        conf = d[:, 4]
        if warp is not None:
            M = np.asarray(warp, float)
            M = M if M.shape == (3, 3) else np.vstack([M[:2], [0, 0, 1]])
            for t in self.tracks:
                t.camera_update(M)
        for t in self.tracks:
            t.predict()
        conf_idx = [i for i, t in enumerate(self.tracks) if t.state == _SSTrack.CONF]
        unconf_idx = [i for i, t in enumerate(self.tracks) if t.state != _SSTrack.CONF]
        dets_idx = list(range(len(d)))
        m_a, ut_a, ud = [], [], dets_idx
        if conf_idx and dets_idx:
            fn = fe / np.linalg.norm(fe, axis=1, keepdims=True)
            cost = np.zeros((len(conf_idx), len(d)))
            zs = np.asarray([_tlwh_xyah(b) for b in tlwh])
            for r, ti in enumerate(conf_idx):
                t = self.tracks[ti]
                smp = np.asarray(self.samples[t.id])
                smp = smp / np.linalg.norm(smp, axis=1, keepdims=True)
                cost[r] = (1. - np.dot(smp, fn.T)).min(axis=0)
                g = self.kf.gating_distance(t.mean, t.cov, zs)
                cost[r, g > _SSKalman.chi2_4] = 1e5
                cost[r] = self.lam * cost[r] + (1 - self.lam) * g
            m_a, _, ud = _ss_min_cost(cost, self.max_cos, conf_idx, dets_idx)
        ut_a = list(set(conf_idx) - set(k for k, _ in m_a))
        cand = unconf_idx + [k for k in ut_a if self.tracks[k].time_since_update == 1]
        ut_a = [k for k in ut_a if self.tracks[k].time_since_update != 1]
        m_b, ut_b, ud = [], cand, ud
        if cand and ud:
            cost = np.zeros((len(cand), len(ud)))
            for r, ti in enumerate(cand):
                t = self.tracks[ti]
                if t.time_since_update > 1:
                    cost[r] = 1e5
                    continue
                bb, cc = t.tlwh(), tlwh[ud]
                tl = np.c_[np.maximum(bb[0], cc[:, 0]), np.maximum(bb[1], cc[:, 1])]
                br = np.c_[np.minimum(bb[0] + bb[2], cc[:, 0] + cc[:, 2]), np.minimum(bb[1] + bb[3], cc[:, 1] + cc[:, 3])]
                inter = np.maximum(0., br - tl).prod(axis=1)
                cost[r] = 1. - inter / (bb[2:].prod() + cc[:, 2:].prod(axis=1) - inter)
            m_b, ut_b, ud = _ss_min_cost(cost, self.max_iou, cand, ud)
        for ti, di in m_a + m_b:
            self.tracks[ti].update(tlwh[di], conf[di], fe[di], self.alpha)
        for ti in set(ut_a + list(ut_b)):
            self.tracks[ti].mark_missed()
        for di in ud:
            self.tracks.append(_SSTrack(tlwh[di], self.next_id, self.n_init, self.max_age, fe[di].copy(), self.kf))
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t.state != _SSTrack.DEL]
        active = [t.id for t in self.tracks if t.state == _SSTrack.CONF]
        for t in self.tracks:
            if t.state == _SSTrack.CONF:
                self.samples.setdefault(t.id, []).extend(t.features)
                self.samples[t.id] = self.samples[t.id][-1:]
        self.samples = {k: self.samples[k] for k in active}
        out = []
        for t in self.tracks:
            if t.state != _SSTrack.CONF or t.time_since_update > 1:
                continue
            x, y, w, h = t.tlwh()
            out.append([x, y, x + w, y + h, t.id, -1, 1.0])
        return _out(out)


GMC = {"ecc": GMCECC, "videostab": GMCVideostab, "ecc_strong": GMCECCRatio}


# ====================================================================== Deep OC-SORT
class _KFNew:
    """Deep OC-SORT kalmanfilter.KalmanFilterNew, the parts the tracker uses: predict, update (with ORU: freeze on
    the first missed frame, on re-observation restore the frozen state and re-update along a linear virtual
    trajectory), affine correction of the state and of the frozen state."""

    def __init__(self, dim_x=8, dim_z=4):
        self.dim_x, self.dim_z = dim_x, dim_z
        self.x, self.P, self.Q = np.zeros((dim_x, 1)), np.eye(dim_x), np.eye(dim_x)
        self.F, self.H, self.R = np.eye(dim_x), np.zeros((dim_z, dim_x)), np.eye(dim_z)
        self._I = np.eye(dim_x)
        self.history_obs, self.attr_saved, self.observed, self.last_measurement = [], None, False, None

    def predict(self, Q=None):
        Q = self.Q if Q is None else Q
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + Q

    def freeze(self):
        self.attr_saved = deepcopy(self.__dict__)

    def apply_affine_correction(self, m, t):
        big = np.kron(np.eye(4, dtype=float), m)
        self.x = big @ self.x
        self.x[:2] += t
        self.P = big @ self.P @ big.T
        if not self.observed and self.attr_saved is not None:
            a = self.attr_saved
            a["x"] = big @ a["x"]
            a["x"][:2] += t
            a["P"] = big @ a["P"] @ big.T
            a["last_measurement"][:2] = m @ a["last_measurement"][:2] + t
            a["last_measurement"][2:] = m @ a["last_measurement"][2:]

    def unfreeze(self):
        if self.attr_saved is None:
            return
        new_history = deepcopy(self.history_obs)
        self.__dict__ = self.attr_saved
        self.history_obs = self.history_obs[:-1]
        idx = np.where(np.array([int(d is None) for d in new_history]) == 0)[0]
        i1, i2 = idx[-2], idx[-1]
        x1, y1, w1, h1 = self.last_measurement
        x2, y2, w2, h2 = new_history[i2]
        gap = i2 - i1
        dx, dy, dw, dh = (x2 - x1) / gap, (y2 - y1) / gap, (w2 - w1) / gap, (h2 - h1) / gap
        for k in range(gap):
            self.update(np.array([x1 + (k + 1) * dx, y1 + (k + 1) * dy, w1 + (k + 1) * dw,
                                  h1 + (k + 1) * dh]).reshape((4, 1)))
            if not k == gap - 1:
                self.predict()

    def update(self, z, R=None):
        self.history_obs.append(z)
        if z is None:
            if self.observed:
                self.last_measurement = self.history_obs[-2]
                self.freeze()
            self.observed = False
            return
        if not self.observed:
            self.unfreeze()
        self.observed = True
        R = self.R if R is None else R
        z = np.asarray(z).reshape(self.dim_z, 1)
        y = z - np.dot(self.H, self.x)
        PHT = np.dot(self.P, self.H.T)
        S = np.dot(self.H, PHT) + R
        K = np.dot(PHT, np.linalg.inv(S))
        self.x = self.x + np.dot(K, y)
        IKH = self._I - np.dot(K, self.H)
        self.P = np.dot(np.dot(IKH, self.P), IKH.T) + np.dot(np.dot(K, R), K.T)


def _doc_q(w, h, p=1 / 20, v=1 / 160):
    return np.diag(((p * w) ** 2, (p * h) ** 2, (p * w) ** 2, (p * h) ** 2,
                    (v * w) ** 2, (v * h) ** 2, (v * w) ** 2, (v * h) ** 2))


def _doc_z(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2.0, b[1] + h / 2.0, w, h]).reshape((4, 1))


def _doc_box(x):
    x, y, w, h = x.reshape(-1)[:4]
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def _speed_dir(b1, b2):
    cx1, cy1 = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
    cx2, cy2 = (b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0
    return np.array([cy2 - cy1, cx2 - cx1]) / (np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6)


def _k_prev(obs, age, k):
    if len(obs) == 0:
        return [-1, -1, -1, -1, -1]
    for i in range(k):
        if age - (k - i) in obs:
            return obs[age - (k - i)]
    return obs[max(obs.keys())]


class _DOCTrack:
    def __init__(self, bbox, tid, delta_t, emb):
        self.kf = _KFNew(8, 4)
        self.kf.F = np.eye(8) + np.eye(8, k=4)
        self.kf.H = np.eye(4, 8)
        _, _, w, h = _doc_z(bbox).reshape(-1)
        self.kf.P = _doc_q(w, h)
        self.kf.P[:4, :4] *= 4
        self.kf.P[4:, 4:] *= 100
        self.kf.x[:4] = _doc_z(bbox)
        self.id, self.delta_t, self.emb = tid, delta_t, emb
        self.time_since_update = self.hits = self.hit_streak = self.age = 0
        self.last_observation = np.array([-1, -1, -1, -1, -1])
        self.observations, self.velocity, self.frozen = {}, None, False

    def update(self, bbox):
        if bbox is not None:
            self.frozen = False
            if self.last_observation.sum() >= 0:
                prev = None
                for dt in range(self.delta_t, 0, -1):
                    if self.age - dt in self.observations:
                        prev = self.observations[self.age - dt]
                        break
                if prev is None:
                    prev = self.last_observation
                self.velocity = _speed_dir(prev, bbox)
            self.last_observation = bbox
            self.observations[self.age] = bbox
            self.time_since_update = 0
            self.hits += 1
            self.hit_streak += 1
            R = np.diag(np.array([(1 / 20 * self.kf.x[2, 0]) ** 2, (1 / 20 * self.kf.x[3, 0]) ** 2,
                                  (1 / 20 * self.kf.x[2, 0]) ** 2, (1 / 20 * self.kf.x[3, 0]) ** 2]))
            self.kf.update(_doc_z(bbox), R=R)
        else:
            self.kf.update(None)
            self.frozen = True

    def update_emb(self, emb, alpha):
        self.emb = alpha * self.emb + (1 - alpha) * emb
        self.emb /= np.linalg.norm(self.emb)

    def apply_affine(self, A):
        m, t = A[:, :2], A[:, 2].reshape(2, 1)
        if self.last_observation.sum() > 0:
            ps = m @ self.last_observation[:4].reshape(2, 2).T + t
            self.last_observation[:4] = ps.T.reshape(-1)
        for dt in range(self.delta_t, -1, -1):
            if self.age - dt in self.observations:
                ps = m @ self.observations[self.age - dt][:4].reshape(2, 2).T + t
                self.observations[self.age - dt][:4] = ps.T.reshape(-1)
        self.kf.apply_affine_correction(m, t)

    def predict(self):
        x = self.kf.x
        if x[2] + x[6] <= 0:
            x[6] = 0
        if x[3] + x[7] <= 0:
            x[7] = 0
        if self.frozen:
            x[6] = x[7] = 0
        self.kf.predict(Q=_doc_q(x[2, 0], x[3, 0]))
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return _doc_box(self.kf.x)


def _lapjv_min(cost):
    """association.linear_assignment: full assignment minimising cost (lap.lapjv, extend_cost)."""
    r, c = linear_sum_assignment(cost)
    return np.stack([r, c], 1).astype(int) if len(r) else np.empty((0, 2), int)


def _aw(emb_cost, w, max_diff=0.5):
    """association.compute_aw_new_metric: weight + half the top-1/top-2 gap along rows and along columns."""
    bonus = np.zeros_like(emb_cost)
    if emb_cost.shape[1] >= 2:
        for i in range(emb_cost.shape[0]):
            o = np.argsort(-emb_cost[i])
            bonus[i] += min(emb_cost[i, o[0]] - emb_cost[i, o[1]], max_diff) / 2
    if emb_cost.shape[0] >= 2:
        for j in range(emb_cost.shape[1]):
            o = np.argsort(-emb_cost[:, j])
            bonus[:, j] += min(emb_cost[o[0], j] - emb_cost[o[1], j], max_diff) / 2
    return np.full_like(emb_cost, w) + bonus


class DeepOCSORT:
    needs_feats = needs_gmc = True

    def __init__(self, frame_rate=10, det_thresh=0.6, max_age=30, min_hits=3, iou_threshold=0.3, delta_t=3,
                 inertia=0.2, w_association_emb=0.75, alpha_fixed_emb=0.95, aw_param=0.5):
        self.max_age = int(frame_rate / 30.0 * max_age)
        self.min_hits, self.iou_thr, self.det_thresh, self.delta_t = min_hits, iou_threshold, det_thresh, delta_t
        self.inertia, self.w_emb, self.alpha_fixed, self.aw_param = inertia, w_association_emb, alpha_fixed_emb, aw_param
        self.trackers, self.frame_count, self.next_id = [], 0, 0

    def update(self, dets, feats=None, warp=None):
        self.frame_count += 1
        d = dets.reshape(-1, 6)
        keep = d[:, 4] > self.det_thresh
        d = np.concatenate((d[keep, :4], d[keep, 4:5]), axis=1)
        embs = np.ones((len(d), 1))
        if len(d):
            f = np.asarray(feats, np.float64)[keep]
            embs = f / np.linalg.norm(f, axis=1, keepdims=True)
        if warp is not None:
            for t in self.trackers:
                t.apply_affine(np.asarray(warp, float)[:2])
        trust = (d[:, 4] - self.det_thresh) / (1 - self.det_thresh)
        alpha = self.alpha_fixed + (1 - self.alpha_fixed) * (1 - trust)
        trks, trk_embs, to_del = np.zeros((len(self.trackers), 5)), [], []
        for k, row in enumerate(trks):
            pos = self.trackers[k].predict()
            row[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(k)
            else:
                trk_embs.append(self.trackers[k].emb)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        trk_embs = np.array(trk_embs)
        for k in reversed(to_del):
            self.trackers.pop(k)
        vel = np.array([t.velocity if t.velocity is not None else np.array((0, 0)) for t in self.trackers])
        last_boxes = np.array([t.last_observation for t in self.trackers])
        k_obs = np.array([_k_prev(t.observations, t.age, self.delta_t) for t in self.trackers])

        matched, u_det, u_trk = self._associate(d, trks, embs, trk_embs, vel, k_obs)
        for a, b in matched:
            self.trackers[b].update(d[a, :])
            self.trackers[b].update_emb(embs[a], alpha=alpha[a])
        if u_det.shape[0] > 0 and u_trk.shape[0] > 0:
            iou_left = _bt_iou(d[u_det], last_boxes[u_trk])
            if iou_left.max() > self.iou_thr:
                rm_d, rm_t = [], []
                for a, b in _lapjv_min(-iou_left):
                    di, ti = u_det[a], u_trk[b]
                    if iou_left[a, b] < self.iou_thr:
                        continue
                    self.trackers[ti].update(d[di, :])
                    self.trackers[ti].update_emb(embs[di], alpha=alpha[di])
                    rm_d.append(di)
                    rm_t.append(ti)
                u_det = np.setdiff1d(u_det, np.array(rm_d))
                u_trk = np.setdiff1d(u_trk, np.array(rm_t))
        for k in u_trk:
            self.trackers[k].update(None)
        for k in u_det:
            self.next_id += 1
            self.trackers.append(_DOCTrack(d[k, :], self.next_id, self.delta_t, embs[k]))
        out, i = [], len(self.trackers)
        for t in reversed(self.trackers):
            box = _doc_box(t.kf.x) if t.last_observation.sum() < 0 else t.last_observation[:4]
            if t.time_since_update < 1 and (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                out.append([*box, t.id, -1, 1.0])
            i -= 1
            if t.time_since_update > self.max_age:
                self.trackers.pop(i)
        return _out(out)

    def _associate(self, d, trks, d_embs, t_embs, vel, prev):
        if len(trks) == 0:
            return np.empty((0, 2), int), np.arange(len(d)), np.empty((0, 5), int)
        t = prev[..., np.newaxis]
        dx = (d[:, 0] + d[:, 2]) / 2.0 - (t[:, 0] + t[:, 2]) / 2.0
        dy = (d[:, 1] + d[:, 3]) / 2.0 - (t[:, 1] + t[:, 3]) / 2.0
        n = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
        Y, X = dy / n, dx / n
        iy = np.repeat(vel[:, 0][:, np.newaxis], Y.shape[1], axis=1)
        ix = np.repeat(vel[:, 1][:, np.newaxis], X.shape[1], axis=1)
        ang = np.arccos(np.clip(ix * X + iy * Y, -1, 1))
        ang = (np.pi / 2.0 - np.abs(ang)) / np.pi
        valid = np.ones(prev.shape[0])
        valid[np.where(prev[:, 4] < 0)] = 0
        iou = _bt_iou(d, trks)
        scores = np.repeat(d[:, -1][:, np.newaxis], trks.shape[0], axis=1)
        valid = np.repeat(valid[:, np.newaxis], X.shape[1], axis=1)
        ang_cost = ((valid * ang) * self.inertia).T * scores
        emb_cost = None if (t_embs.shape[0] == 0 or d_embs.shape[0] == 0) else d_embs @ t_embs.T
        if min(iou.shape) > 0:
            a = (iou > self.iou_thr).astype(np.int32)
            if a.sum(1).max() == 1 and a.sum(0).max() == 1:
                mi = np.stack(np.where(a), axis=1)
            else:
                if emb_cost is None:
                    emb_cost = 0
                emb_cost = emb_cost * _aw(emb_cost, self.w_emb, self.aw_param)
                mi = _lapjv_min(-(iou + ang_cost + emb_cost))
        else:
            mi = np.empty((0, 2), int)
        u_det = [k for k in range(len(d)) if k not in mi[:, 0]]
        u_trk = [k for k in range(len(trks)) if k not in mi[:, 1]]
        m = []
        for a, b in mi:
            if iou[a, b] < self.iou_thr:
                u_det.append(a)
                u_trk.append(b)
            else:
                m.append((a, b))
        return m, np.array(u_det), np.array(u_trk)


# ====================================================================== registry
NEW = {"deepeiou": (DeepEIoU, "track_high_thresh"), "boosttrack": (BoostTrack, "det_thresh"),
       "boosttrackpp": (BoostTrackPP, "det_thresh"), "deepocsort": (DeepOCSORT, "det_thresh"),
       "sparsetrack": (SparseTrack, "track_thresh"), "strongsort": (StrongSORT, "min_confidence")}
for _k, (_cls, _kw) in NEW.items():
    T.TRACKERS[_k] = _cls
    T.SCORE_KW[_k] = _kw
