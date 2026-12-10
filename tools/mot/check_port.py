#!/usr/bin/env python3
"""
MOT v1.2 (2026-12-09): compare a ported tracker with the official tracker class on random detection streams.

    python tools/mot/check_port.py deepeiou --official ~/refs_mot/Deep-EIoU/Deep-EIoU [--seqs 20 --frames 150]

Streams: one class, 3-25 objects moving with constant velocity + noise, box jitter, missed detections, false
positives, scores in [0, 1], 32-d appearance features (per object prototype + noise). Both trackers get the same
frames; ids are compared after mapping official ids to ported ids by first appearance (the official counters are
global), boxes with tolerance 1e-6. Prints one line per tracker and exits 1 on any difference.
"""

import argparse
import importlib
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _a, _t in (("float", float), ("int", int), ("bool", bool)):       # official code uses removed numpy aliases
    if not hasattr(np, _a):
        setattr(np, _a, _t)


def stream(rng, n_frames):
    n = int(rng.integers(3, 26))
    pos = rng.uniform([0, 0], [1100, 300], (n, 2))
    vel = rng.normal(0, 6, (n, 2))
    wh = rng.uniform([20, 20], [150, 120], (n, 2))
    proto = rng.normal(size=(n, 32))
    alive = np.c_[rng.integers(0, n_frames // 2, n), rng.integers(n_frames // 2, n_frames + 1, n)]
    frames = []
    for f in range(n_frames):
        pos += vel + rng.normal(0, 2, pos.shape)
        rows, fe = [], []
        for k in range(n):
            if not (alive[k, 0] <= f < alive[k, 1]) or rng.random() < 0.1:
                continue
            b = np.r_[pos[k], pos[k] + wh[k]] + rng.normal(0, 3, 4)
            rows.append([*b, float(np.clip(rng.normal(0.65, 0.2), 0.01, 1.0)), 0])
            fe.append(proto[k] + rng.normal(0, 0.3, 32))
        for _ in range(rng.poisson(1.0)):
            xy = rng.uniform(0, 1100, 2)
            rows.append([*xy, *(xy + rng.uniform(15, 80, 2)), float(rng.uniform(0.05, 0.75)), 0])
            fe.append(rng.normal(size=32))
        frames.append((np.array(rows, float).reshape(-1, 6), np.array(fe, float).reshape(-1, 32)))
    return frames


def same(ours, theirs, idmap):
    """ours [M, 7]; theirs list of (xyxy, id, score). Updates idmap official -> ours."""
    if len(ours) != len(theirs):
        return f"count {len(ours)} vs {len(theirs)}"
    a = sorted(ours.tolist(), key=lambda r: r[4])
    for r in a:
        cand = [t for t in theirs if np.allclose(t[0], r[:4], atol=1e-6)]
        if len(cand) != 1:
            return f"box {np.round(r[:4], 2)} not found once"
        oid = cand[0][1]
        if idmap.setdefault(oid, r[4]) != r[4]:
            return f"id {r[4]} vs official {oid} (mapped {idmap[oid]})"
    return None


# ------------------------------------------------------------------ official adapters
def official_deepeiou(path, frame_rate):
    sys.path.insert(0, str(path))
    for m in [k for k in sys.modules if k == "tracker" or k.startswith("tracker.")]:
        del sys.modules[m]
    mod = importlib.import_module("tracker.Deep_EIoU")
    args = types.SimpleNamespace(track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7,
                                 track_buffer=60, match_thresh=0.8, with_reid=True, proximity_thresh=0.5,
                                 appearance_thresh=0.25)
    trk = mod.Deep_EIoU(args, frame_rate=frame_rate)

    def step(dets, feats):
        out = trk.update(dets[:, :5].copy(), feats.copy())
        return [(np.r_[t.last_tlwh[:2], t.last_tlwh[:2] + t.last_tlwh[2:]], t.track_id, t.score) for t in out]
    return step


def official_boosttrack(path, frame_rate, plusplus):
    """BoostTrack with use_ecc off (camera motion checked separately: --ecc), the official ReID model replaced by
    the stream's features (normalised), image scale 1."""
    sys.path.insert(0, str(path))
    for m in [k for k in sys.modules if k in ("tracker", "default_settings") or k.startswith("tracker.")]:
        del sys.modules[m]
    stub = types.ModuleType("tracker.embedding")

    class EmbeddingComputer:
        def __init__(self, *a, **k):
            self.lookup = None

        def compute_embedding(self, img, boxes, tag):
            idx = [int(np.where(np.all(np.isclose(self.lookup[0][:, :4], b), axis=1))[0][0]) for b in boxes]
            f = self.lookup[1][idx]
            return f / np.linalg.norm(f, axis=1, keepdims=True)
    stub.EmbeddingComputer = EmbeddingComputer
    importlib.import_module("tracker")
    sys.modules["tracker.embedding"] = stub
    ds = importlib.import_module("default_settings")
    ds.GeneralSettings.values.update(dataset="kitti", use_embedding=True, use_ecc=False)
    ds.BoostTrackPlusPlusSettings.values.update(use_rich_s=plusplus, use_sb=plusplus, use_vt=plusplus)
    mod = importlib.import_module("tracker.boost_track")
    trk = mod.BoostTrack(video_name="")
    img_t, img_n = np.zeros((1, 3, 10, 10)), np.zeros((10, 10, 3))

    def step(dets, feats):
        trk.embedder.lookup = (dets, feats)
        out = trk.update(dets[:, :5].copy(), img_t, img_n, "seq:1")
        return [(r[:4], int(r[4]), r[5]) for r in out]
    return step


def check_ecc(path):
    """GMCECC against the official ECC(scale=350) on a synthetic shifted/rotated image pair."""
    import cv2
    sys.path.insert(0, str(path))
    ecc_mod = importlib.import_module("tracker.ecc")
    from common.mot.trackers_v12 import GMCECC
    rng = np.random.default_rng(1)
    base = np.zeros((375, 1242, 3), np.uint8)
    for _ in range(60):                                       # smooth scene: random filled rectangles, blurred
        x, y = int(rng.integers(0, 1180)), int(rng.integers(0, 330))
        cv2.rectangle(base, (x, y), (x + int(rng.integers(20, 200)), y + int(rng.integers(20, 120))),
                      tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    base = cv2.GaussianBlur(base, (0, 0), 4)
    M = cv2.getRotationMatrix2D((621, 187), 0.8, 1.0)
    M[:, 2] += (6.0, -3.0)
    nxt = cv2.warpAffine(base, M, (1242, 375))
    off, ours = ecc_mod.ECC(scale=350, video_name=None, use_cache=False), GMCECC()
    a = [off(base, 1, ""), off(nxt, 2, "")]
    b = [ours.apply(base), ours.apply(nxt)]
    d = max(np.abs(x - y).max() for x, y in zip(a, b))
    print(f"ecc: max |official - ours| = {d:.2e}  {'OK' if d < 1e-6 else 'DIFF'}")
    return d < 1e-6


def official_deepocsort(path, frame_rate, warps):
    """Deep OC-SORT (integrated_ocsort_embedding) with the defaults of main.py and --grid_off; the ReID model is
    replaced by the stream's features, the CMC by the same affine the port receives (warps[frame])."""
    sys.path.insert(0, str(path))
    for name in ("torch", "torchvision"):                     # imported by ocsort.py, unused by the tracker
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.Tensor = type("Tensor", (), {})
            sys.modules[name] = stub
    pkg = "trackers.integrated_ocsort_embedding"
    for m in [k for k in sys.modules if k == "trackers" or k.startswith("trackers.")]:
        del sys.modules[m]
    emb, cmc = types.ModuleType(pkg + ".embedding"), types.ModuleType(pkg + ".cmc")

    class EmbeddingComputer:
        def __init__(self, *a, **k):
            self.lookup = None

        def compute_embedding(self, img, boxes, tag):
            idx = [int(np.where(np.all(np.isclose(self.lookup[0][:, :4], b), axis=1))[0][0]) for b in boxes]
            f = self.lookup[1][idx]
            return f / np.linalg.norm(f, axis=1, keepdims=True)

        def dump_cache(self):
            pass

    class CMCComputer:
        def __init__(self, *a, **k):
            self.n = 0

        def compute_affine(self, img, bbox, tag):
            self.n += 1
            return warps[self.n - 1]

        def dump_cache(self):
            pass
    emb.EmbeddingComputer, cmc.CMCComputer = EmbeddingComputer, CMCComputer
    importlib.import_module("trackers")
    sys.modules[pkg + ".embedding"], sys.modules[pkg + ".cmc"] = emb, cmc
    mod = importlib.import_module(pkg + ".ocsort")
    args = types.SimpleNamespace(dataset="kitti", test_dataset=False)
    trk = mod.OCSort(args=args, det_thresh=0.6, iou_threshold=0.3, asso_func="iou", delta_t=3, inertia=0.2,
                     w_association_emb=0.75, alpha_fixed_emb=0.95, embedding_off=False, cmc_off=False,
                     aw_off=False, aw_param=0.5, new_kf_off=False, grid_off=True, max_age=int(frame_rate / 30 * 30))
    img_t, img_n = np.zeros((1, 3, 10, 10)), np.zeros((10, 10, 3), np.uint8)

    def step(dets, feats):
        trk.embedder.lookup = (dets, feats)
        out = trk.update(dets[:, :5].copy(), img_t, img_n, "seq:1")
        return [(r[:4], int(r[4]), 1.0) for r in out]
    return step


def official_sparsetrack(path, frame_rate, warps):
    """SparseTrack SparseTracker with mot17_track_cfg.py values; pbcvt.GMC (compiled) replaced by the warp the port
    receives (warps[frame]; the official uses the identity on the first frame, so warps[0] = identity)."""
    sys.path.insert(0, str(path))
    for name in ("torch", "torch.nn", "torch.nn.functional"):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.Tensor = type("Tensor", (), {})
            sys.modules[name] = stub
    for m in [k for k in sys.modules if k == "tracker" or k.startswith("tracker.")]:
        del sys.modules[m]
    importlib.import_module("tracker")
    pb = types.ModuleType("tracker.pbcvt")
    calls = [0]

    def GMC(curr, prev, downscale):
        calls[0] += 1
        return np.asarray(warps[calls[0]], float)
    pb.GMC = GMC
    sys.modules["tracker.pbcvt"] = pb
    sys.modules["tracker"].pbcvt = pb
    mod = importlib.import_module("tracker.sparse_tracker")
    args = types.SimpleNamespace(track_thresh=0.6, track_buffer=30, match_thresh=0.75, down_scale=4,
                                 depth_levels=1, depth_levels_low=3, confirm_thresh=0.8, mot20=False,
                                 val_ann="train.json")
    trk = mod.SparseTracker(args, frame_rate=frame_rate)
    mod.BaseTrack._count = 0

    class Arr:
        def __init__(self, a):
            self.a = a

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    def step(dets, feats):
        res = types.SimpleNamespace(pred_boxes=types.SimpleNamespace(tensor=Arr(dets[:, :4].copy())),
                                    scores=Arr(dets[:, 4].copy()))
        out = trk.update(res, curr_img=np.zeros((4, 4)))
        return [(t.tlbr, t.track_id, t.score) for t in out]
    return step


def official_strongsort(path, frame_rate, warps):
    """StrongSORT deep_sort with opts for --BoT --ECC --NSA --EMA --MC --woC; ECC matrices = the warps the port gets
    (official frame f+1 <- warps[f]); sklearn's removed linear_assignment -> scipy (same optimum)."""
    from scipy.optimize import linear_sum_assignment as lsa
    sys.path.insert(0, str(path))
    for m in [k for k in sys.modules if k in ("opts",) or k == "deep_sort" or k.startswith("deep_sort.")]:
        del sys.modules[m]
    o = types.ModuleType("opts")
    o.opt = types.SimpleNamespace(BoT=True, ECC=True, NSA=True, EMA=True, MC=True, woC=True, EMA_alpha=0.9,
                                  MC_lambda=0.98, max_cosine_distance=0.45, nn_budget=1, min_confidence=0.6,
                                  ecc=None)

    class _Frames:                                   # read lazily: warps is filled per stream after construction
        def __contains__(self, k):
            return 0 < int(k) <= len(warps)

        def __getitem__(self, k):
            w = np.asarray(warps[int(k) - 1], float)
            return (w if w.shape == (3, 3) else np.vstack([w, [0, 0, 1]])).tolist()
    o.opt.ecc = {"seq": _Frames()}
    sys.modules["opts"] = o
    for name in ("sklearn", "sklearn.utils", "sklearn.utils.linear_assignment_"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["sklearn.utils.linear_assignment_"].linear_assignment = lambda c: np.stack(lsa(c), axis=1)
    nn = importlib.import_module("deep_sort.nn_matching")
    tr = importlib.import_module("deep_sort.tracker")
    det = importlib.import_module("deep_sort.detection")
    trk = tr.Tracker(nn.NearestNeighborDistanceMetric("cosine", 0.45, 1), max_age=int(frame_rate / 30 * 30))
    fr = [0]

    def step(dets, feats):
        fr[0] += 1
        ds = [det.Detection(np.r_[b[:2], b[2:4] - b[:2]], b[4], f) for b, f in zip(dets, feats) if b[4] >= 0.6]
        if fr[0] > 1:
            trk.camera_update("seq", fr[0])
        trk.predict()
        trk.update(ds)
        out = []
        for t in trk.tracks:
            if not t.is_confirmed() or t.time_since_update > 1:
                continue
            x, y, w, h = t.to_tlwh()
            out.append((np.array([x, y, x + w, y + h]), t.track_id, 1.0))
        return out
    return step


OFFICIAL = {"deepeiou": official_deepeiou,
            "boosttrack": lambda p, fr: official_boosttrack(p, fr, False),
            "boosttrackpp": lambda p, fr: official_boosttrack(p, fr, True),
            "deepocsort": lambda p, fr: official_deepocsort(p, fr, WARPS),
            "sparsetrack": lambda p, fr: official_sparsetrack(p, fr, WARPS),
            "strongsort": lambda p, fr: official_strongsort(p, fr, WARPS)}
WARP_TRACKERS = {"deepocsort", "sparsetrack", "strongsort"}
WARPS = []          # per-frame camera motion given to both trackers (trackers that take warp=)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracker", choices=sorted(OFFICIAL))
    ap.add_argument("--official", required=True, help="path that the official code imports from")
    ap.add_argument("--seqs", type=int, default=20)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--frame-rate", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ecc", action="store_true", help="also compare the ECC camera motion (BoostTrack)")
    a = ap.parse_args()
    import common.mot.trackers_v12  # noqa: F401  (registers the v1.2 trackers)
    from common.mot.trackers import TRACKERS
    rng = np.random.default_rng(a.seed)
    n_out = 0
    for s in range(a.seqs):
        ours = TRACKERS[a.tracker](frame_rate=a.frame_rate)
        theirs = OFFICIAL[a.tracker](Path(a.official).expanduser(), a.frame_rate)
        idmap = {}
        WARPS[:] = [np.c_[[[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]], rng.normal(0, 4, 2)]
                    for r in rng.normal(0, 0.004, a.frames)]                   # small rotation + shift per frame
        if a.tracker in ("sparsetrack", "strongsort"):
            WARPS[0] = np.eye(2, 3)
        for f, (d, fe) in enumerate(stream(rng, a.frames)):
            kw = {"feats": fe.copy()} if getattr(ours, "needs_feats", False) else {}
            if a.tracker in WARP_TRACKERS:
                kw["warp"] = WARPS[f].copy()
            o = ours.update(d.copy(), **kw)
            o = o[np.argsort(o[:, 4])] if len(o) else o
            err = same(o, theirs(d, fe), idmap)
            n_out += len(o)
            if err:
                print(f"{a.tracker}: DIFF seq {s} frame {f}: {err}")
                sys.exit(1)
    if a.ecc and not check_ecc(Path(a.official).expanduser()):
        sys.exit(1)
    print(f"{a.tracker}: identical to official on {a.seqs} streams x {a.frames} frames ({n_out} output boxes)")


if __name__ == "__main__":
    main()
