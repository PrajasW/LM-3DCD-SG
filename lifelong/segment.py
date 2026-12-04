"""Predicted instance segmentation: Utonia point features grouped into object instances, without training.

Utonia (Zhang et al., ICML 2026) is a self-supervised point-cloud encoder. Its released linear head gives each point
one of the 20 ScanNet classes, but no instances. `scripts/predict_utonia.py` caches, per scan and in the scan's own
gravity-aligned frame, the class probabilities of every vertex and a mean feature for every superpoint (the
label-free mesh over-segmentation shipped with 3RScan). This module turns that cache into instances:

1. every superpoint takes the most likely class of its vertices;
2. floor and wall superpoints become structure (floor, wall, and a geometric ceiling rule: ScanNet-20 has no ceiling);
3. neighbouring superpoints of the same object class are merged, most similar first, while the mean features of the
   two regions stay similar (cosine >= feat_thresh);
4. regions smaller than min_points join their most similar neighbouring object, or are dropped.

The result replaces the scan's ground-truth instance ids and labels, so `build_graph` and Steps 1-3 run unchanged.
"""
import heapq
import os
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

CLASS_NAMES = ("wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf",
               "picture", "counter", "desk", "curtain", "refrigerator", "shower curtain", "toilet", "sink",
               "bathtub", "otherfurniture")
NYU40_IDS_20 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39)   # ScanNet-20 in NYU40 ids
WALL, FLOOR = 0, 1
FLOOR_ID, WALL_ID, CEILING_ID, FIRST_OBJECT_ID = 1, 2, 3, 10


def nyu40_to_20(nyu40):
    """Per-vertex NYU40 ids -> ScanNet-20 index (-1 for classes outside ScanNet-20, e.g. ceiling)."""
    lut = np.full(41, -1, dtype=np.int64)
    lut[list(NYU40_IDS_20)] = np.arange(20)
    nyu40 = np.asarray(nyu40, dtype=np.int64)
    return np.where((nyu40 >= 0) & (nyu40 <= 40), lut[np.clip(nyu40, 0, 40)], -1)


@dataclass
class Prediction:
    prob: np.ndarray        # (N, 20) per-vertex class probabilities
    sp: np.ndarray          # (N,) superpoint index per vertex, 0..S-1
    sp_feat: np.ndarray     # (S, D) per-superpoint mean feature (dot products of the full features preserved)
    time_s: float           # network time for the scan


def load_prediction(pred_dir, scan_id):
    z = np.load(os.path.join(pred_dir, f"{scan_id}.npz"))
    return Prediction(z["prob"].astype(np.float32), z["sp"].astype(np.int64), z["sp_feat"].astype(np.float32),
                      float(z["time_s"]))


def superpoint_adjacency(points, sp, radius):
    """Pairs (a, b), a < b, of superpoints with vertices closer than `radius` (covers shared mesh edges too)."""
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    a, b = sp[pairs[:, 0]].astype(np.int64), sp[pairs[:, 1]].astype(np.int64)
    keep = a != b
    lo, hi = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])
    key = np.unique(lo * (int(sp.max()) + 1) + hi)
    return np.stack(np.divmod(key, int(sp.max()) + 1), 1)


class _UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != root:
            self.p[x], x = root, self.p[x]
        return root


def _normalize(f):
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)


def group_instances(points, pred, cfg, up=np.array([0.0, 0.0, 1.0])):
    """Per-vertex instance ids and {id: label} from a Utonia prediction (points in the scan's own frame)."""
    n, S = len(points), int(pred.sp.max()) + 1
    count = np.bincount(pred.sp, minlength=S).astype(float)
    sp_prob = np.zeros((S, pred.prob.shape[1]))
    np.add.at(sp_prob, pred.sp, pred.prob)
    sp_prob /= np.maximum(count, 1)[:, None]
    sp_cls = sp_prob.argmax(1)
    sp_center = np.zeros((S, 3))
    np.add.at(sp_center, pred.sp, points)
    sp_center /= np.maximum(count, 1)[:, None]

    # Structure. Floor: floor superpoints near the lowest robust floor level (drops stray floor votes on furniture).
    out = np.zeros(n, dtype=np.int64)
    labels = {}
    h = points @ up
    is_floor = sp_cls == FLOOR
    if is_floor.any():
        floor_h = np.median(h[is_floor[pred.sp]])
        is_floor &= np.abs(sp_center @ up - floor_h) < cfg["floor_tolerance"]
        labels[FLOOR_ID] = "floor"
    else:
        floor_h = np.percentile(h, 1)
    is_wall = sp_cls == WALL
    if is_wall.any():
        labels[WALL_ID] = "wall"
    # Ceiling: ScanNet-20 has no class for it; high, near-horizontal superpoints at the top of the room.
    top = np.percentile(h, 99.5)
    is_ceiling = (~is_floor & ~is_wall & (sp_center @ up > top - cfg["ceiling_band"])
                  & (sp_center @ up - floor_h > cfg["ceiling_min_height"]))
    if cfg["ceiling_band"] > 0:
        flat = np.zeros(S, bool)
        for s in np.flatnonzero(is_ceiling):
            pts = points[pred.sp == s]
            flat[s] = len(pts) >= 3 and np.ptp(pts @ up) < cfg["ceiling_band"]
        is_ceiling &= flat
        if is_ceiling.any():
            labels[CEILING_ID] = "ceiling"
    else:
        is_ceiling[:] = False
    structure = is_floor | is_wall | is_ceiling
    sp_id = np.zeros(S, dtype=np.int64)
    sp_id[is_floor], sp_id[is_wall], sp_id[is_ceiling] = FLOOR_ID, WALL_ID, CEILING_ID

    # Things: merge neighbouring superpoints of one class, most similar first (region means, lazily re-scored).
    feat = _normalize(pred.sp_feat.astype(float))
    thing = ~structure & (sp_cls != FLOOR) & (sp_cls != WALL)
    edges = superpoint_adjacency(points, pred.sp, cfg["adjacency_radius"])
    edges = edges[thing[edges[:, 0]] & thing[edges[:, 1]]]
    same = sp_cls[edges[:, 0]] == sp_cls[edges[:, 1]]
    uf = _UnionFind(S)
    rsum = feat * count[:, None]              # region feature sums (vertex-weighted)
    rdir = feat.copy()                        # unit mean direction of each region
    rcount = count.copy()
    rcls = sp_cls.copy()
    nbrs = [set() for _ in range(S)]
    for a, b in edges.tolist():
        nbrs[a].add(b)
        nbrs[b].add(a)
    sim = lambda a, b: float(rdir[a] @ rdir[b])
    s0 = np.einsum("ij,ij->i", feat[edges[:, 0]], feat[edges[:, 1]])
    heap = [(-s, a, b) for s, (a, b) in zip(s0[same].tolist(), edges[same].tolist())]
    heapq.heapify(heap)
    thr = cfg["feat_thresh"]
    while heap:
        s, a, b = heapq.heappop(heap)
        a, b = uf.find(a), uf.find(b)
        if a == b or rcls[a] != rcls[b]:
            continue
        cur = sim(a, b)
        if cur < -s - 1e-9:                   # stale score: push back with the current one
            if cur >= thr:
                heapq.heappush(heap, (-cur, a, b))
            continue
        if cur < thr:
            break                             # everything left in the heap is no better
        if rcount[a] < rcount[b]:
            a, b = b, a
        uf.p[b] = a
        rsum[a] += rsum[b]
        rdir[a] = rsum[a] / max(np.linalg.norm(rsum[a]), 1e-8)
        rcount[a] += rcount[b]
        nbrs[a] |= nbrs[b]
        for c in list(nbrs[a]):
            c = uf.find(c)
            if c != a and rcls[c] == rcls[a]:
                heapq.heappush(heap, (-sim(a, c), a, c))

    # Small regions join their most similar neighbouring region (any object class) or are dropped.
    roots = np.array([uf.find(s) for s in range(S)])
    region_size = np.bincount(roots, weights=count, minlength=S)
    for r in np.unique(roots[thing]):
        if region_size[r] >= cfg["min_points"]:
            continue
        cand = {uf.find(c) for c in nbrs[r]} - {r}
        cand = [c for c in cand if region_size[c] >= cfg["min_points"]]
        if cand:
            c = max(cand, key=lambda c: sim(r, c))
            if sim(r, c) >= cfg["small_merge_thresh"]:
                uf.p[r] = c
                rsum[c] += rsum[r]
                rdir[c] = rsum[c] / max(np.linalg.norm(rsum[c]), 1e-8)
                rcount[c] += rcount[r]
                region_size[c] += region_size[r]
    roots = np.array([uf.find(s) for s in range(S)])

    next_id = FIRST_OBJECT_ID
    for r in np.unique(roots[thing]):
        members = thing & (roots == r)
        if count[members].sum() < cfg["min_points"]:
            continue
        sp_id[members] = next_id
        p = (sp_prob[members] * count[members, None]).sum(0)
        labels[next_id] = CLASS_NAMES[int(p.argmax())]
        next_id += 1
    out = sp_id[pred.sp]
    labels = {i: l for i, l in labels.items() if (out == i).any()}
    return out, labels


def vertex_class_labels(pred):
    """Most likely ScanNet-20 class name per vertex."""
    return np.asarray(CLASS_NAMES)[pred.prob.argmax(1)]


def relabel_gt_instances(gt_ids, pred):
    """Ground-truth instances, each named by the most common Utonia class among its vertices (label-noise ablation)."""
    labels = {}
    cls = pred.prob.argmax(1)
    for i in np.unique(gt_ids):
        if i == 0:
            continue
        labels[int(i)] = CLASS_NAMES[int(np.bincount(cls[gt_ids == i], minlength=20).argmax())]
    return labels


def apply_segmentation(scan, mode, seg_cfg):
    """Scan with its instance ids/labels replaced according to `mode`; the ground truth is kept in gt_* fields.

    mode: "gt" (unchanged), "gt_inst_pred_label" (GT instances, Utonia class names), "pred" (Utonia grouping).
    Must be called in the scan's own (gravity-aligned) frame, i.e. before the protocol's random transform.
    """
    scan = replace(scan, gt_object_ids=scan.object_ids, gt_labels=scan.labels)
    if mode == "gt":
        return scan, 0.0
    pred = load_prediction(seg_cfg["pred_dir"], scan.scan_id)
    if mode == "gt_inst_pred_label":
        labels = relabel_gt_instances(scan.object_ids, pred)
        # structure keeps its ground-truth role so only the object labels change
        for i, l in scan.labels.items():
            if l.lower().strip() in ("floor", "wall", "ceiling"):
                labels[i] = l
        return replace(scan, labels=labels, relationships=[]), pred.time_s
    if mode == "pred":
        import time
        t = time.perf_counter()
        ids, labels = group_instances(scan.points, pred, seg_cfg["grouping"])
        return replace(scan, object_ids=ids, labels=labels, relationships=[]), pred.time_s + time.perf_counter() - t
    raise ValueError(f"unknown segmentation mode {mode!r}")


def map_to_gt(pred_ids, gt_ids, min_share=0.5):
    """Predicted instance id -> ground-truth instance id holding at least `min_share` of its vertices (else 0)."""
    out = {}
    for i in np.unique(pred_ids):
        if i == 0:
            continue
        g = gt_ids[pred_ids == i]
        vals, cnt = np.unique(g, return_counts=True)
        k = cnt.argmax()
        out[int(i)] = int(vals[k]) if vals[k] != 0 and cnt[k] >= min_share * len(g) else 0
    return out
