import os
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lifelong.data import Scan  # noqa: E402
from lifelong.graph import build_graph  # noqa: E402
from lifelong.segment import CLASS_NAMES, Prediction, group_instances, map_to_gt, nyu40_to_20  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")))
C = {n: i for i, n in enumerate(CLASS_NAMES)}


def grid(rng, n, lo, hi):
    return rng.uniform(lo, hi, size=(n, 3))


def scene(rng):
    """Floor, a wall, a ceiling, two chairs 1 m apart and a table touching the first chair; 4 superpoints per box."""
    parts = []   # (points, class, feature direction, gt id)
    parts.append((grid(rng, 3000, [0, 0, 0], [5, 5, 0.005]), C["floor"], 0, 1))
    parts.append((grid(rng, 2000, [0, 0, 0], [5, 0.005, 2.6]), C["wall"], 1, 2))
    parts.append((grid(rng, 3000, [0, 0, 2.6], [5, 5, 2.605]), C["otherfurniture"], 2, 3))
    for gid, lo, hi, cls, d in ((10, [1, 1, 0], [1.5, 1.5, 0.9], "chair", 3), (11, [2.5, 1, 0], [3, 1.5, 0.9], "chair", 3),
                                (12, [1.5, 1, 0], [2.2, 1.8, 0.75], "table", 4)):
        p = grid(rng, 800, lo, hi)
        parts.append((p, C[cls], d, gid))
    pts, prob, sp, feat, gt = [], [], [], [], []
    s = 0
    for p, cls, d, gid in parts:
        q = np.zeros(20)
        q[cls] = 0.9
        q += 0.1 / 20
        # split each part into 4 superpoints by x/y quadrant
        mx, my = np.median(p[:, 0]), np.median(p[:, 1])
        quad = (p[:, 0] > mx).astype(int) * 2 + (p[:, 1] > my)
        for k in range(4):
            m = quad == k
            pts.append(p[m])
            prob.append(np.tile(q, (m.sum(), 1)))
            sp.append(np.full(m.sum(), s))
            f = np.zeros(8)
            f[d] = 1.0
            feat.append(f + 0.05 * rng.normal(size=8))
            gt.append(np.full(m.sum(), gid))
            s += 1
    pred = Prediction(np.concatenate(prob), np.concatenate(sp), np.stack(feat), 0.0)
    return np.concatenate(pts), pred, np.concatenate(gt)


def test_grouping_separates_objects_and_finds_structure():
    rng = np.random.default_rng(0)
    pts, pred, gt = scene(rng)
    cfg = dict(CFG["segmentation"]["grouping"], adjacency_radius=0.1)
    ids, labels = group_instances(pts, pred, cfg)
    assert sorted(l for l in labels.values() if l in ("floor", "wall", "ceiling")) == ["ceiling", "floor", "wall"]
    objects = {i: l for i, l in labels.items() if l not in ("floor", "wall", "ceiling")}
    assert sorted(objects.values()) == ["chair", "chair", "table"]
    m = map_to_gt(ids, gt)
    assert sorted(m[i] for i in objects) == [10, 11, 12]
    # the ceiling (predicted "otherfurniture") is structure, so the graph has exactly the three objects
    g = build_graph(Scan("s", pts, np.zeros_like(pts, dtype=np.uint8), ids, labels), CFG["graph"]["min_points"])
    assert len(g.objects) == 3 and g.floor_normal is not None and abs(g.floor_normal[2]) > 0.99


def test_feature_threshold_splits_dissimilar_regions():
    rng = np.random.default_rng(1)
    pts, pred, gt = scene(rng)
    # make two superpoints of the table look like something else: with a high threshold they stay apart
    t = np.flatnonzero(np.isin(np.arange(pred.sp_feat.shape[0]), np.unique(pred.sp[gt == 12])))
    pred.sp_feat[t[:2]] = np.eye(8)[7]
    cfg = dict(CFG["segmentation"]["grouping"], adjacency_radius=0.1, small_merge_thresh=1.1)
    _, labels = group_instances(pts, pred, cfg)
    assert sum(l == "table" for l in labels.values()) == 2


def test_nyu40_mapping():
    assert list(nyu40_to_20([1, 2, 39, 22, 0, 40])) == [0, 1, 19, -1, -1, -1]


def test_runtime_accounting():
    from lifelong.metrics import runtime_accounting
    t = runtime_accounting(seg_map=1.5, seg_new=1.4, graph_map=0.1, graph_new=0.09, steps=0.13)
    assert t["time_pair_s"] == pytest.approx(3.22) and t["time_online_s"] == pytest.approx(1.62)
    assert t["time_pair_s"] >= t["time_online_s"] >= 0.13
    gt = runtime_accounting(0.0, 0.0, 0.1, 0.09, 0.13)          # given segments: no segmentation cost
    assert gt["time_pair_s"] == pytest.approx(0.32)
