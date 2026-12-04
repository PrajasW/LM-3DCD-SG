"""Choose the grouping thresholds of lifelong/segment.py on 3RScan *train* rooms only (tune_moved pairs, 40 rooms).

For every setting in the grid: class-agnostic instance quality on all scans of those pairs (AP@50, F1@50, mCov) and
relocalization success of Steps 1-3 on the pairs (same class required, and not). The validation split is never
touched. Writes <out>/grid.csv and prints the best settings by success@20cm/20deg (ties: AP@50).

usage: python scripts/tune_segmentation.py --out results/tune_seg
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per worker process
    os.environ.setdefault(_v, "1")
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lifelong.config import load_config  # noqa: E402
from lifelong.graph import build_graph  # noqa: E402
from lifelong.metrics import is_success, pose_errors  # noqa: E402
from lifelong.protocol import load_pairs  # noqa: E402
from lifelong.relocalize import relocalize  # noqa: E402
from lifelong.segment import apply_segmentation  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from eval_segmentation import evaluate_scans, load_scan_nyu40  # noqa: E402
from lifelong.transforms import apply  # noqa: E402

SPLITS = ("configs/tune_moved.yaml",)   # 40 train rooms, 78 pairs (the 6 dev rooms are among them)
GRID = {
    # -1: merge every same-class neighbour. "No merging" (1.01) was dropped: it leaves ~200 fragments per room and
    # Step 2's maximum clique over their candidates did not finish within an hour per setting.
    "feat_thresh": [-1.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95],
    "adjacency_radius": [0.03, 0.05, 0.1],
}


_SCANS = {}   # per worker process: the ASCII PLYs take ~1 s each to parse, so every scan is read once


def cached_scan(scan_dir):
    if scan_dir not in _SCANS:
        _SCANS[scan_dir] = load_scan_nyu40(scan_dir)
    return _SCANS[scan_dir]


def run_setting(args):
    pred_dir, grouping = args
    seg = {"pred_dir": pred_dir, "grouping": grouping}
    row = dict(grouping)
    dirs, all_pairs = [], []
    for c in SPLITS:
        cfg = load_config(c)
        pairs = load_pairs(cfg["data"]["pairs"])
        all_pairs += [(cfg, p) for p in pairs]
        dirs += [os.path.join(cfg["data"]["root"], s) for s in sorted({p["ref"] for p in pairs} | {p["rescan"] for p in pairs})]
    summary, _, _ = evaluate_scans(dirs, seg, 50, loader=cached_scan)
    row.update({k: summary[k] for k in ("AP@25", "AP@50", "F1@50", "mCov", "pred_objects", "gt_objects")})
    cache = {}

    def segmented(root, scan_id):   # grouped once per setting, in the scan's own frame (as load_pair_scans does)
        if scan_id not in cache:
            cache[scan_id] = apply_segmentation(cached_scan(os.path.join(root, scan_id))[0], "pred", seg)[0]
        return cache[scan_id]

    for same in (True, False):
        ok = 0
        for cfg, pair in all_pairs:
            cfg = json.loads(json.dumps(cfg))
            cfg["candidates"]["require_same_class"] = same
            ref = segmented(cfg["data"]["root"], pair["ref"])
            new = segmented(cfg["data"]["root"], pair["rescan"])
            new = replace(new, points=apply(pair["T_rand"], new.points))
            res = relocalize(build_graph(ref, 50), build_graph(new, 50), cfg)
            ok += bool(res.success and is_success(pose_errors(res.T, np.asarray(pair["T_gt"])), 0.2, 20))
        row[f"succ20_{'same' if same else 'any'}"] = 100 * ok / len(all_pairs)
    row["pairs"] = len(all_pairs)
    print(json.dumps(row), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="data/pred_seg/utonia")
    ap.add_argument("--out", default="results/tune_seg")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N settings (timing test)")
    args = ap.parse_args()
    base = load_config("configs/default.yaml")["segmentation"]["grouping"]
    settings = [dict(base, **dict(zip(GRID, v))) for v in itertools.product(*GRID.values())][: args.limit]
    t0 = time.time()
    # spawn, not fork: forking a parent that already runs BLAS/igraph threads deadlocked the workers
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(run_setting, [(args.pred_dir, s) for s in settings]))
    print(f"{len(settings)} settings in {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows).sort_values(["succ20_same", "AP@50"], ascending=False)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, f"grid_{os.path.basename(os.path.normpath(args.pred_dir))}.csv"), index=False)
    cols = list(GRID) + ["AP@50", "F1@50", "mCov", "pred_objects", "succ20_same", "succ20_any"]
    print(df[cols].to_markdown(index=False, floatfmt=".1f"))


if __name__ == "__main__":
    main()
