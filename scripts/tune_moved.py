"""Choose the Step-4 options and thresholds on the tuning rooms (3RScan train split; never the validation pairs).

  python scripts/tune_moved.py --config configs/tune_moved.yaml

Graphs and relocalizations are computed once; every setting of the grid then reruns Step 4 only. Scored like
scripts/evaluate_moved.py: precision over all predicted moves (right instance), recall over annotated moves of at
least `moved.min_displacement`, on pairs where Step 3 returned a pose (a declined pair is a miss for every setting).
"""
import os

# Open3D's ICP runs on an OpenMP thread pool, which deadlocks in forked workers once the parent has used it (the
# cache below runs Step 3). One thread per process; the grid is parallel across processes instead.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import itertools  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from lifelong.config import load_config  # noqa: E402
from lifelong.data import SSG3D, Meta3RScan  # noqa: E402
from lifelong.graph import build_graph  # noqa: E402
from lifelong.moved import detect_moved  # noqa: E402
from lifelong.protocol import load_pair_scans, load_pairs  # noqa: E402
from lifelong.relocalize import relocalize  # noqa: E402
from run_moved import ground_truth  # noqa: E402

GRID = {
    "use_groups": [True, False],
    "verify_static": [False, True],
    "min_fitness": [0.4, 0.5, 0.6],
    "min_overlap_gain": [0.1, 0.2, 0.3],
}
CACHE = []


def score(setting):
    cfg = copy.deepcopy(BASE)
    use_groups = setting.pop("use_groups")
    cfg["moved"].update(setting)
    pred = tp = tp_big = 0
    for g1, g2, reloc, gt in CACHE:
        if not reloc.success:
            continue
        for m in detect_moved(g1, g2, reloc, cfg, use_groups=use_groups).moved:
            pred += 1
            g = gt[m.map_id]
            if g["gt"] == "moved" and g["gt_new_id"] == m.new_id:
                tp += 1
                tp_big += g["gt_disp"] >= cfg["moved"]["min_displacement"]
    n_big = sum(g["gt"] == "moved" and g["gt_disp"] >= cfg["moved"]["min_displacement"]
                for *_, gt in CACHE for g in gt.values())
    p, r = tp / max(pred, 1), tp_big / max(n_big, 1)
    return {"use_groups": use_groups, **setting, "pred": pred, "TP": tp, "precision": 100 * p,
            "recall_big": 100 * r, "F1": 200 * p * r / max(p + r, 1e-9)}


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tune_moved.yaml")
    ap.add_argument("--out", default="results/tune_moved/grid.csv")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    BASE = load_config(args.config)
    ssg, meta = SSG3D(BASE["data"]["meta"]), Meta3RScan(BASE["data"]["meta"])
    for p in tqdm(load_pairs(BASE["data"]["pairs"]), desc="graphs + Steps 1-3"):
        ref, new = load_pair_scans(p, BASE["data"]["root"], ssg)
        g1 = build_graph(ref, BASE["graph"]["min_points"])
        g2 = build_graph(new, BASE["graph"]["min_points"])
        CACHE.append((g1, g2, relocalize(g1, g2, BASE), ground_truth(p, meta, g1, g2)))
    n_big = sum(g["gt"] == "moved" and g["gt_disp"] >= BASE["moved"]["min_displacement"]
                for *_, gt in CACHE for g in gt.values())
    print(f"{len(CACHE)} pairs, {n_big} annotated moves >= {BASE['moved']['min_displacement']} m")
    settings = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    with Pool(args.workers) as pool:  # forked workers share the cache
        for row in tqdm(pool.imap_unordered(score, settings), total=len(settings), desc="grid"):
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.out, index=False)  # partial results survive an interruption
    df = pd.DataFrame(rows).sort_values("F1", ascending=False)
    df.to_csv(args.out, index=False)
    print(df.head(15).to_markdown(index=False, floatfmt=".1f"))
    print("->", args.out)


if __name__ == "__main__":
    main()
