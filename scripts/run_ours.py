"""Run our relocalization (Steps 1-3) on every two-visit pair.

Writes results/ours.jsonl (with ICP refinement) and results/ours_centroid.jsonl (centroid-only ablation).
--seg picks the instance segmentation the scene graphs are built from: "gt" (3RScan annotation), "pred" (Utonia
features grouped into instances, lifelong/segment.py) or "gt_inst_pred_label" (GT instances named by Utonia's
classes). For predicted instances, static precision/recall map each instance to the GT instance holding most of it.
"""
import argparse
import os
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lifelong.config import load_config  # noqa: E402
from lifelong.data import SSG3D  # noqa: E402
from lifelong.graph import build_graph, is_structure  # noqa: E402
from lifelong.metrics import runtime_accounting, static_set_scores  # noqa: E402
from lifelong.protocol import ResultWriter, load_pair_scans, load_pairs  # noqa: E402
from lifelong.relocalize import relocalize  # noqa: E402
from lifelong.segment import apply_segmentation, map_to_gt  # noqa: E402


def gt_static_ids(ref, new, min_points):
    """Ground-truth object ids (non-structure, >= min_points vertices) present in both visits."""
    def objects(scan):
        ids, cnt = np.unique(scan.gt_object_ids, return_counts=True)
        return {int(i) for i, c in zip(ids, cnt)
                if i != 0 and c >= min_points and not is_structure(scan.gt_labels.get(int(i), ""))}
    return objects(ref) & objects(new)


def pred_static_scores(pairs_gt, gt_static):
    """Static P/R for predicted instances: a pair is right when both map to the same unchanged GT object."""
    hits = [g for g, h in pairs_gt if g == h and g in gt_static]
    p = len(hits) / len(pairs_gt) if pairs_gt else 0.0
    r = len(set(hits)) / len(gt_static) if gt_static else 0.0
    return p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--tag", default="", help="suffix for result files (e.g. _aligned)")
    ap.add_argument("--seg", default="gt", choices=["gt", "pred", "gt_inst_pred_label"])
    ap.add_argument("--name", default="", help="method-name suffix (e.g. _pred -> ours_pred.jsonl)")
    ap.add_argument("--any-class", action="store_true", help="Step 1 may match across classes (class_mismatch_cost)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pairs = load_pairs(args.pairs or cfg["data"]["pairs"])
    if args.any_class:
        cfg["candidates"]["require_same_class"] = False
    ssg = SSG3D(cfg["data"]["meta"])

    writers = {name: ResultWriter(os.path.join(args.out_dir, f"{name}{args.name}{args.tag}.jsonl"))
               for name in ("ours", "ours_centroid")}
    seg_time = {}

    def segment(scan):
        scan, seg_time[scan.scan_id] = apply_segmentation(scan, args.seg, cfg.get("segmentation"))
        return scan

    for pair in tqdm(pairs, desc=f"ours{args.name}"):
        ref, new = load_pair_scans(pair, cfg["data"]["root"], ssg, segment=None if args.seg == "gt" else segment)
        t = time.perf_counter()
        g_map = build_graph(ref, cfg["graph"]["min_points"])
        t_graph_map = time.perf_counter() - t
        g_new = build_graph(new, cfg["graph"]["min_points"])
        t_graph_new = time.perf_counter() - t - t_graph_map
        t_graph = t_graph_map + t_graph_new

        changed = set().union(*pair["changes"].values())
        if args.seg == "pred":
            gt_static = gt_static_ids(ref, new, cfg["graph"]["min_points"]) - changed
            m_ref, m_new = map_to_gt(ref.object_ids, ref.gt_object_ids), map_to_gt(new.object_ids, new.gt_object_ids)
        else:
            gt_static = (set(g_map.objects) & set(g_new.objects)) - changed
        # Runtime accounting (see README): per pair = segment both scans + both graphs + Steps 1-3, as the FPFH
        # baselines recompute both clouds' features every pair; online = the map was segmented once and is cached.
        # With --seg gt the segmentation is given (oracle) and costs 0.
        seg_map = 0.0 if args.seg == "gt" else seg_time[ref.scan_id]
        seg_new = 0.0 if args.seg == "gt" else seg_time[new.scan_id]
        extra = {"seg_time_map_s": seg_map, "seg_time_new_s": seg_new,
                 "graph_time_map_s": t_graph_map, "graph_time_new_s": t_graph_new}

        for name, refine in (("ours_centroid", False), ("ours", True)):
            res = relocalize(g_map, g_new, cfg, refine=refine)
            if args.seg == "pred":
                pairs_gt = [(m_ref.get(i, 0), m_new.get(j, 0)) for i, j in res.static_pairs]
                p, r = pred_static_scores(pairs_gt, gt_static)
            else:
                p, r = static_set_scores(res.static_pairs, gt_static)
            writers[name].write(
                pair, res.T, res.success, res.timings["total"],
                **runtime_accounting(seg_map, seg_new, t_graph_map, t_graph_new, res.timings["total"]),
                graph_time_s=t_graph, reason=res.reason, n_candidates=res.n_candidates,
                n_static=len(res.static_pairs), n_gt_static=len(gt_static),
                n_map_objects=len(g_map.objects), n_new_objects=len(g_new.objects),
                static_precision=p, static_recall=r, fitness=res.fitness, timings=res.timings,
                n_moved_groups=len(res.moved_groups), **extra,
            )
    for w in writers.values():
        w.close()


if __name__ == "__main__":
    main()
