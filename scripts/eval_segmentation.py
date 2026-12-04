"""Quality of the predicted segmentation against the 3RScan annotation, on every scan of a pairs file.

Instances (class-agnostic, over ground-truth objects = non-structure instances with >= graph.min_points vertices,
the objects our scene graphs are built from):
  AP@25 / AP@50   pooled over scans; a predicted instance's score is the mean top class probability of its vertices
  P / R / F1 @50  one-to-one matches at IoU >= 0.5
  mCov            mean over GT objects of the best IoU of any predicted instance
Semantics: per-vertex mIoU over the ScanNet-20 classes, GT from the per-vertex NYU40 ids in the annotated PLY.

usage: python scripts/eval_segmentation.py --config configs/full_val.yaml --out results/full_val_pred
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from plyfile import PlyData

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lifelong.config import load_config  # noqa: E402
from lifelong.data import LABEL_PLY, load_scan  # noqa: E402
from lifelong.graph import is_structure  # noqa: E402
from lifelong.protocol import load_pairs  # noqa: E402
from lifelong.segment import CLASS_NAMES, group_instances, load_prediction, nyu40_to_20  # noqa: E402


def iou_matrix(pred_ids, gt_ids, pred_list, gt_list):
    """IoU (P, G) between predicted and GT instances given per-vertex ids."""
    if not pred_list or not gt_list:
        return np.zeros((len(pred_list), len(gt_list)))
    pi = {p: k for k, p in enumerate(pred_list)}
    gi = {g: k for k, g in enumerate(gt_list)}
    inter = np.zeros((len(pred_list), len(gt_list)))
    mask = np.isin(pred_ids, pred_list) & np.isin(gt_ids, gt_list)
    rows = np.array([pi[p] for p in pred_ids[mask]], dtype=np.int64)
    cols = np.array([gi[g] for g in gt_ids[mask]], dtype=np.int64)
    np.add.at(inter, (rows, cols), 1)
    ps = np.array([(pred_ids == p).sum() for p in pred_list], float)
    gs = np.array([(gt_ids == g).sum() for g in gt_list], float)
    return inter / (ps[:, None] + gs[None, :] - inter)


def average_precision(scores, ious_per_pred, n_gt, thr):
    """Pooled AP: predictions over all scans sorted by score, greedy one-to-one matching at IoU >= thr."""
    order = np.argsort(-np.asarray(scores))
    used, tp = set(), []
    for k in order:
        scan, row = ious_per_pred[k]
        best, best_g = thr, None
        for g, v in row.items():
            if v >= best and (scan, g) not in used:
                best, best_g = v, g
        if best_g is None:
            tp.append(0)
        else:
            used.add((scan, best_g))
            tp.append(1)
    tp = np.asarray(tp, float)
    if n_gt == 0 or len(tp) == 0:
        return float("nan")
    ctp = np.cumsum(tp)
    prec, rec = ctp / np.arange(1, len(tp) + 1), ctp / n_gt
    prec = np.maximum.accumulate(prec[::-1])[::-1]            # precision envelope
    r_prev, ap = 0.0, 0.0
    for p, r in zip(prec, rec):
        ap += p * (r - r_prev)
        r_prev = r
    return float(ap)


def load_scan_nyu40(scan_dir):
    """Annotated scan plus its per-vertex NYU40 ids (both from the same PLY)."""
    nyu = np.asarray(PlyData.read(os.path.join(scan_dir, LABEL_PLY))["vertex"].data["NYU40"])
    return load_scan(scan_dir), nyu


def evaluate_scans(scan_dirs, seg_cfg, min_points, grouping=None, loader=load_scan_nyu40):
    """Instance + semantic metrics over scans; `grouping` overrides seg_cfg['grouping'] (for tuning)."""
    grouping = grouping or seg_cfg["grouping"]
    conf = np.zeros((20, 20), np.int64)
    scores, ious_per_pred, rows = [], [], []
    n_gt_total = 0
    for d in scan_dirs:
        scan, nyu = loader(d)
        pred = load_prediction(seg_cfg["pred_dir"], scan.scan_id)
        gt20, pr20 = nyu40_to_20(nyu), pred.prob.argmax(1)
        ok = gt20 >= 0
        np.add.at(conf, (gt20[ok], pr20[ok]), 1)

        ids, labels = group_instances(scan.points, pred, grouping)
        gt_ids = scan.object_ids
        gvals, gcnt = np.unique(gt_ids, return_counts=True)
        gt_list = [int(g) for g, c in zip(gvals, gcnt)
                   if g != 0 and c >= min_points and not is_structure(scan.labels.get(int(g), ""))]
        pred_list = [i for i, l in labels.items() if not is_structure(l)]
        pred_list = [i for i in pred_list if (ids == i).sum() >= min_points]
        M = iou_matrix(ids, gt_ids, pred_list, gt_list)
        top = pred.prob.max(1)
        for k, i in enumerate(pred_list):
            scores.append(float(top[ids == i].mean()))
            ious_per_pred.append((scan.scan_id, {g: float(M[k, j]) for j, g in enumerate(gt_list) if M[k, j] > 0}))
        n_gt_total += len(gt_list)
        # one-to-one matches at 0.5 (IoU > 0.5 is unique by construction)
        m50 = int((M >= 0.5).any(1).sum()) if M.size else 0
        cov = M.max(0) if M.size else np.zeros(len(gt_list))
        rows.append({"scan": scan.scan_id, "n_gt": len(gt_list), "n_pred": len(pred_list), "tp50": m50,
                     "cov_sum": float(cov.sum()), "time_s": pred.time_s})
    df = pd.DataFrame(rows)
    inter = np.diag(conf).astype(float)
    union = conf.sum(0) + conf.sum(1) - np.diag(conf)
    present = conf.sum(1) > 0
    ious = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    tp, npred, ngt = df["tp50"].sum(), df["n_pred"].sum(), df["n_gt"].sum()
    summary = {
        "scans": len(df), "gt_objects": int(ngt), "pred_objects": int(npred),
        "AP@25": 100 * average_precision(scores, ious_per_pred, n_gt_total, 0.25),
        "AP@50": 100 * average_precision(scores, ious_per_pred, n_gt_total, 0.5),
        "P@50": 100 * tp / max(npred, 1), "R@50": 100 * tp / max(ngt, 1),
        "F1@50": 200 * tp / max(npred + ngt, 1),
        "mCov": 100 * float(df["cov_sum"].sum() / max(ngt, 1)),
        "sem_mIoU": 100 * float(np.nanmean(ious[present])),
        "sem_acc": 100 * float(inter.sum() / max(conf.sum(), 1)),
        "seg_stage_time_s": float(df["time_s"].mean()),
    }
    per_class = {CLASS_NAMES[c]: 100 * float(ious[c]) for c in range(20) if present[c]}
    return summary, per_class, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full_val.yaml")
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    pairs = load_pairs(args.pairs or cfg["data"]["pairs"])
    scans = sorted({p["ref"] for p in pairs} | {p["rescan"] for p in pairs})
    dirs = [os.path.join(cfg["data"]["root"], s) for s in scans]
    summary, per_class, df = evaluate_scans(dirs, cfg["segmentation"], cfg["graph"]["min_points"])
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "segmentation_per_scan.csv"), index=False)
    with open(os.path.join(args.out, "segmentation_summary.json"), "w") as f:
        json.dump({"summary": summary, "per_class_iou": per_class, "grouping": cfg["segmentation"]["grouping"]}, f,
                  indent=1)
    table = pd.DataFrame([summary]).to_markdown(index=False, floatfmt=".1f")
    cls = pd.DataFrame([per_class]).to_markdown(index=False, floatfmt=".1f")
    with open(os.path.join(args.out, "segmentation.md"), "w") as f:
        f.write(f"# Predicted segmentation vs 3RScan annotation ({len(scans)} scans)\n\n"
                f"Instances: class-agnostic, GT = non-structure objects with >= {cfg['graph']['min_points']} "
                f"vertices. Semantics: ScanNet-20 per-vertex IoU (GT from NYU40).\n\n{table}\n\n"
                f"## Per-class semantic IoU\n\n{cls}\n")
    print(table)
    print(cls)


if __name__ == "__main__":
    main()
