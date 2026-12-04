"""README figure for our method with predicted segmentation (Utonia, Sonata, Concerto): success vs runtime, and where
the time goes.

Left: success at 20 cm / 20 deg against mean time per pair (log scale), zoomed to the 86-97% band; methods below it
(SGAligner, SG-PGM) are named in a note. Filled marker = per pair (both scans processed); hollow marker joined by a
line = online (map side cached). Right: stacked mean time per pair by stage (--stages-only: this panel alone).
Reads results/full_val_pred/per_pair.csv (scripts/evaluate.py); writes docs/img/runtime_predseg.png for the README, or
the final report's version with --out report/figures/final_runtime.pdf --ours-name Ours --gt-label "annotated seg."
--paper --stages-only.
usage: python scripts/make_figures_predseg.py --results results/full_val_pred
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from make_figures import GRID, INK, MUTED  # noqa: E402,F401  (also applies the shared rcParams)

ROWS = [  # key, label, colour, marker; our variants differ in marker as well as colour
    ("ours_gtseg", "Ours (GT segmentation)", "#1d4f91", "o"),
    ("ours_pred", "Ours + Utonia", "#2a78d6", "^"),
    ("ours_pred_sonata", "Ours + Sonata", "#6250d6", "v"),
    ("ours_pred_concerto", "Ours + Concerto", "#8fb7e8", "D"),
    ("fpfh_ransac", "FPFH + RANSAC", "#eb6834", "s"),
    ("fpfh_teaser", "FPFH + TEASER++", "#1baf7a", "s"),
    ("sgaligner", "SGAligner (GT graphs)", "#eda100", "P"),
    ("sgpgm", "SG-PGM (GT graphs)", "#e87ba4", "P"),
]
STAGES = [  # column(s), label, colour
    (["seg_time_map_s", "seg_time_new_s"], "segmentation (encoder + grouping)", "#2a78d6"),
    (["graph_time_map_s", "graph_time_new_s"], "scene graphs", "#8fb7e8"),
    (["steps12_s"], "Steps 1-2", "#6250d6"),
    (["pose_s"], "Step 3 (pose + ICP)", "#1d4f91"),
    (["prep_map_s", "prep_new_s"], "FPFH features", "#f2a07b"),
    (["match_s"], "global registration", "#eb6834"),
    (["icp_s"], "ICP", "#9c3d17"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/full_val_pred")
    ap.add_argument("--out", default="docs/img/runtime_predseg.png")
    ap.add_argument("--ours-name", default="Ours", help="name of our method in the labels")
    ap.add_argument("--gt-label", default="GT segmentation", help="label of the given-segmentation row")
    ap.add_argument("--paper", action="store_true", help="stage names of the final report instead of 'Step N'")
    ap.add_argument("--stages-only", action="store_true", help="only the right panel (time per stage)")
    args = ap.parse_args()
    paper = {"Steps 1-2": "candidates + static set", "Step 3 (pose + ICP)": "pose (Kabsch + ICP)"}
    stages = [(c, paper.get(n, n) if args.paper else n, col) for c, n, col in STAGES]
    rows = [(k, lab.replace("GT segmentation", args.gt_label).replace("Ours", args.ours_name), c, m)
            for k, lab, c, m in ROWS]
    d = pd.read_csv(os.path.join(args.results, "per_pair.csv"))
    if args.stages_only:
        fig, bx = plt.subplots(figsize=(5.0, 2.5))
    else:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
        success_panel(ax, d, rows)
    stage_panel(bx, d, rows, stages, ncol=3 if args.stages_only else 4)
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("->", args.out)


def success_panel(ax, d, rows):
    ylo, yhi = 86, 97
    off = []
    for key, label, col, mk in rows:
        g = d[d.method == key]
        if g.empty:
            continue
        y = 100 * g.succ_20cm_20deg.mean()
        if y < ylo:
            off.append(f"{label.split(' (')[0]} {y:.1f}% ({g.time_pair_s.mean():.1f} s)")
            continue
        x_pair = g.time_pair_s.mean()
        x_on = g.time_online_s.mean() if "time_online_s" in g and g.time_online_s.notna().any() else np.nan
        if np.isfinite(x_on) and abs(x_on - x_pair) > 1e-3:
            ax.plot([x_on, x_pair], [y, y], color=col, lw=1, zorder=2)
            ax.scatter(x_on, y, s=30, facecolor="white", edgecolor=col, lw=1.3, marker=mk, zorder=3)
        ax.scatter(x_pair, y, s=34, color=col, edgecolor="white", lw=1.0, marker=mk, zorder=4, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("mean time per pair (s)")
    ax.set_ylabel("succ. @ 20 cm / 20° (%)")
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(0.1, 10)
    ax.scatter([], [], s=30, facecolor="white", edgecolor=MUTED, lw=1.3, label="hollow: online (map cached)")
    ax.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    if off:
        ax.text(0.03, 0.04, "below the axis:\n" + "\n".join(off), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=5.5, color=MUTED)


def stage_panel(bx, d, rows, stages, ncol):
    keys = [k for k, *_ in rows[:6] if (d.method == k).any()]
    labels = [lab for k, lab, *_ in rows[:6] if k in keys]
    left = np.zeros(len(keys))
    for cols, name, col in stages:
        present = [c for c in cols if c in d]
        if not present:
            continue
        v = np.array([d[d.method == k][present].sum(axis=1, min_count=1).mean() for k in keys])
        v = np.nan_to_num(v)
        if not v.any():
            continue
        bx.barh(range(len(keys)), v, left=left, color=col, height=0.6, label=name, edgecolor="white", lw=0.8)
        left += v
    for i, tot in enumerate(left):
        bx.text(tot + 0.05, i, f"{tot:.2f} s", va="center", fontsize=6.5, color=INK)
    bx.set_yticks(range(len(keys)), labels)
    bx.invert_yaxis()
    bx.set_xlabel("mean time per pair, both scans (s)")
    bx.set_xlim(0, left.max() * 1.25)
    bx.grid(axis="y", visible=False)
    bx.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=ncol)


if __name__ == "__main__":
    main()
