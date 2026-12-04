"""Figures for Step 4 (objects that moved), from <results>/moved_objects.csv and an example pair.

  python scripts/make_figures_moved.py --config configs/full_val.yaml --results results/full_val

Writes report/figures/moved_*.pdf and docs/img/moved_*.png.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from lifelong.config import load_config  # noqa: E402
from lifelong.data import SSG3D, Meta3RScan  # noqa: E402
from lifelong.graph import build_graph  # noqa: E402
from lifelong.moved import detect_moved  # noqa: E402
from lifelong.protocol import load_pair_scans, load_pairs  # noqa: E402
from lifelong.relocalize import relocalize  # noqa: E402
from lifelong.transforms import apply  # noqa: E402
from make_figures import GRID, INK, MUTED, floor_frame  # noqa: E402  (shared rcParams and palette)
from evaluate_moved import MISS_KINDS, fate  # noqa: E402
from run_moved import ground_truth  # noqa: E402

OUT_PDF, OUT_PNG = "report/figures", "docs/img"
# Validated categorical order (slots 1-4); "ours" keeps the blue it has in every Phase-1 figure.
METHODS = [("ours", "Ours (Step 4)", "#2a78d6"), ("ours_gtpose", "Ours, GT pose", "#eb6834"),
           ("ours_singles", "Ours, no groups", "#1baf7a"), ("ours_noverify", "Ours, no static check", "#eda100"),
           ("nearest", "Nearest centroid", "#e87ba4")]
BINS = [0, 0.05, 0.10, 0.20, 0.50, 1.0, 4.0]
BIN_LABELS = ["<5", "5–10", "10–20", "20–50", "50–100", ">100"]


def save(fig, name):
    os.makedirs(OUT_PDF, exist_ok=True), os.makedirs(OUT_PNG, exist_ok=True)
    fig.savefig(os.path.join(OUT_PDF, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_PNG, f"{name}.png"), dpi=200)
    plt.close(fig)
    print("->", os.path.join(OUT_PDF, f"{name}.pdf"), "+ png")


def tp_mask(d):
    return (d["pred"] == "moved") & (d["gt"] == "moved") & d["correct_id"]


def fig_recall_by_displacement(d, min_disp):
    """Top: how far annotated objects moved. Bottom: share of them found, per displacement bin."""
    mv = d[d["gt"] == "moved"].copy()
    mv["bin"] = pd.cut(mv.gt_disp, BINS, right=False, labels=BIN_LABELS)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
    n = mv[mv.method == "ours"].groupby("bin", observed=False).size()
    x = np.arange(len(BIN_LABELS))
    ax0.bar(x, n.values, width=0.72, color="#a8a69f", edgecolor="white", lw=1.0)
    for xi, v in zip(x, n.values):
        ax0.annotate(str(v), (xi, v), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                     fontsize=6.3, color=INK)
    ax0.set_ylabel("annotated\nmoves")
    ax0.set_ylim(0, n.max() * 1.25)
    ax0.grid(axis="x", visible=False)
    for key, label, col in METHODS:
        g = mv[mv.method == key]
        if g.empty:
            continue
        r = 100 * tp_mask(g).groupby(g["bin"], observed=False).mean()
        ax1.plot(x, r.values, color=col, lw=2.0 if key == "ours" else 1.2, marker="o", ms=4,
                 markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=4 if key == "ours" else 3)
    thr = BINS.index(min_disp) - 0.5
    for ax in (ax0, ax1):
        ax.axvline(thr, color=MUTED, lw=0.7, ls="--", zorder=0)
    ax1.annotate(f"detection threshold\n{int(100 * min_disp)} cm", xy=(thr, 97), xytext=(-4, 0),
                 textcoords="offset points", ha="right", va="top", fontsize=6.3, color=MUTED)
    ax1.set_xticks(x, BIN_LABELS)
    ax1.set_xlabel("annotated displacement (cm)")
    ax1.set_ylabel("found, right instance (%)")
    ax1.set_ylim(0, 100)
    h, lab = ax1.get_legend_handles_labels()
    ax0.legend(h, lab, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.3)
    save(fig, "moved_recall")


def fig_outcomes(d):
    """What each method's 'moved' predictions are, against the annotations (stacked, one bar per method)."""
    # Palette slots 1-3 only (validated all-pairs); the remainder is neutral grey.
    parts = [("correct", "#2a78d6"), ("wrong instance", "#1baf7a"), ("annotated static", "#eb6834"),
             ("removed / not in visit", "#a8a69f")]
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    labels = []
    for y, (key, label, _) in enumerate(METHODS[::-1]):
        g = d[(d.method == key) & (d["pred"] == "moved")]
        tp = tp_mask(g)
        vals = [tp.sum(), ((g["gt"] == "moved") & ~tp).sum(), (g["gt"] == "static").sum(),
                g["gt"].isin(["deformed", "removed", "absent"]).sum()]
        left = 0
        for v, (_, col) in zip(vals, parts):
            if v:
                ax.barh(y, v, left=left, height=0.62, color=col, edgecolor="white", lw=1.0)
            left += v
        ax.annotate(f"{left}  ({100 * vals[0] / max(left, 1):.0f}% correct)", (left, y), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=6.3, color=INK)
        labels.append(label)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("objects predicted as moved (all pairs)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.3)
    ax.legend(handles=[Patch(color=col, label=lab) for lab, col in parts], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0), fontsize=6.3)
    save(fig, "moved_outcomes")


def fig_fates(d, min_disp):
    """Where the annotated moves above the threshold end up, per method (stacked, adjacent palette order)."""
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#a8a69f"]  # slots 1-5 in order, grey = no pose
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    labels = []
    for y, (key, label, _) in enumerate(METHODS[::-1]):
        g = d[(d.method == key) & (d["gt"] == "moved") & (d["gt_disp"] >= min_disp)]
        f = pd.Series(fate(g)).value_counts()
        left = 0
        for kind, col in zip(MISS_KINDS, cols):
            v = 100 * f.get(kind, 0) / len(g)
            if v:
                ax.barh(y, v, left=left, height=0.62, color=col, edgecolor="white", lw=1.0)
            left += v
        labels.append(label)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"annotated moves ≥{int(100 * min_disp)} cm (%), n={len(g)}")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=col, label=kind) for kind, col in zip(MISS_KINDS, cols)], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.35, 1.0), fontsize=6.0)
    save(fig, "moved_fates")


def fig_motion_error(d):
    """CDF of the object pose error (ADD-S) of correctly found moved objects."""
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    xs = np.linspace(0, 40, 400)
    for key, label, col in METHODS:
        g = d[(d.method == key) & tp_mask(d)]
        if g.empty:
            continue
        e = 100 * g["adds"].values
        ax.plot(xs, [100 * np.mean(e <= x) for x in xs], color=col, lw=2.0 if key == "ours" else 1.2,
                label=f"{label} (n={len(e)}, median {np.median(e):.1f} cm)")
    ax.axvline(10, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("object pose error ADD-S (cm)")
    ax.set_ylabel("correctly found moves (%)")
    ax.set_xlim(0, 40), ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right", fontsize=6.0)
    save(fig, "moved_motion_error")


def pick_example(d):
    """Relocalized pair with the most correct moves, preferring one with a group that moved together."""
    g = d[(d.method == "ours") & d.pose_ok].copy()
    g["tp"] = tp_mask(g)
    g["tp_group"] = g["tp"] & (g["group_size"].fillna(1) >= 2)
    s = g.groupby(["ref", "rescan"]).agg(tp=("tp", "sum"), tpg=("tp_group", "sum"),
                                         fp=("pred", lambda p: 0)).reset_index()
    fp = g[(g["pred"] == "moved") & ~g["tp"]].groupby(["ref", "rescan"]).size()
    s["fp"] = [fp.get((a, b), 0) for a, b in zip(s.ref, s.rescan)]
    s = s.sort_values(["tpg", "tp", "fp"], ascending=[False, False, True])
    return s.iloc[0][["ref", "rescan"]].tolist()


def fig_example(cfg, ref_id, rescan_id, min_disp):
    pair = next(p for p in load_pairs(cfg["data"]["pairs"]) if p["rescan"] == rescan_id)
    ref, new = load_pair_scans(pair, cfg["data"]["root"], SSG3D(cfg["data"]["meta"]))
    g1, g2 = build_graph(ref, cfg["graph"]["min_points"]), build_graph(new, cfg["graph"]["min_points"])
    reloc = relocalize(g1, g2, cfg)
    ch = detect_moved(g1, g2, reloc, cfg)
    gt = ground_truth(pair, Meta3RScan(cfg["data"]["meta"]), g1, g2)
    proj, rng = floor_frame(g1), np.random.default_rng(0)

    def sub(p, n=1500):
        return p[rng.choice(len(p), min(len(p), n), replace=False)]

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    bg = np.concatenate([g1.structure_points()] + [o.points for o in g1.objects.values()])
    ax.scatter(*proj(sub(bg, 40000)).T, s=0.15, c="#dcdad3", lw=0, rasterized=True)
    pred = {m.map_id: m for m in ch.moved}
    COL = {"tp": "#2a78d6", "fp": "#eb6834", "miss": "#1baf7a"}  # palette slots 1-3 (validated all-pairs)
    counts = {"tp": 0, "fp": 0, "miss": 0}
    for i, o in g1.objects.items():
        m, g = pred.get(i), gt[i]
        if m is not None:
            kind = "tp" if g["gt"] == "moved" and g["gt_new_id"] == m.new_id else "fp"
            new_pts = apply(reloc.T, g2.objects[m.new_id].points)
        elif g["gt"] == "moved" and g["gt_disp"] >= min_disp:
            kind, new_pts = "miss", apply(g["M_gt"], o.points)
        else:
            continue
        counts[kind] += 1
        old, newp = proj(sub(o.points)), proj(sub(new_pts))
        ax.scatter(*old.T, s=0.35, color=COL[kind], alpha=0.25, lw=0, rasterized=True)
        ax.scatter(*newp.T, s=0.35, color=COL[kind], lw=0, rasterized=True)
        a, b = proj(o.centroid), proj(new_pts.mean(0))
        ax.annotate("", xy=b, xytext=a, zorder=5, arrowprops=dict(
            arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7, ls="--" if kind == "miss" else "-"))
        if m is not None and m.group >= 0:
            ax.annotate(f"G{m.group + 1}", b, xytext=(3, 3), textcoords="offset points", fontsize=6, color=INK)
    for kind, lab in (("tp", "moved, found"), ("fp", "false alarm"), ("miss", f"moved ≥{int(100 * min_disp)} cm, missed")):
        ax.scatter([], [], s=12, color=COL[kind], label=f"{lab} ({counts[kind]})")
    ax.scatter([], [], s=12, color="#dcdad3", label="map")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.3)
    ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "moved_example")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full_val.yaml")
    ap.add_argument("--results", default="results/full_val")
    ap.add_argument("--example", default=None, help="rescan id of the example pair (default: picked automatically)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = pd.read_csv(os.path.join(args.results, "moved_objects.csv"))
    min_disp = cfg["moved"]["min_displacement"]
    fig_recall_by_displacement(d, min_disp)
    fig_outcomes(d)
    fig_fates(d, min_disp)
    fig_motion_error(d)
    if args.example:
        ref_id = d[d.rescan == args.example].ref.iloc[0]
        rescan_id = args.example
    else:
        ref_id, rescan_id = pick_example(d)
    fig_example(cfg, ref_id, rescan_id, min_disp)


if __name__ == "__main__":
    main()
