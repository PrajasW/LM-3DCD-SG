"""Figures of the final report that the earlier figure scripts do not make (report/figures/final_*.pdf).

  final_segmentation.pdf  one validation reference scan, top-down in its own floor frame (axes along the room's
                          principal directions), segmented four ways: the 3RScan annotation and the three encoders
                          + grouping (configs/seg/<encoder>.yaml). --scan picks it; it must be a reference scan whose
                          pairs all four variants solve at 20 cm / 20 deg (the default was chosen among those for
                          legibility: compact room, separated furniture).
  final_curves.pdf        success vs threshold t (t cm and t deg): left, the random-transform run of
                          results/full_val_pred (all methods); right, the pre-aligned run of results/full_val.
  final_moved_fates.pdf   where the annotated moves >= 10 cm end up, per moved-object variant (results/full_val,
                          annotated segmentation); same data as moved_fates.pdf, with the paper's names.
The runtime figure comes from scripts/make_figures_predseg.py
(--out report/figures/final_runtime.pdf --ours-name Ours --gt-label "annotated seg." --paper).
usage: python scripts/make_figures_final.py
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from make_figures import GRID, INK, MUTED, floor_frame  # noqa: E402  (also applies the shared rcParams)
from lifelong.config import load_config  # noqa: E402
from lifelong.data import load_scan  # noqa: E402
from lifelong.graph import build_graph  # noqa: E402
from lifelong.segment import apply_segmentation  # noqa: E402

OUT = "report/figures"
NAME = "Ours"
ENCODERS = [("utonia", "Utonia"), ("sonata", "Sonata"), ("concerto", "Concerto")]
CURVES = [  # key, label, colour, line style, width (colours as in make_figures_predseg.py)
    ("ours_gtseg", f"{NAME} (annotated seg.)", "#1d4f91", "-", 2.0),
    ("ours_pred", f"{NAME} + Utonia", "#2a78d6", "-", 1.4),
    ("ours_pred_sonata", f"{NAME} + Sonata", "#6250d6", "-", 1.1),
    ("ours_pred_concerto", f"{NAME} + Concerto", "#8fb7e8", "-", 1.1),
    ("fpfh_ransac", "FPFH + RANSAC", "#eb6834", (0, (4, 2)), 1.1),
    ("fpfh_teaser", "FPFH + TEASER++", "#1baf7a", (0, (4, 2)), 1.1),
    ("sgaligner", "SGAligner", "#eda100", ":", 1.2),
    ("sgpgm", "SG-PGM", "#e87ba4", ":", 1.2),
]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("->", os.path.join(OUT, name))


def pick_scan(pp):
    s = pp[pp.method.isin(["ours_gtseg", "ours_pred", "ours_pred_sonata", "ours_pred_concerto"])]
    ok = s.groupby("ref").succ_20cm_20deg.all()
    return sorted(ok.index[ok])


def draw(ax, g, proj, title, seed=0):
    rng = np.random.default_rng(seed)
    s = g.structure_points()
    if len(s):
        s = s[rng.choice(len(s), min(len(s), 30000), replace=False)]
        ax.scatter(*proj(s).T, s=0.15, c="#d9d7cf", lw=0, rasterized=True)
    cmap = plt.get_cmap("tab20")
    order = rng.permutation(len(g.objects))   # neighbouring ids get unrelated colours
    for k, (i, o) in zip(order, g.objects.items()):
        p = o.points[rng.choice(len(o.points), min(len(o.points), 2500), replace=False)]
        ax.scatter(*proj(p).T, s=0.35, color=cmap(k % 20), lw=0, rasterized=True)
    ax.set_title(title, fontsize=7.5, pad=2)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def room_frame(g):
    """Floor-plane projection rotated so the room's principal directions are the plot axes."""
    proj = floor_frame(g)
    xy = proj(np.concatenate([g.structure_points()] + [o.points for o in g.objects.values()]))
    _, _, vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
    return lambda p: proj(p) @ vt.T


def fig_segmentation(cfg_val, pp, ref):
    root = cfg_val["data"]["root"]
    if ref not in pick_scan(pp):
        raise SystemExit(f"{ref}: not a reference scan whose pairs all four variants solve")
    scan = load_scan(os.path.join(root, ref))
    g_gt = build_graph(scan)
    proj = room_frame(g_gt)
    graphs = [(g_gt, f"annotation: {len(g_gt.objects)} objects")]
    for enc, name in ENCODERS:
        seg = load_config(f"configs/seg/{enc}.yaml")["segmentation"]
        s2, _ = apply_segmentation(scan, "pred", seg)
        g = build_graph(s2)
        graphs.append((g, f"{name}: {len(g.objects)} pieces"))
    print(f"segmentation example {ref}: " + "; ".join(t.replace(chr(10), " ") for _, t in graphs))
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.45))
    for ax, (g, title) in zip(axs, graphs):
        draw(ax, g, proj, title)
    save(fig, "final_segmentation.pdf")
    return ref


def fig_curves():
    # Drawn at about its printed size (0.57 of the text width, ~3.8 in) so its text prints at its nominal size.
    fig, axs = plt.subplots(1, 2, figsize=(3.95, 1.6), sharey=True)
    taus = np.linspace(0, 0.5, 101)
    for ax, path, title in ((axs[0], "results/full_val_pred/per_pair.csv", "Random rigid transform"),
                            (axs[1], "results/full_val/per_pair_aligned.csv", "Visit pre-aligned")):
        d = pd.read_csv(path)
        aligned = "aligned" in path
        for key, label, col, ls, lw in CURVES:
            g = d[d.method == ("ours" if aligned and key == "ours_gtseg" else key)]
            if g.empty:
                continue
            ok = [100 * np.mean(g.returned & (g.rte <= t) & (g.rre <= 100 * t)) for t in taus]
            ax.plot(100 * taus, ok, color=col, ls=ls, lw=lw, label=label, zorder=4 if key == "ours_gtseg" else 3)
        for t in (10, 20):
            ax.axvline(t, color=GRID, lw=0.8, zorder=0)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xlabel(r"threshold $t$ ($t$ cm and $t^\circ$)", fontsize=7, labelpad=1)
        ax.tick_params(labelsize=6.5, pad=1.5)
        ax.set_xlim(0, 50), ax.set_ylim(0, 100)
    axs[0].set_ylabel("pairs relocalized (%)", fontsize=7, labelpad=2)
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.06, -0.30), fontsize=6, ncol=3,
                  handlelength=1.8, handletextpad=0.4, columnspacing=0.9, labelspacing=0.2)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "final_curves.pdf")


def fig_moved_fates(min_disp=0.10):
    from matplotlib.patches import Patch
    from evaluate_moved import MISS_KINDS, fate
    names = {"unmatched (to Step 5)": "left unmatched"}
    methods = [("ours", NAME), ("ours_gtpose", f"{NAME}, true pose"), ("ours_singles", f"{NAME}, no groups"),
               ("ours_noverify", f"{NAME}, no static re-check"), ("nearest", "Nearest centroid")]
    d = pd.read_csv("results/full_val/moved_objects.csv")
    d["correct_id"] = d["correct_id"].astype(str) == "True"
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#a8a69f"]
    fig, ax = plt.subplots(figsize=(2.55, 1.95))  # tick labels and legend print at about their nominal size
    labels = []
    for y, (key, label) in enumerate(methods[::-1]):
        g = d[(d.method == key) & (d["gt"] == "moved") & (d["gt_disp"] >= min_disp)]
        if g.empty:
            raise SystemExit(f"no rows for method {key!r} in moved_objects.csv")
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
    ax.set_xlabel(f"annotated moves of at least {int(100 * min_disp)} cm (%), n={len(g)}", fontsize=7, loc="right")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=c, label=names.get(k, k)) for k, c in zip(MISS_KINDS, cols)], frameon=False,
              ncol=2, loc="lower center", bbox_to_anchor=(0.2, 1.0), fontsize=6.3, handlelength=1.2,
              columnspacing=1.0)
    save(fig, "final_moved_fates.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="43b8cae1-6678-2e38-9865-c19c07c25015", help="reference scan to segment")
    ap.add_argument("--only", nargs="+", choices=["segmentation", "curves", "fates"],
                    help="make only these figures (default: all)")
    args = ap.parse_args()
    if args.only:
        for name in args.only:
            {"curves": fig_curves, "fates": fig_moved_fates}.get(name, lambda: main_segmentation(args))()
        return
    main_segmentation(args)
    fig_curves()
    fig_moved_fates()


def main_segmentation(args):
    cfg = load_config("configs/full_val.yaml")
    pp = pd.read_csv("results/full_val_pred/per_pair.csv")
    ref = fig_segmentation(cfg, pp, args.scan)
    with open(os.path.join(OUT, "final_segmentation.json"), "w") as f:
        json.dump({"reference_scan": ref}, f)


if __name__ == "__main__":
    main()
