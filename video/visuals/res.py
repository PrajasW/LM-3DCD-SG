"""Chapters 7-10: results, re-plotted for the screen straight from the result files."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import slides as SL
from visuals import common as C
from visuals import data as D

DEPENDS = ["common.py", "data.py", "seg.py"]
NAMES = {"ours_gtseg": "CLANKER, annotated", "ours_pred": "CLANKER + Utonia", "ours_pred_sonata": "CLANKER + Sonata",
         "ours_pred_concerto": "CLANKER + Concerto", "fpfh_ransac": "FPFH + RANSAC", "fpfh_teaser": "FPFH + TEASER++",
         "sgaligner": "SGAligner", "sgpgm": "SG-PGM"}
COL = {"ours_gtseg": "#1d4f91", "ours_pred": SL.BLUE, "ours_pred_sonata": SL.VIOLET, "ours_pred_concerto": "#5a9be0",
       "fpfh_ransac": SL.ORANGE, "fpfh_teaser": SL.GREEN, "sgaligner": SL.GOLD, "sgpgm": SL.PINK}
SOFT = {"blanket", "curtain", "cushion", "door", "flower", "flowers", "pillow", "plant", "shower door", "towel"}


def prepare():
    D.per_pair(), D.per_pair_aligned(), D.moved_objects(), C.example()
    consistency_residuals()
    from visuals import seg
    seg.seg_room()
    for e in ("utonia", "sonata", "concerto"):
        seg_ids(e)
        D.tuning_grid(e)
        seg.pieces(e)


def counts(method, df=None):
    d = D.per_pair() if df is None else df
    g = d[d.method == method]
    return dict(n=len(g), s20=int(g.succ_20cm_20deg.sum()), s10=int(g.succ_10cm_10deg.sum()),
                ret=int(g.returned.sum()), rr=int(g.rr.sum()))


def _p3(p, nd=3):
    """p-value rounded half up, as in the paper (0.0625 -> 0.063)."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(p)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def paired(a, b):
    """(only a, only b, exact McNemar p) from the result table."""
    t = D.md_table("results/full_val_pred/paired_tests.md")
    rows = [l for l in open(D.repo("results", "full_val_pred", "paired_tests.md")) if l.startswith("|")]
    for l in rows:
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) == 7 and {c[0], c[1]} == {a, b}:
            oa, ob = (int(c[3]), int(c[4])) if c[0] == a else (int(c[4]), int(c[3]))
            return oa, ob, float(c[6])
    del t
    raise KeyError((a, b))


def _hbars(S, methods, box=(520, 300, 1000, 580), metric="s20", highlight=(), shown=None, xmax=100, label_w=430,
           value_fmt=None):
    x, y, w, h = box
    ax = S.axes(x, y, w, h)
    n = len(methods)
    for k, m in enumerate(methods):
        yy = n - 1 - k
        vis = shown is None or m in shown
        c = counts(m)
        v = 100 * c[metric] / c["n"]
        col = COL[m] if vis else "none"
        ax.barh(yy, v if vis else 0, height=0.62, color=col, alpha=1.0 if (not highlight or m in highlight) else 0.35)
        ax.text(-1.5, yy, NAMES[m], ha="right", va="center", fontsize=SL.px(28), color=SL.DARK if vis else SL.FAINT,
                weight="bold" if m in highlight else "normal")
        if vis:
            txt = value_fmt(m, c, v) if value_fmt else f"{v:.1f}%  ({c[metric]}/{c['n']})"
            ax.text(v + 1, yy, txt, va="center", fontsize=SL.px(26), color=SL.INK)
    ax.set_xlim(0, xmax), ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([]), ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("visits relocalized within 20 cm / 20° (%)")
    return ax


# ------------------------------------------------------------------------------------------------ RQ1
RQ1 = ["ours_gtseg", "fpfh_ransac", "fpfh_teaser", "sgaligner", "sgpgm"]


def rq1(S, show):
    shown = {"ours": RQ1[:1], "dense": RQ1[:3]}.get(show, RQ1)
    _hbars(S, RQ1, box=(470, 430, 860, 450), shown=shown, highlight=("ours_gtseg",), xmax=122)
    if show in ("test", "infer"):
        oa, ob, p = paired("ours_gtseg", "fpfh_ransac")
        oa2, ob2, p2 = paired("ours_gtseg", "fpfh_teaser")
        S.text(1440, 905, "paired tests (McNemar)", size=29, color=SL.DARK, weight="bold", va="top")
        for k, (other, a_, b_, pp, verdict, col) in enumerate((
                ("FPFH + RANSAC", oa, ob, p, "RANSAC significantly better", SL.RED),
                ("FPFH + TEASER++", oa2, ob2, p2, "not significantly different", SL.MUTED))):
            y = 855 - k * 245
            S.root.add_patch(FancyBboxPatch((1420, y - 225), 450, 225, boxstyle="round,pad=0,rounding_size=16",
                                            fc=col + "10", ec=col, lw=2.5))
            S.text(1442, y - 16, f"vs {other}", size=27, color=SL.DARK, weight="bold", va="top")
            S.text(1442, y - 58, f"only CLANKER solves: {a_}\nonly {other.split('+ ')[1]} solves: {b_}", size=24,
                   color=SL.INK, va="top", linespacing=1.3)
            S.text(1442, y - 135, f"p = {_p3(pp)}" if pp < 0.1 else f"p = {_p3(pp, 2)}", size=30, color=col,
                   weight="bold", va="top")
            S.text(1442, y - 180, verdict, size=24, color=col, va="top", weight="bold")
    if show == "infer":
        S.callout(110, 215, 1750, 150, "what we infer",
                  "a few dozen object matches play in the same league as dense registration: slightly behind RANSAC, "
                  "far ahead of the learned aligners", size=27, color=SL.GREEN)


def wrong(S, show):
    ms = ["ours_gtseg", "fpfh_ransac", "fpfh_teaser", "sgaligner", "sgpgm"]
    ax = S.axes(520, 390, 1150, 470)
    for k, m in enumerate(ms):
        c = counts(m)
        yy = len(ms) - 1 - k
        ok, bad, dec = c["s20"], c["ret"] - c["s20"], c["n"] - c["ret"]
        parts = [(ok, SL.LIGHTBLUE, "relocalized"), (bad, SL.RED, "wrong pose"), (dec, SL.FAINT, "no pose")]
        x0 = 0
        for v, col, lab in parts:
            hl = (show >= 1 and lab == "wrong pose") or (show >= 2 and m == "ours_gtseg" and lab == "no pose")
            ax.barh(yy, v, left=x0, height=0.62, color=col, alpha=1.0 if (show == 0 or hl or lab == "relocalized")
                    else 0.55, edgecolor="white", lw=2)
            if v >= 4 and (lab != "relocalized"):
                ax.text(x0 + v / 2, yy, str(v), ha="center", va="center", fontsize=SL.px(26),
                        color="white" if lab == "wrong pose" else SL.INK, weight="bold")
            x0 += v
        if show >= 1:
            ax.text(112, yy, f"{bad} wrong", va="center", fontsize=SL.px(28), color=SL.RED, weight="bold")
        ax.text(-2, yy, NAMES[m], ha="right", va="center", fontsize=SL.px(28), color=SL.DARK,
                weight="bold" if m == "ours_gtseg" else "normal")
    ax.set_xlim(0, 110), ax.set_ylim(-0.6, len(ms) - 0.4)
    ax.set_yticks([]), ax.spines["left"].set_visible(False)
    ax.set_xlabel("visits (out of 110)")
    for k, (col, lab) in enumerate(((SL.LIGHTBLUE, "relocalized"), (SL.RED, "wrong pose: returned, but > 20 cm or > 20° off"),
                                    (SL.FAINT, "no pose (declined)"))):
        S.root.scatter([540 + k * 430], [915], s=380, c=col, marker="s")
        S.text(565 + k * 430, 915, lab.split(":")[0], size=26, va="center")
    if show >= 2:
        c = counts("ours_gtseg")
        S.callout(110, 215, 1750, 120, "CLANKER's failures",
                  f"{c['n'] - c['s20']} failures, of which {c['n'] - c['ret']} are declines: the robot knows it should "
                  "look again", size=28, color=SL.BLUE)


def aligned(S, show):
    ma = {"ours_gtseg": "ours", "fpfh_ransac": "fpfh_ransac", "fpfh_teaser": "fpfh_teaser", "sgaligner": "sgaligner",
          "sgpgm": "sgpgm"}
    da = D.per_pair_aligned()
    ax = S.axes(170, 265, 900, 640)
    vis = {"sgaligner", "sgpgm"} if show == 1 else ({"sgaligner", "sgpgm", "ours_gtseg", "fpfh_ransac", "fpfh_teaser"}
                                                     if show >= 2 else set())
    rows = []
    for m, ma_ in ma.items():
        if m in vis:
            rows.append((m, 100 * counts(ma_, da)["s20"] / 110, 100 * counts(m)["s20"] / 110))
    ya = _spread([a for _, a, _ in rows], 4.2)
    yr = _spread([r for _, _, r in rows], 4.2)
    for (m, a, r), la, lr in zip(rows, ya, yr):
        faint = m.startswith("fpfh")
        ax.plot([0, 1], [a, r], color=COL[m], lw=3 if faint else 5, alpha=0.4 if faint else 1, marker="o", ms=13)
        ax.text(-0.05, la, f"{a:.1f}", ha="right", va="center", fontsize=SL.px(25), color=COL[m])
        ax.text(1.05, lr, f"{r:.1f}  {NAMES[m]}", ha="left", va="center", fontsize=SL.px(25), color=COL[m],
                weight="bold" if not faint else "normal")
    ax.set_xlim(-0.25, 1.9), ax.set_ylim(20, 100)
    ax.set_xticks([0, 1], ["visits pre-aligned", "random transform"])
    ax.set_ylabel("relocalized within 20 cm / 20° (%)")
    if show == 0:
        S.text(1150, 800, "Same 110 pairs, run twice:", size=34, color=SL.DARK, weight="bold")
        S.bullets(["visits already aligned to the map (how the learned aligners were trained)",
                   "visits under the random transform"], x=1150, y=730, size=29, width=34)
    if show == 3:
        S.callout(1130, 420, 700, 330, "what we infer",
                  "consistent with networks that read object points in the given coordinates: they learned the frame "
                  "along with the objects. A method for revisits should be frame-invariant by construction.",
                  size=27, color=SL.GREEN)
    if show == 4:
        a = 100 * counts("ours", da)["s10"] / 110
        r = 100 * counts("ours_gtseg")["s10"] / 110
        S.text(1130, 880, "Strict threshold, 10 cm / 10°", size=32, color=SL.DARK, weight="bold", va="top")
        S.text(1130, 815, f"CLANKER: {a:.1f}% aligned → {r:.1f}% random", size=29, color=SL.INK, va="top")
        axl = S.canvas(1130, 300, 730, 440)
        o = np.array([50.0, 150.0])
        th = np.deg2rad(8)
        axl.scatter(*o, s=220, c=SL.INK, zorder=5)
        axl.text(o[0], o[1] - 28, "origin", ha="center", va="top", fontsize=SL.px(24), color=SL.INK)
        box = np.array([[-38, -28], [38, -28], [38, 28], [-38, 28], [-38, -28]], float)
        for cx, lab in ((210.0, "near"), (600.0, "far")):
            p = np.array([cx, 150.0])
            q = o + C.rot2(th) @ (p - o)
            axl.plot(*(box + p).T, color=SL.BLUE, lw=3)
            axl.plot(*(o + (C.rot2(th) @ (box + p - o).T).T).T, color=SL.ORANGE, lw=3)
            arc = np.array([o + C.rot2(t) @ (p - o) for t in np.linspace(0, th, 20)])
            axl.plot(*arc.T, color=SL.MUTED, lw=2, ls=(0, (2, 2)))
            axl.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=2.5, color=SL.RED,
                                                             mutation_scale=18))
            axl.text(cx, 95, lab, ha="center", va="top", fontsize=SL.px(26), color=SL.DARK, weight="bold")
        axl.plot([o[0], 640], [150, 150], color=SL.FAINT, lw=1.5, ls="--", zorder=0)
        axl.text(365, 400, "the same rotation error (exaggerated here)\nmoves a far scene by more centimetres",
                 ha="center", va="top", fontsize=SL.px(27), color=SL.INK)
        axl.text(250, 22, "true pose", color=SL.BLUE, fontsize=SL.px(25), weight="bold", ha="center")
        axl.text(470, 22, "estimated pose", color=SL.ORANGE, fontsize=SL.px(25), weight="bold", ha="center")


def _spread(vals, gap):
    """Label positions: the values pushed apart to at least `gap`, order kept."""
    v = np.asarray(vals, float)
    order = np.argsort(v)
    y = v[order].copy()
    for _ in range(50):
        for i in range(1, len(y)):
            if y[i] - y[i - 1] < gap:
                mid = (y[i] + y[i - 1]) / 2
                y[i - 1], y[i] = mid - gap / 2, mid + gap / 2
    out = np.empty_like(y)
    out[order] = y
    return out


@D.cached("consistency")
def consistency_residuals():
    from lifelong.candidates import candidate_matches
    from lifelong.graph import build_graph
    from lifelong.protocol import load_pair_scans
    import os
    cfg = D.cfg("full_val")
    good, bad = [], []
    cwd = os.getcwd()
    os.chdir(D.REPO)
    try:
        for p in D.pairs():
            ref, new = load_pair_scans(p, cfg["data"]["root"])
            g1, g2 = build_graph(ref, cfg["graph"]["min_points"]), build_graph(new, cfg["graph"]["min_points"])
            cands = candidate_matches(g1, g2, cfg["candidates"])
            if len(cands) < 2:
                continue
            changed = set().union(*p["changes"].values())
            c1 = np.stack([g1.objects[c.map_id].centroid for c in cands])
            c2 = np.stack([g2.objects[c.new_id].centroid for c in cands])
            r = np.array([max(g1.objects[c.map_id].radius, g2.objects[c.new_id].radius) for c in cands])
            d1 = np.linalg.norm(c1[:, None] - c1[None], axis=-1)
            d2 = np.linalg.norm(c2[:, None] - c2[None], axis=-1)
            tol = cfg["consistency"]["dist_eps"] + cfg["consistency"]["radius_beta"] * (r[:, None] + r[None])
            q = np.abs(d1 - d2) / tol
            ok = np.array([c.map_id == c.new_id and c.map_id not in changed for c in cands])
            iu = np.triu_indices(len(cands), 1)
            m = ok[:, None] & ok[None]
            mid = np.array([c.map_id for c in cands])
            nid = np.array([c.new_id for c in cands])
            distinct = (mid[:, None] != mid[None]) & (nid[:, None] != nid[None])
            good.append(q[iu][m[iu] & distinct[iu]])
            bad.append(q[iu][~m[iu] & distinct[iu]])
    finally:
        os.chdir(cwd)
    return np.concatenate(good), np.concatenate(bad)


def consistency(S, show):
    good, bad = consistency_residuals()
    ax = S.axes(190, 300, 1050, 560)
    bins = np.logspace(-2.5, 2.5, 41)
    ax.hist(bad, bins=bins, weights=np.full(len(bad), 100 / len(bad)), color=SL.ORANGE, alpha=0.8,
            edgecolor="white", lw=0.8, label=f"involves a wrong or moved match (n = {len(bad):,})")
    ax.hist(good, bins=bins, weights=np.full(len(good), 100 / len(good)), color=SL.BLUE, alpha=0.8,
            edgecolor="white", lw=0.8, label=f"both correct and static (n = {len(good):,})")
    ax.set_xscale("log")
    ax.set_xlabel("distance mismatch ÷ tolerance τ")
    ax.set_ylabel("share of candidate pairs (%)")
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.38)
    ax.legend(loc="upper left", fontsize=SL.px(24), frameon=False, ncol=1)
    if show >= 1:
        ax.axvline(1.0, color=SL.INK, lw=3, ls="--", ymax=1 / 1.38 * 1.02)
        ax.text(0.85, top * 1.06, "← accept", ha="right", fontsize=SL.px(28), weight="bold", color=SL.BLUE)
        ax.text(1.18, top * 1.06, "reject →", ha="left", fontsize=SL.px(28), weight="bold", color=SL.ORANGE)
        S.text(1320, 800, f"{100 * np.mean(good <= 1):.1f}%", size=70, color=SL.BLUE, weight="bold")
        S.text(1320, 715, "of the good pairs kept", size=29, color=SL.INK)
        S.text(1320, 620, f"{100 * np.mean(bad <= 1):.1f}%", size=70, color=SL.ORANGE, weight="bold")
        S.text(1320, 535, "of the bad pairs let through", size=29, color=SL.INK)
    if show >= 2:
        S.callout(1300, 230, 560, 250, "but the clique",
                  "a wrong match must pass the test against every member of S at once", size=28, color=SL.GOLD)


CURVE_M = ["ours_gtseg", "ours_pred", "ours_pred_sonata", "ours_pred_concerto", "fpfh_ransac", "fpfh_teaser",
           "sgaligner", "sgpgm"]


def curves(S, show):
    taus = np.linspace(0, 0.5, 101)
    for k, (df, title) in enumerate(((D.per_pair(), "random rigid transform"),
                                     (D.per_pair_aligned(), "visits pre-aligned"))):
        ax = S.axes(150 + k * 860, 345, 720, 520)
        for m in CURVE_M:
            key = "ours" if (k == 1 and m == "ours_gtseg") else m
            g = df[df.method == key]
            if g.empty:
                continue
            ls = "-" if m.startswith("ours") else ((0, (5, 2)) if m.startswith("fpfh") else ":")
            ok = [100 * np.mean(g.returned & (g.rte <= t) & (g.rre <= 100 * t)) for t in taus]
            ax.plot(100 * taus, ok, color=COL[m], ls=ls, lw=4 if m == "ours_gtseg" else 3, label=NAMES[m])
        ax.set_title(title, fontsize=SL.px(30), color=SL.DARK, weight="bold")
        ax.set_xlabel("threshold: τ cm and τ°")
        ax.set_ylim(0, 100), ax.set_xlim(0, 50)
        if k == 0:
            ax.set_ylabel("relocalized (%)")
        else:
            ax.legend(loc="lower right", fontsize=SL.px(21), ncol=1)
        if show >= 1:
            ax.axvline(20, color=SL.FAINT, lw=2)
    if show >= 1:
        S.text(960, 226, "strong methods rise steeply: median errors about 1° and 4 cm when they succeed", size=29,
               color=SL.DARK, ha="center", va="center", weight="bold")


# ------------------------------------------------------------------------------------------------ RQ2
RQ2 = ["ours_gtseg", "ours_pred", "ours_pred_sonata", "ours_pred_concerto", "fpfh_ransac", "fpfh_teaser"]


def rq2(S, show):
    if show <= 1:
        _hbars(S, RQ2, box=(520, 420, 1000, 480), highlight=("ours_pred", "ours_pred_sonata", "ours_pred_concerto"),
               xmax=125)
        if show == 1:
            oa, ob, p = paired("ours_pred", "ours_gtseg")
            S.callout(110, 215, 1750, 120, "Utonia vs annotation",
                      f"{oa} pairs only Utonia solves, {ob} only the annotation: p = {_p3(p)}, just above 0.05",
                      size=27, color=SL.ORANGE)
        return
    ms = ["ours_gtseg", "ours_pred", "ours_pred_sonata", "ours_pred_concerto"]
    cols = ["ours_gtseg", "ours_pred", "fpfh_ransac", "fpfh_teaser"]
    cell_w, cell_h, x0, y0 = 300, 100, 560, 860
    for j, c in enumerate(cols):
        S.text(x0 + (j + 0.5) * cell_w, y0 + 30, NAMES[c].replace("CLANKER, ", "").replace("CLANKER ", ""), size=26,
               color=SL.DARK, weight="bold", ha="center", va="bottom")
    for i, m in enumerate(ms):
        y = y0 - (i + 1) * cell_h
        S.text(x0 - 20, y + cell_h / 2, NAMES[m], size=27, color=SL.DARK, weight="bold", ha="right", va="center")
        for j, c in enumerate(cols):
            x = x0 + j * cell_w
            if m == c:
                S.root.add_patch(Rectangle((x + 4, y + 4), cell_w - 8, cell_h - 8, fc=SL.BAND_BG, ec="none"))
                continue
            oa, ob, p = paired(m, c)
            sig = p < 0.05
            S.root.add_patch(Rectangle((x + 4, y + 4), cell_w - 8, cell_h - 8, fc=(SL.ORANGE + "30") if sig else
                                       SL.BAND_BG, ec=SL.ORANGE if sig else "none", lw=2.5))
            S.text(x + cell_w / 2, y + cell_h / 2 + 14, f"{oa} vs {ob}", size=27, color=SL.INK, ha="center",
                   va="center")
            S.text(x + cell_w / 2, y + cell_h / 2 - 22, f"p = {_p3(p)}", size=24,
                   color=SL.ORANGE if sig else SL.MUTED, ha="center", va="center", weight="bold" if sig else "normal")
    S.text(560, 435, "row vs column: pairs only the row solves vs only the column; orange: p < 0.05", size=25,
           color=SL.MUTED)
    if show == 3:
        S.callout(110, 215, 1750, 150, "what we infer",
                  "no human annotation needed: a frozen encoder plus a simple grouping is enough. Caveat: 15 tests, "
                  "no correction for multiple comparisons.", size=27, color=SL.GREEN)


@D.cached("seg_ids")
def seg_ids(enc):
    import os
    import lifelong.segment as SG
    from visuals import seg
    R = seg.room()
    sid = seg._full_id(seg.ROOM)
    scan = D.scan(sid)
    c = D.cfg(f"seg/{enc}")["segmentation"]
    c = {**c, "pred_dir": os.path.join(D.REPO, c["pred_dir"])}
    s2, _ = SG.apply_segmentation(scan, "pred", c)
    return s2.object_ids[R["sel"]]


def segquality(S, show):
    from visuals import seg
    encs = [("Utonia", "utonia", "ours_pred"), ("Sonata", "sonata", "ours_pred_sonata"),
            ("Concerto", "concerto", "ours_pred_concerto")]
    if show == 1:
        R = seg.room()
        gt = R["gt"]
        struct = np.array([R["gt_labels"].get(int(i), "").lower() in ("floor", "wall", "ceiling", "") for i in gt])
        panels = [("annotation", gt, struct, R["n_gt"])] + [
            (name, seg_ids(e), seg_ids(e) < R["first"], seg.pieces(e)) for name, e, _ in encs]
        for k, (name, ids, st, n) in enumerate(panels):
            ax = seg._room_ax(S, R, 60 + k * 455, 300, 430, 560)
            seg._draw_ids(ax, R, ids, st, s=2.2)
            S.text(60 + k * 455 + 215, 285, f"{name}: {n}" + (" objects" if k == 0 else " pieces"), size=28,
                   color=SL.DARK, weight="bold", ha="center", va="top")
        return
    rows = []
    for name, e, m in encs:
        s = D.seg_summary(e)
        rows.append([name, f"{s['pred_objects'] / s['gt_objects']:.1f}", f"{s['AP@25']:.1f}", f"{s['AP@50']:.1f}",
                     f"{s['mCov']:.1f}", f"{s['sem_mIoU']:.1f}", f"{100 * counts(m)['s20'] / 110:.1f}"])
    bx = SL.table(S, 150, 860, ["encoder", "pieces per\nobject", "AP@25", "AP@50", "mCov", "mIoU",
                               "relocalized\n20 cm / 20°"], rows, [260, 230, 190, 190, 190, 190, 280], row_h=78,
                  size=32, header_size=25, highlight_cols=(3,) if show == 0 else (6,) if show == 2 else ())
    if show == 0:
        S.text(150, bx["bottom"] - 40, "instance scores out of 100, against the annotated objects", size=27,
               color=SL.MUTED, va="top")
    if show == 2:
        S.callout(150, 215, 1620, 160, "a puzzle",
                  "Utonia: best on every segmentation score, and best at relocalization. Sonata: the weakest "
                  "segmenter, but it relocalizes as well as Concerto.", size=28, color=SL.ORANGE)


CHOSEN = {"utonia": ("faces", 0.9, 0.05), "sonata": ("faces", 0.9, 0.03), "concerto": ("vertices", 0.9, 0.1)}


def overseg(S, show):
    from scipy.stats import spearmanr
    encs = [("Utonia", "utonia", SL.BLUE), ("Sonata", "sonata", SL.VIOLET), ("Concerto", "concerto", "#5a9be0")]
    if show == 2:
        return _graph_stats(S, show)
    ax = S.axes(170, 300, 1000, 580)
    for name, e, col in encs:
        g = D.tuning_grid(e)
        ax.scatter(g.ppo, g.succ20_same, s=110, c=col, alpha=0.75, ec="white", lw=1, label=name)
        hi = g["AP@50"] >= 25
        ax.scatter(g.ppo[hi], g.succ20_same[hi], s=260, facecolors="none", edgecolors=SL.RED, lw=2.5)
        inp, ft, rad = CHOSEN[e]
        ch = g[(g.input == inp) & np.isclose(g.feat_thresh, ft) & np.isclose(g.adjacency_radius, rad)]
        ax.scatter(ch.ppo, ch.succ20_same, s=520, marker="*", c=col, ec=SL.INK, lw=1.5, zorder=5)
    ax.set_xlabel("pieces per annotated object")
    ax.set_ylabel("relocalized on training pairs (%)")
    ax.legend(loc="lower right", fontsize=SL.px(24))
    S.root.scatter([1250], [860], s=500, marker="*", c=SL.MUTED, ec=SL.INK), S.text(1280, 860, "chosen setting",
                                                                                     size=27, va="center")
    S.root.scatter([1250], [810], s=300, facecolors="none", edgecolors=SL.RED, lw=2.5)
    S.text(1280, 810, "best segmentation (AP@50 ≥ 25)", size=27, va="center")
    chosen = []
    for name, e, col in encs:
        g = D.tuning_grid(e)
        inp, ft, rad = CHOSEN[e]
        chosen += list(g[(g.input == inp) & np.isclose(g.feat_thresh, ft) & np.isclose(g.adjacency_radius, rad)]
                       .succ20_same)
    if show == 3:
        S.callout(1220, 300, 640, 440, "a word of caution",
                  "the dots are related settings of one method, not a controlled experiment: evidence, not proof, "
                  "that over-segmentation helps. The reason was not tested in isolation.", size=31, color=SL.ORANGE)
    elif show >= 1:
        y = 700
        for name, e, col in encs:
            g = D.tuning_grid(e)
            rho = spearmanr(g.ppo, g.succ20_same).correlation
            S.text(1250, y, f"{name}: rank correlation {rho:.2f}", size=28, color=col, weight="bold")
            y -= 55
        best_seg = max(D.tuning_grid(e)[D.tuning_grid(e)["AP@50"] >= 25].succ20_same.max() for _, e, _ in encs)
        ch = "/".join(sorted({f"{c:.1f}" for c in chosen}))
        S.text(1250, 480, f"best-segmenting settings: at most {best_seg:.1f}%\nchosen settings: {ch}%", size=29,
               color=SL.DARK, va="top")


def _graph_stats(S, show):
    d = D.per_pair()
    ms = ["ours_gtseg", "ours_pred", "ours_pred_sonata", "ours_pred_concerto"]
    if show == 2:
        ax = S.axes(170, 330, 900, 520)
        v = [d[d.method == m].n_static.mean() for m in ms]
        ax.bar(range(4), v, color=[COL[m] for m in ms], width=0.65)
        for k, x in enumerate(v):
            ax.text(k, x + 0.3, f"{x:.1f}", ha="center", fontsize=SL.px(28), weight="bold", color=SL.INK)
        ax.set_xticks(range(4), ["annotated", "Utonia", "Sonata", "Concerto"])
        ax.set_ylabel("static set size |S| (mean)")
        S.callout(1150, 420, 700, 380, "a likely reason",
                  "relocalization needs pieces cut the same way in both visits, not whole objects. A couch in three "
                  "consistent parts gives three good matches instead of one.", size=28, color=SL.BLUE)


def rq2more(S, show):
    d = D.per_pair()
    if show == 0:
        ms = ["ours_gtseg", "ours_pred", "ours_pred_sonata", "ours_pred_concerto"]
        ax = S.axes(220, 320, 1150, 540)
        for k, m in enumerate(ms):
            cen = 100 * counts(m.replace("ours_", "ours_centroid_"))["s20"] / 110
            full = 100 * counts(m)["s20"] / 110
            ax.bar(k - 0.18, cen, width=0.34, color=COL[m], alpha=0.4)
            ax.bar(k + 0.18, full, width=0.34, color=COL[m])
            ax.text(k - 0.18, cen + 1, f"{cen:.1f}", ha="center", fontsize=SL.px(24))
            ax.text(k + 0.18, full + 1, f"{full:.1f}", ha="center", fontsize=SL.px(24), weight="bold")
        ax.set_xticks(range(4), ["annotated", "Utonia", "Sonata", "Concerto"])
        ax.set_ylim(50, 100)
        ax.set_ylabel("relocalized, 20 cm / 20° (%)")
        S.root.add_patch(Rectangle((1420, 830), 40, 30, fc=SL.BLUE, alpha=0.4))
        S.text(1475, 845, "centres only, no ICP", size=27, va="center")
        S.root.add_patch(Rectangle((1420, 780), 40, 30, fc=SL.BLUE))
        S.text(1475, 795, "with ICP", size=27, va="center")
        S.text(1420, 700, "a piece's centre depends\non how the object was cut:\nICP matters more", size=28,
               color=SL.DARK, va="top")
        return
    a = counts("ours_gtseg")["s20"]
    b = counts("ours_gtinst_predlbl")["s20"]
    oa, ob, p = paired("ours_gtinst_predlbl", "ours_gtseg")
    _bar_pair(S, 200, "annotated objects,\nannotated labels", a, "annotated objects,\nUtonia's labels", b,
              f"{ob} lost, {oa} gained: p = {_p3(p)}", show == 1)
    if show == 2:
        u = counts("ours_pred")["s20"]
        x = counts("ours_pred_anyclass")["s20"]
        oa, ob, _ = paired("ours_pred_anyclass", "ours_pred")
        _bar_pair(S, 1010, "Utonia, same class\nrequired", u, "Utonia, any class\n(with a penalty)", x,
                  f"{oa} gained, {ob} lost: identical", True)


def _bar_pair(S, x, la, a, lb, b, note, on):
    ax = S.axes(x + 120, 380, 560, 460)
    ax.bar([0, 1], [100 * a / 110, 100 * b / 110], color=[SL.BLUE, SL.ORANGE], width=0.6, alpha=1 if on else 0.5)
    for k, v in enumerate((a, b)):
        ax.text(k, 100 * v / 110 + 1, f"{100 * v / 110:.1f}%", ha="center", fontsize=SL.px(28), weight="bold")
    ax.set_xticks([0, 1], [la, lb], fontsize=SL.px(22))
    ax.set_ylim(50, 100)
    S.text(x + 400, 300, note, size=29, color=SL.DARK, weight="bold", ha="center", va="top")


# ------------------------------------------------------------------------------------------------ RQ3
def _runtime():
    rows = [l for l in open(D.repo("results", "full_val_pred", "runtime_breakdown.md")) if l.startswith("|")]
    head = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    out = {}
    for l in rows[2:]:
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        out[c[0]] = {h: (float(v) if v not in ("-", "") else 0.0) for h, v in zip(head[1:], c[1:])}
    return out


def runtime(S, show):
    R = _runtime()
    online = show == 3
    ms = ["ours_gtseg", "ours_pred", "ours_pred_sonata", "ours_pred_concerto", "fpfh_ransac", "fpfh_teaser"]
    if show == 0:
        ms = ["ours_gtseg", "fpfh_ransac"]
    ax = S.axes(520, 445, 1150, 395)
    for k, m in enumerate(ms):
        r = R[m]
        yy = len(ms) - 1 - k
        if m.startswith("fpfh"):
            parts = [((0 if online else r["prep_map_s"]) + r["prep_new_s"], SL.FAINT, "features"),
                     (r["match_s"], SL.ORANGE, "global registration"), (r["icp_s"], SL.MUTED, "ICP")]
        else:
            parts = [((0 if online else r["seg_time_map_s"]) + r["seg_time_new_s"], SL.VIOLET, "segmentation"),
                     ((0 if online else r["graph_time_map_s"]) + r["graph_time_new_s"], SL.GOLD, "graphs"),
                     (r["steps12_s"] + r["pose_s"], SL.GREEN, "matching, clique, pose")]
        x0 = 0
        for v, col, _ in parts:
            ax.barh(yy, v, left=x0, color=col, height=0.62, edgecolor="white", lw=1.5)
            x0 += v
        tot = r["time_online_s"] if online else r["time_pair_s"]
        ax.text(x0 + 0.06, yy, f"{tot:.2f} s", va="center", fontsize=SL.px(27), weight="bold")
        ax.text(-0.08, yy, NAMES[m], ha="right", va="center", fontsize=SL.px(27), color=SL.DARK)
    ax.set_xlim(0, 5.6), ax.set_ylim(-0.6, len(ms) - 0.4)
    ax.set_yticks([]), ax.spines["left"].set_visible(False)
    ax.set_xlabel("seconds " + ("per new visit, map processed earlier (online)" if online else "per pair, both scans"))
    for k, (col, lab) in enumerate(((SL.VIOLET, "segmentation"), (SL.GOLD, "graphs"),
                                    (SL.GREEN, "matching, clique, pose"), (SL.FAINT, "FPFH features"),
                                    (SL.ORANGE, "RANSAC / TEASER++"), (SL.MUTED, "ICP"))):
        S.root.scatter([150 + (k % 3) * 560], [915 - (k // 3) * 42], s=300, c=col, marker="s")
        S.text(175 + (k % 3) * 560, 915 - (k // 3) * 42, lab, size=25, va="center")
    if show == 0:
        a, b = R["ours_gtseg"]["time_pair_s"], R["fpfh_ransac"]["time_pair_s"]
        S.text(960, 245, f"annotation given: {a:.2f} s vs {b:.2f} s (about {b / a:.0f}× less), but no segmentation counted",
               size=29, color=SL.DARK, ha="center", va="center", weight="bold")
    if show == 4:
        S.callout(110, 215, 1750, 150, "caveats", "encoders on a GPU, FPFH on the CPU; superpoints precomputed. Fair "
                  "summary: comparable speed, a much smaller problem.", size=27, color=SL.ORANGE)


# ------------------------------------------------------------------------------------------------ RQ4
def moved_example(S, show):
    E = C.example()
    allm = [E["st_m"]] + list(E["pts_m"].values())
    b0 = C.bounds_of(*allm)
    tall = (b0[3] - b0[2]) > (b0[1] - b0[0])

    def rt(x):                                   # turn a tall room on its side (the slide is wide)
        x = np.asarray(x, float)
        return np.stack([-x[..., 1], x[..., 0]], -1) if tall else x
    ax = C.room_axes(S, 40, 215, 1230, 730, C.bounds_of(*[rt(a) for a in allm]), pad=0.1)
    C.draw_points(ax, rt(E["st_v"]), C.STRUCT, s=2.0)
    gt_moved = [i for i, g in E["gt"].items() if g == "moved"]
    pred_moved = [i for i, p in E["pred"].items() if p == "moved"]
    for j, p in E["pts_v"].items():
        C.draw_points(ax, rt(p), SL.MUTED, s=2.4, alpha=0.3)
    names = {7: "door", 12: "couch", 23: "chair A", 24: "table", 26: "chair B", 18: "ventilator"}
    for i in gt_moved:
        C.draw_points(ax, rt(E["pts_m"][i]), "#f3c2bd", s=3.0)
    if show == 0:
        for i in gt_moved:
            C.draw_points(ax, rt(E["pts_v"][i]), SL.RED, s=3.2)
            C.label(ax, rt(E["c_v"][i]), names[i], size=25, color=SL.RED, dy=16)
    else:
        for i in pred_moved:
            ok = E["gt"][i] == "moved"
            col = SL.GREEN if ok else SL.ORANGE
            if not ok and show < 2:
                continue
            C.draw_points(ax, rt(E["pts_v"][i]), col, s=3.4)
            M = E["motions"][i]["M"]
            dst = C.P2(E, C.apply(M, E["c_m3"][i][None]))[0]
            if np.linalg.norm(dst - E["c_m"][i]) > 0.25:
                C.arrow(ax, rt(E["c_m"][i]), rt(dst), color=SL.INK, lw=3, ms=24)
            dx = {24: -70, 26: 50}.get(i, 0)
            C.label(ax, rt(E["c_v"][i]), f"{names[i]} {E['pred_disp'][i]:.2f} m", size=24, color=col, dy=16, dx=dx)
        if show >= 2:
            C.draw_points(ax, rt(E["pts_v"][7]), SL.RED, s=3.4)
            C.label(ax, rt(E["c_v"][7]), f"door {100 * E['gt_disp'][7]:.0f} cm: missed", size=24, color=SL.RED,
                    dy=-44)
    items = [(SL.RED, "moved (ground truth)"), ("#f3c2bd", "old position")] if show == 0 else \
        [(SL.GREEN, "found, right object"), ("#f3c2bd", "old position")] + (
            [(SL.ORANGE, "false alarm"), (SL.RED, "missed")] if show >= 2 else [])
    for k, (col, lab) in enumerate(items):
        S.root.scatter([1330], [860 - 50 * k], s=320, c=col)
        S.text(1360, 860 - 50 * k, lab, size=28, va="center")
    nfound = sum(1 for i in pred_moved if E["gt"][i] == "moved")
    S.text(1320, 520, f"{len(gt_moved)} objects really moved", size=31, color=SL.DARK, weight="bold")
    if show >= 1:
        S.text(1320, 460, f"{nfound} found, each with its motion", size=31, color=SL.GREEN, weight="bold")
    if show >= 2:
        S.text(1320, 400, "1 missed, 1 false alarm", size=31, color=SL.ORANGE, weight="bold")


def _mt():
    return D.moved_table()


def _f(x):
    return float(x)


def moved_main(S, show):
    t = _mt()
    a, b = t.loc["Ours (Step 4)"], t.loc["Nearest centroid"]
    ax = S.axes(200, 330, 900, 520)
    keys = [("precision (%)", "precision"), ("recall ≥10cm (%)", "recall (moves ≥ 10 cm)"), ("F1 ≥10cm (%)", "F1")]
    for k, (key, lab) in enumerate(keys):
        ax.bar(k - 0.19, _f(a[key]), width=0.36, color=SL.BLUE)
        ax.text(k - 0.19, _f(a[key]) + 1, f"{_f(a[key]):.1f}", ha="center", fontsize=SL.px(27), weight="bold")
        if show >= 1:
            ax.bar(k + 0.19, _f(b[key]), width=0.36, color=SL.FAINT)
            ax.text(k + 0.19, _f(b[key]) + 1, f"{_f(b[key]):.1f}", ha="center", fontsize=SL.px(27))
    ax.set_xticks(range(3), [k[1] for k in keys])
    ax.set_ylim(0, 70)
    ax.set_ylabel("%")
    S.root.scatter([1200], [870], s=300, c=SL.BLUE, marker="s"), S.text(1230, 870, "CLANKER", size=28, va="center")
    if show >= 1:
        S.root.scatter([1200], [825], s=300, c=SL.FAINT, marker="s")
        S.text(1230, 825, "nearest centre (same pose, no points)", size=28, va="center")
        S.text(1200, 700, "false alarms on static objects", size=29, color=SL.DARK, weight="bold")
        S.text(1220, 640, f"CLANKER {int(_f(a['FP: static']))}   vs   nearest centre {int(_f(b['FP: static']))}",
               size=30, color=SL.INK)
    if show >= 2:
        S.text(1200, 520, f"{_f(a['ADD-S<10cm (%)']):.1f}%", size=64, color=SL.GREEN, weight="bold")
        S.text(1200, 440, "of correct moves placed within 10 cm", size=28, color=SL.INK)
    S.text(200, 270, "2 of every 5 objects called moved really moved (and went where CLANKER says)", size=28,
           color=SL.MUTED)


def moved_ablation(S, show):
    t = _mt()
    order = ["Ours (Step 4)", "Ours, no static check", "Ours, no groups", "Ours, GT pose", "Nearest centroid"]
    names = {"Ours (Step 4)": "CLANKER", "Ours, no static check": "without the static re-check",
             "Ours, no groups": "without groups", "Ours, GT pose": "with the true pose",
             "Nearest centroid": "nearest centre"}
    rows = [[names[o], f"{_f(t.loc[o]['precision (%)']):.1f}", f"{_f(t.loc[o]['recall ≥10cm (%)']):.1f}",
             f"{_f(t.loc[o]['F1 ≥10cm (%)']):.1f}", f"{int(_f(t.loc[o]['FP: static']))}"] for o in order]
    hl = {0: (1,), 1: (), 2: (2,), 3: (3,)}[show]
    if show == 1:
        b = D.md_table("results/full_val/moved_table.md")
        txt = open(D.repo("results", "full_val", "moved_table.md")).read()
        sec = txt[txt.index("## Recall by annotated displacement"):]
        lines = [l for l in sec.splitlines() if l.startswith("|")]
        head = [c.strip() for c in lines[0].strip("|").split("|")]
        rec = None
        for l in lines[2:]:
            c = [x.strip() for x in l.strip("|").split("|")]
            if c[0] == "[0.1, 0.2)":
                rec = dict(zip(head, c))
        del b
        ax = S.axes(300, 330, 1000, 500)
        vals = [("CLANKER", _f(rec["Ours (Step 4)"]), SL.BLUE),
                ("without re-check", _f(rec["Ours, no static check"]), SL.LIGHTBLUE),
                ("nearest centre", _f(rec["Nearest centroid"]), SL.FAINT)]
        for k, (lab, v, col) in enumerate(vals):
            ax.bar(k, v, color=col, width=0.6)
            ax.text(k, v + 1.5, f"{v:.1f}%", ha="center", fontsize=SL.px(30), weight="bold")
        ax.set_xticks(range(3), [v[0] for v in vals])
        ax.set_ylim(0, 75)
        ax.set_ylabel("recall (%)")
        S.text(800, 880, f"moves of 10 to 20 cm, the hardest ones (n = {int(_f(rec['n']))})", size=32, color=SL.DARK,
               weight="bold", ha="center", va="top")
        return
    SL.table(S, 230, 880, ["variant", "precision", "recall\n(≥ 10 cm)", "F1", "false alarms\non static"], rows,
             [560, 230, 260, 200, 280], row_h=78, size=31, header_size=25, highlight_rows=(0,),
             dim_rows=tuple(k for k in range(5) if show == 0 and k not in (0, 1) or show == 2 and k not in (0, 2)
                            or show == 3 and k not in (0, 3)), bold_cells={(0, -1)})
    notes = {0: "checking the points is what helps: many moved objects hide inside the static set",
             2: "groups do not help yet: only {} of the {} objects moved as part of a group really moved".format(
                 *_group_members()),
             3: "pose errors are not what limits change detection"}
    S.text(230, 330, notes[show], size=30, color=SL.DARK, weight="bold")


def _group_members():
    mo = D.moved_objects()
    g = mo[(mo.method == "ours") & (mo.pred == "moved") & (mo.group >= 0)]
    return int(((g["gt"] == "moved") & g.correct_id).sum()), len(g)


def fates(S, show):
    txt = open(D.repo("results", "full_val", "moved_table.md")).read()
    sec = txt[txt.index("## Where the annotated moves"):]
    lines = [l for l in sec.splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    row = dict(zip(head, [c.strip() for c in lines[2].strip("|").split("|")]))
    if show == 0:
        parts = [("too small to see after the pose", "static (moved too little to see)"),
                 ("left unmatched", "unmatched (to Step 5)"), ("matched to the wrong instance", "moved, wrong instance"),
                 ("identical object in its old place", "static (identical object in its place)"),
                 ("visit declined", "no pose")]
        vals = [int(row[k]) for _, k in parts]
        ax = S.axes(700, 330, 1050, 520)
        for k, ((lab, _), v) in enumerate(zip(parts, vals)):
            yy = len(parts) - 1 - k
            ax.barh(yy, v, color=SL.ORANGE if k < 3 else SL.GOLD, height=0.62)
            ax.text(v + 0.6, yy, str(v), va="center", fontsize=SL.px(30), weight="bold")
            ax.text(-1, yy, lab, ha="right", va="center", fontsize=SL.px(27), color=SL.DARK)
        ax.set_yticks([]), ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 40)
        ax.set_xlabel("missed moves of at least 10 cm")
        S.text(110, 900, f"{sum(vals)} missed moves (≥ 10 cm): where they went", size=34, color=SL.DARK,
               weight="bold", va="top")
        return
    if show == 1:
        mo = D.moved_objects()
        fa = mo[(mo.method == "ours") & (mo.pred == "moved") & (mo["gt"] == "static")]
        soft = fa.label.isin(SOFT)
        ax = S.axes(150, 300, 600, 560, equal=True)
        ax.pie([soft.sum(), (~soft).sum()], colors=[SL.PINK, SL.FAINT], startangle=90, counterclock=False,
               wedgeprops=dict(width=0.38, edgecolor="white", lw=3))
        ax.text(0, 0.06, f"{soft.sum()}", ha="center", va="center", fontsize=SL.px(70), weight="bold",
                color=SL.PINK)
        ax.text(0, -0.22, f"of {len(fa)}", ha="center", va="center", fontsize=SL.px(30), color=SL.INK)
        S.text(850, 840, "False alarms on static objects", size=36, color=SL.DARK, weight="bold")
        S.text(870, 770, "soft or hinged: pillows, cushions,\ncurtains, plants, doors, ...", size=31, color=SL.PINK,
               weight="bold", va="top")
        S.text(870, 620, "their shape changes between visits,\nso a rigid test sees motion where\nthere is only "
                         "deformation", size=30, color=SL.INK, va="top")
        return
    if show == 2:
        tr = D.md_table("results/tune_moved/moved_table.md").set_index("method")
        p_tr = _f(tr.loc["Ours (Step 4)"]["precision (%)"])
        p_va = _f(_mt().loc["Ours (Step 4)"]["precision (%)"])
        ax = S.axes(400, 330, 700, 520)
        ax.bar([0, 1], [p_tr, p_va], color=[SL.GREEN, SL.BLUE], width=0.55)
        for k, v in enumerate((p_tr, p_va)):
            ax.text(k, v + 1.5, f"{v:.1f}%", ha="center", fontsize=SL.px(32), weight="bold")
        ax.set_xticks([0, 1], ["training rooms\n(thresholds chosen here)", "validation\n(reported)"])
        ax.set_ylabel("precision (%)")
        ax.set_ylim(0, 75)
        S.text(1200, 700, "the thresholds partly\noverfit their rooms:\nwhy we never tune\non the test set", size=32,
               color=SL.DARK, weight="bold", va="top")
        return
    mt = _mt()
    f1, f1_gt = _f(mt.loc["Ours (Step 4)"]["F1 ≥10cm (%)"]), _f(mt.loc["Ours, GT pose"]["F1 ≥10cm (%)"])
    small = int(row["static (moved too little to see)"])
    inst = int(row["moved, wrong instance"]) + int(row["static (identical object in its place)"])
    mo = D.moved_objects()
    fa = mo[(mo.method == "ours") & (mo.pred == "moved") & (mo["gt"] == "static")]
    tiles = [(f"{small}", "missed moves too small to see\nonce the pose is applied", SL.ORANGE),
             (f"{inst}", "missed moves where another\ninstance of the class got in\nthe way", SL.ORANGE),
             (f"{int(fa.label.isin(SOFT).sum())} of {len(fa)}", "false alarms on soft or\nhinged objects", SL.PINK)]
    S.text(960, 905, "What limits change detection", size=36, color=SL.DARK, weight="bold", ha="center", va="top")
    for k, (big, small_txt, col) in enumerate(tiles):
        x = 110 + k * 580
        S.root.add_patch(FancyBboxPatch((x, 430), 540, 390, boxstyle="round,pad=0,rounding_size=20", fc=col + "10",
                                        ec=col, lw=3))
        S.text(x + 270, 790, big, size=72, color=col, weight="bold", ha="center", va="top")
        S.text(x + 270, 650, small_txt, size=29, color=SL.INK, ha="center", va="top", linespacing=1.3)
    S.callout(110, 225, 1700, 165, "what we infer",
              f"change detection works, finding about half of the real moves, but it is harder than relocalization. "
              f"The pose is not the limit: with the true pose, F1 is {f1_gt:.1f} instead of {f1:.1f}.",
              size=28, color=SL.GREEN)