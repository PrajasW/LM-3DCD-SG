"""Chapter 11: real failure cases, drawn from the stored poses (no re-running)."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import slides as SL
from visuals import common as C
from visuals import data as D

DEPENDS = ["common.py", "data.py"]
COLS = [("ours_gtseg", "annotated"), ("ours_pred", "Utonia"), ("ours_pred_sonata", "Sonata"),
        ("ours_pred_concerto", "Concerto"), ("fpfh_ransac", "RANSAC"), ("fpfh_teaser", "TEASER++")]
OURS = [m for m, _ in COLS[:4]]
NEAR = ("5630cfd3", "f2c76fe9", "c7895f29")
CAFE = ("0cac7540", "0cac7532")
LIVING = ("6bde60cb", "6bde60cd")
GROUPS = [("near misses", lambda r: r.startswith(NEAR)),
          ("café: repeated layout", lambda r: r.startswith(("0cac7532", "0cac7534"))),
          ("symmetric living room", lambda r: r.startswith(("6bde60cd", "6bde60cf"))),
          ("depends on the segmentation", lambda r: True)]


def prepare():
    case(*CAFE, "ours_gtseg")
    case(*LIVING, "ours_pred_sonata")


def _table():
    d = D.per_pair()
    return d[d.method.isin([m for m, _ in COLS])].set_index(["ref", "rescan", "method"])


def failing_pairs():
    d = D.per_pair()
    o = d[d.method.isin(OURS)]
    bad = o[~o.succ_20cm_20deg].groupby(["ref", "rescan"]).size()
    return sorted(bad.index)


def _cell(row):
    if not row.returned:
        return "declined", SL.FAINT, SL.INK
    if row.succ_20cm_20deg:
        return "✓", SL.GREEN + "38", SL.GREEN
    t = f"{row.rre:.0f}° / {row.rte:.1f} m" if row.rte >= 1 else f"{row.rre:.0f}° / {100 * row.rte:.0f} cm"
    return t, SL.RED + "d0", "white"


def _grid(S, rows, x0, y_top, cell_w, cell_h, size=19, groups=None, gap=14):
    """Outcome grid: rows = (ref, rescan), columns = methods. Returns the y of the bottom edge."""
    t = _table()
    for j, (_, name) in enumerate(COLS):
        S.text(x0 + (j + 0.5) * cell_w, y_top + 8, name, size=size + 5, color=SL.DARK if j < 4 else SL.MUTED,
               weight="bold", ha="center", va="bottom")
    S.root.plot([x0 + 4 * cell_w, x0 + 4 * cell_w], [y_top + 40, y_top - 10], color=SL.FAINT, lw=2)
    y = y_top
    gi, gi_prev = None, None
    spans = {}
    for ref, rescan in rows:
        if groups:
            gi = next(k for k, (_, f) in enumerate(groups) if f(rescan))
            if gi_prev is not None and gi != gi_prev:
                y -= gap
            gi_prev = gi
            spans.setdefault(gi, [y, y])[1] = y - cell_h
        for j, (m, _) in enumerate(COLS):
            row = t.loc[(ref, rescan, m)]
            txt, fc, tc = _cell(row)
            S.root.add_patch(Rectangle((x0 + j * cell_w + 3, y - cell_h + 2), cell_w - 6, cell_h - 4, fc=fc,
                                       ec="none"))
            S.text(x0 + (j + 0.5) * cell_w, y - cell_h / 2, txt, size=size, color=tc, ha="center", va="center",
                   weight="bold" if txt != "declined" else "normal")
        y -= cell_h
    return y, spans


def _sort_rows(rows):
    def key(rr):
        gi = next(k for k, (_, f) in enumerate(GROUPS) if f(rr[1]))
        return gi, rr
    return sorted(rows, key=key)


def overview(S, show):
    rows = _sort_rows(failing_pairs())
    x0, cw = 600, 210
    y_bot, spans = _grid(S, rows, x0, 905, cw, 28.5, size=18, groups=GROUPS)
    cols = [SL.BLUE, SL.GOLD, SL.VIOLET, SL.ORANGE]
    for gi, (y0, y1) in spans.items():
        n = sum(1 for r in rows if next(k for k, (_, f) in enumerate(GROUPS) if f(r[1])) == gi)
        S.root.plot([x0 - 18, x0 - 18], [y0 - 3, y1 + 3], color=cols[gi], lw=5, solid_capstyle="round")
        S.text(x0 - 36, (y0 + y1) / 2, f"{GROUPS[gi][0]} ({n})", size=25, color=cols[gi], weight="bold", ha="right",
               va="center")
    S.text(110, 645, f"{len(rows)} of 110 pairs fail\nfor at least one\nsegmentation", size=30, color=SL.DARK,
           weight="bold", va="top", linespacing=1.25)
    S.text(110, 300, "✓ success     red: wrong pose\n(rotation / translation error)\ngrey: declined", size=22,
           color=SL.MUTED, va="bottom", linespacing=1.35)


# ------------------------------------------------------------------------------------------------ near misses
def nearmiss(S, show):
    t = _table().reset_index()
    ax = S.axes(190, 330, 1000, 540)
    ax.axvspan(0, 20, color=SL.GREEN, alpha=0.08)
    ax.axvline(20, color=SL.GREEN, lw=2, ls="--")
    ax.text(19, 5.75, "success needs ≤ 20 cm", ha="right", va="top", fontsize=SL.px(24), color=SL.GREEN)
    marks = {"ours_gtseg": "o", "ours_pred": "s", "ours_pred_sonata": "D", "ours_pred_concerto": "^",
             "fpfh_ransac": "P", "fpfh_teaser": "X"}
    for k, rs in enumerate(NEAR):
        g = t[t.rescan.str.startswith(rs)]
        for m, mk in marks.items():
            r = g[g.method == m].iloc[0]
            ax.scatter(100 * r.rte, r.rre, s=260, marker=mk, facecolors="none" if m.startswith("fpfh") else C.CAT[k],
                       edgecolors=C.CAT[k], lw=2.2, zorder=3)
        cx, cy = 100 * g.rte.mean(), g.rre.mean()
        ax.text(cx + 1.6, cy, f"pair {k + 1}", va="center", fontsize=SL.px(26), color=C.CAT[k], weight="bold")
    ax.set_xlim(0, 45), ax.set_ylim(0, 6)
    ax.set_xlabel("translation error (cm)")
    ax.set_ylabel("rotation error (°)")
    S.text(1260, 860, "6 methods per pair", size=31, color=SL.DARK, weight="bold", va="top")
    S.text(1260, 805, "filled: the 4 CLANKER variants\nhollow: FPFH + RANSAC, + TEASER++", size=25, color=SL.INK,
           va="top", linespacing=1.35)
    spread = []
    for rs in NEAR:
        g = t[t.rescan.str.startswith(rs) & t.method.isin(list(marks))]
        spread.append((g.rre.max() - g.rre.min(), 100 * (g.rte.max() - g.rte.min())))
    S.text(1260, 680, "they all agree to within", size=29, color=SL.INK, va="top")
    S.text(1260, 630, f"{max(s[0] for s in spread):.2f}° and {max(s[1] for s in spread):.1f} cm", size=40,
           color=SL.BLUE, weight="bold", va="top")
    if show >= 1:
        S.callout(1240, 225, 620, 330, "what we infer",
                  "the error is shared by every method, so it does not come from CLANKER's matching. Where it does "
                  "come from was not investigated.", size=27, color=SL.GREEN)


# ------------------------------------------------------------------------------------------------ drawn cases
def _proj(g1):
    from lifelong.graph import _min_area_rect_axes
    from make_figures_final import room_frame
    proj0 = room_frame(g1)
    ax2 = _min_area_rect_axes(proj0(g1.structure_points()[::7]))
    if np.linalg.det(ax2) < 0:
        ax2[1] *= -1
    return lambda x: proj0(x) @ ax2.T


@D.cached("fail_case")
def case(ref, rescan, method):
    """Top-down drawing data: the map, and the visit placed by the reference pose and by the method's pose."""
    g1, g2 = D.graphs(ref, rescan)
    T_est, rec = D.t_est(method, ref, rescan)
    T_gt = np.asarray(D.find_pair(ref, rescan)["T_gt"])
    proj = _proj(g1)
    rng = np.random.default_rng(0)

    def sub(x, n):
        return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]
    st_v = sub(g2.structure_points(), 20000)
    ov = {j: sub(ob.points, 1500) for j, ob in g2.objects.items()}
    out = dict(st_m=proj(sub(g1.structure_points(), 20000)),
               obj_m={i: proj(sub(ob.points, 1500)) for i, ob in g1.objects.items()},
               lab_m={i: ob.label for i, ob in g1.objects.items()}, lab_v={j: ob.label for j, ob in g2.objects.items()})
    for key, T in (("gt", T_gt), ("est", T_est)):
        out[f"st_{key}"] = proj(C.apply(T, st_v))
        out[f"obj_{key}"] = {j: proj(C.apply(T, x)) for j, x in ov.items()}
    d = D.per_pair()
    r = d[(d.method == method) & d.ref.str.startswith(ref) & d.rescan.str.startswith(rescan)].iloc[0]
    out["rre"], out["rte"] = float(r.rre), float(r.rte)
    return out


def _rt(K):
    """Turn a tall room on its side, so that it fills the wide panels."""
    b = C.bounds_of(K["st_m"])
    if (b[3] - b[2]) <= (b[1] - b[0]):
        return lambda x: np.asarray(x)
    return lambda x: np.stack([-np.asarray(x)[:, 1], np.asarray(x)[:, 0]], 1)


def _panel(S, K, key, x, y, w, h, title, col, rt):
    allp = [K["st_m"], *K["obj_m"].values(), K["st_gt"], *K["obj_gt"].values()]
    ax = C.room_axes(S, x, y, w, h, C.bounds_of(*[rt(p) for p in allp]), pad=0.15)
    C.draw_points(ax, rt(K["st_m"]), C.STRUCT, s=1.6)
    for p in K["obj_m"].values():
        C.draw_points(ax, rt(p), SL.BLUE, s=2.2, alpha=0.45)
    C.draw_points(ax, rt(K[f"st_{key}"]), col, s=1.6, alpha=0.3, z=3)
    for p in K[f"obj_{key}"].values():
        C.draw_points(ax, rt(p), col, s=2.2, alpha=0.6, z=3)
    S.text(x + w / 2, y + h + 6, title, size=29, color=SL.DARK, weight="bold", ha="center", va="bottom")
    return ax


def _legend(S, y=350):
    items = [(SL.BLUE, "map objects"), (C.STRUCT, "map floor and walls"), (SL.GREEN, "visit, reference pose"),
             (SL.ORANGE, "visit, CLANKER's pose")]
    x = 250
    for col, lab in items:
        S.root.scatter([x], [y], s=320, c=col)
        S.text(x + 25, y, lab, size=25, va="center", color=SL.INK)
        x += 70 + 14 * len(lab)


def cafe(S, show):
    K = case(*CAFE, "ours_gtseg")
    rt = _rt(K)
    _panel(S, K, "gt", 60, 380, 880, 480, "map + visit, reference alignment", SL.GREEN, rt)
    _panel(S, K, "est", 980, 380, 880, 480, f"CLANKER's pose: {K['rre']:.0f}°, {K['rte']:.1f} m off", SL.ORANGE,
           rt)
    _legend(S)
    if show == 0:
        S.text(960, 262, "every table set looks the same: shifted by one set, almost every distance still agrees",
               size=29, color=SL.DARK, weight="bold", ha="center", va="center")
    else:
        S.callout(110, 215, 1700, 115, "", "distances alone cannot break this symmetry: it takes something that is "
                  "not repeated, such as a wall, a door, or the appearance of the objects", size=28, color=SL.GREEN)


def symmetric(S, show):
    K = case(*LIVING, "ours_pred_sonata")
    if show == 0:
        rt = _rt(K)
        _panel(S, K, "gt", 60, 380, 880, 480, "map + visit, reference alignment", SL.GREEN, rt)
        _panel(S, K, "est", 980, 380, 880, 480, f"CLANKER + Sonata: rotated {K['rre']:.0f}°", SL.ORANGE, rt)
        _legend(S)
        S.text(960, 262, "sofa, two armchairs, coffee table, TV: almost the same layout when turned around", size=29,
               color=SL.DARK, weight="bold", ha="center", va="center")
        return
    rows = [r for r in failing_pairs() if r[1].startswith(("6bde60cd", "6bde60cf"))]
    _grid(S, rows, 160, 800, 265, 90, size=26)
    S.text(160, 580, "the two rescans of the living room", size=27, color=SL.MUTED, va="top")
    t = _table()
    dec = sum(int(not t.loc[(r[0], r[1], m)].returned) for r in rows for m in OURS)
    wrong = sum(int(t.loc[(r[0], r[1], m)].returned and not t.loc[(r[0], r[1], m)].succ_20cm_20deg)
                for r in rows for m in OURS)
    S.callout(160, 250, 1590, 230, "declining is the right answer here",
              f"over the 8 CLANKER runs on this room: {dec} declines, {wrong} wrong poses. Where the layout cannot "
              "tell two poses apart, saying \"I don't know\" is better than guessing.", size=29, color=SL.GREEN)


def specific(S, show):
    d = D.per_pair()
    rows = sorted({(r, s) for r, s in zip(d.ref, d.rescan) if r.startswith("10b17940")})
    y, _ = _grid(S, rows, 560, 860, 215, 50, size=21)
    S.text(110, 860, "one room,\n9 rescans", size=34, color=SL.DARK, weight="bold", va="top", linespacing=1.25)
    t = _table()
    fails = {m: sum(int(not t.loc[(r[0], r[1], m)].succ_20cm_20deg) for r in rows) for m in OURS}
    S.text(110, 700, f"Sonata fails {fails['ours_pred_sonata']} of 9,\nUtonia {fails['ours_pred']} of 9", size=29,
           color=SL.VIOLET, weight="bold", va="top", linespacing=1.3)
    # Concerto: declines on pairs that every other CLANKER variant solves
    n = 0
    for (ref, rs) in {(r, s) for r, s in zip(d.ref, d.rescan)}:
        c = t.loc[(ref, rs, "ours_pred_concerto")]
        others = all(t.loc[(ref, rs, m)].succ_20cm_20deg for m in OURS if m != "ours_pred_concerto")
        n += int((not c.returned) and others)
    S.callout(110, 215, 1700, 120, "and Concerto",
              f"declines {n} pairs that every other variant solves: the encoder matters most in a few hard rooms",
              size=28, color=SL.ORANGE)
