"""Chapter 2: scans and scene graphs, rigid transforms and pose error, RANSAC and ICP, learned aligners, cliques."""
import functools

import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon

import slides as SL
from visuals import common as C
from visuals import data as D

DEPENDS = ["common.py", "data.py"]


def prepare():
    C.example()
    D.per_pair()


# ------------------------------------------------------------------------------------------------ scans and graphs
def scangraph(S, show, t=0.0, T=1.0):
    E = C.example()
    if show == "orbit":
        _orbit(S, E, t, T)
        S.text(1250, 880, "A 3D scan", size=40, color=SL.DARK, weight="bold")
        S.bullets(["a set of 3D points: the vertices of a mesh, from a depth camera",
                   "3RScan: real indoor rooms, each scanned several times, months apart",
                   "here: 47 rooms, 157 scans"], x=1250, y=800, size=29, width=30, gap=22)
        return
    allp = [E["st_m"]] + list(E["pts_m"].values())
    ax = C.room_axes(S, 60, 215, 1080, 715, C.bounds_of(*allp), pad=0.2)
    C.draw_points(ax, E["st_m"], C.STRUCT, s=1.6)
    for i, p in E["pts_m"].items():
        C.draw_points(ax, p, C.color_of(i), s=2.0, alpha=0.30)
    for a, b, rel in E["edges_m"]:
        C.line(ax, E["c_m"][a], E["c_m"][b], color=SL.MUTED if rel != "near" else SL.FAINT, lw=2.2,
               ls="-" if rel != "near" else (0, (2, 2.5)), z=4)
    for i, c in E["c_m"].items():
        C.node(ax, c, C.color_of(i), r=19, z=6)
    for i, c in E["c_m"].items():
        if i in (16, 12, 2, 24, 23, 26, 10, 13, 7):
            C.label(ax, c, E["lab_m"][i], size=21, dy=14)
    if show == "graph":
        x, y = 1200, 920
        S.text(x, y, "An object-level scene graph", size=38, color=SL.DARK, weight="bold")
        S.text(x, y - 66, "node = one object", size=30, color=SL.BLUE, weight="bold")
        i = 23
        ext = E["ext_m"][i]
        c3 = E["c_m3"][i]
        rows = [("class", "chair"), ("points", f"{E['n_pts_obj'][i]:,}"),
                ("centre", f"({c3[0]:.2f}, {c3[1]:.2f}, {c3[2]:.2f}) m"),
                ("size", f"{ext[0]:.2f} × {ext[1]:.2f} × {ext[2]:.2f} m")]
        for k, (a, b) in enumerate(rows):
            S.text(x + 20, y - 130 - 50 * k, a, size=28, color=SL.MUTED)
            S.text(x + 190, y - 130 - 50 * k, b, size=28, color=SL.INK)
        S.text(x, y - 370, "edge = a relation", size=30, color=SL.BLUE, weight="bold")
        S.root.plot([x + 20, x + 110], [y - 430, y - 430], color=SL.MUTED, lw=3)
        S.text(x + 130, y - 430, "standing on, lying on, ...", size=27, va="center")
        S.root.plot([x + 20, x + 110], [y - 480, y - 480], color=SL.FAINT, lw=3, ls=(0, (2, 2.5)))
        S.text(x + 130, y - 480, "close by", size=27, va="center")
        S.text(x, y - 560, "3DSSG provides these graphs\nfor every 3RScan scan", size=27, color=SL.MUTED)
    else:
        x = 1500
        S.text(x, 840, f"{E['n_scan_points']:,}", size=88, color=SL.FAINT, weight="bold", ha="center")
        S.text(x, 730, "points in this scan", size=30, color=SL.MUTED, ha="center")
        S.text(x, 660, "↓", size=70, color=SL.BLUE, ha="center")
        S.text(x, 560, f"{len(E['lab_m'])}", size=96, color=SL.DARK, weight="bold", ha="center")
        S.text(x, 440, "objects", size=34, color=SL.DARK, ha="center")
        S.callout(1220, 225, 600, 162, "on average", "48 thousand points per scan,\n28 objects per annotated map",
                  size=28)


def _orbit(S, E, t, T):
    ax = S.fig.add_axes([60 / SL.W, 210 / SL.H, 1120 / SL.W, 740 / SL.H], projection="3d")
    ax.set_axis_off()
    rng = np.random.default_rng(1)
    P, cols = [], []
    st = E["st_m3"]
    st = st[rng.choice(len(st), min(len(st), 9000), replace=False)]
    P.append(st)
    cols += [C.STRUCT] * len(st)
    for i, p in E["pts_m3"].items():
        q = p[rng.choice(len(p), min(len(p), 700), replace=False)]
        P.append(q)
        cols += [C.color_of(i)] * len(q)
    P = np.concatenate(P)
    up = E["up_m"]
    # express in a frame with z = up, x/y = drawing axes, so the scan stands upright
    ex = E["P"][:, 0] / np.linalg.norm(E["P"][:, 0])
    ex = ex - up * (ex @ up)
    ex /= np.linalg.norm(ex)
    ey = np.cross(up, ex)
    Q = np.stack([P @ ex, P @ ey, P @ up], 1)
    Q -= Q.mean(0)
    cols = np.array(cols)
    # drop the ceiling so we can look inside
    keep = Q[:, 2] < np.percentile(Q[:, 2], 99) - 0.25
    Q, cols = Q[keep], cols[keep]
    ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], c=cols, s=1.6, lw=0, depthshade=False)
    r = np.abs(Q[:, :2]).max()
    ax.set_xlim(-r, r), ax.set_ylim(-r, r), ax.set_zlim(-r * 0.55, r * 0.55)
    ax.set_box_aspect((1, 1, 0.55), zoom=1.9)
    ax.view_init(elev=38 - 8 * (t / T), azim=-60 + 110 * (t / T))


# ------------------------------------------------------------------------------------------------ rigid transforms
def _shape():
    """A couch-like footprint outline (metres)."""
    return np.array([[0, 0], [2.0, 0], [2.0, 0.9], [1.7, 0.9], [1.7, 0.35], [0.3, 0.35], [0.3, 0.9], [0, 0.9]])


def _poly(ax, xy, color, fill=True, lw=3, ls="-", alpha=1.0, z=3):
    ax.add_patch(Polygon(xy, closed=True, fc=(color + "33") if fill else "none", ec=color, lw=lw, ls=ls,
                         alpha=alpha, zorder=z))


def transform(S, show):
    ax = S.axes(70, 215, 980, 720, off=True, equal=True)
    ax.set_xlim(-1.0, 6.2), ax.set_ylim(-1.2, 4.1)
    sh = _shape()
    c0 = sh.mean(0)
    th, tvec = np.deg2rad(35), np.array([3.1, 1.6])
    rotd = C.move2(sh, th, (0, 0), c0)
    moved = rotd + tvec
    gt = moved
    est = C.move2(sh, th + np.deg2rad(7), tvec + np.array([0.28, -0.18]), c0)
    ax.plot([-0.8, 6.0], [-1.0, -1.0], color=SL.GRID, lw=1)
    if show in ("rt", "rr"):
        _poly(ax, sh, SL.FAINT, ls="--")
        ax.text(*c0, "before", ha="center", va="center", fontsize=SL.px(26), color=SL.MUTED)
    if show == "rt":
        _poly(ax, rotd, SL.FAINT, fill=False, lw=2.5, ls=":")
        _poly(ax, moved, SL.BLUE)
        C.arrow(ax, rotd.mean(0), moved.mean(0), color=SL.ORANGE, lw=4, ms=30)
        ax.text(*(rotd.mean(0) + tvec / 2 + np.array([0.05, 0.25])), "t: shift", fontsize=SL.px(30),
                color=SL.ORANGE, weight="bold")
        from matplotlib.patches import Arc
        ax.add_patch(Arc(c0, 2.6, 2.6, theta1=0, theta2=np.rad2deg(th), color=SL.VIOLET, lw=3.5))
        ax.text(c0[0] + 1.45, c0[1] + 0.45, "R: rotate", fontsize=SL.px(30), color=SL.VIOLET, weight="bold")
        ax.text(*moved.mean(0), "after", ha="center", va="center", fontsize=SL.px(26), color=SL.DARK)
        _matrix(S, 1170, 700)
        S.text(1160, 520, "3 numbers for the rotation\n+ 3 numbers for the shift\n= 6 degrees of freedom", size=32,
               color=SL.INK)
        S.text(1160, 330, "All such transforms together: SE(3)", size=30, color=SL.MUTED)
    elif show == "err":
        _poly(ax, gt, SL.BLUE)
        _poly(ax, est, SL.ORANGE, fill=False, lw=3.5, ls="--")
        C.arrow(ax, gt.mean(0), est.mean(0), color=SL.RED, lw=3, ms=22)
        ax.text(*(gt.mean(0) + np.array([-1.2, -1.6])), "true pose", color=SL.BLUE, fontsize=SL.px(30), weight="bold")
        ax.text(*(est.mean(0) + np.array([0.2, 1.1])), "estimate", color=SL.ORANGE, fontsize=SL.px(30), weight="bold")
        S.text(1140, 860, "Rotation error (RRE)", size=34, color=SL.DARK, weight="bold")
        S.text(1160, 800, "the angle of the rotation still left over", size=28, color=SL.MUTED)
        S.formula(1160, 715, r"$\mathrm{RRE} = \angle\,(R_{\mathrm{est}}^{\top} R_{\mathrm{true}})$", size=40)
        S.text(1140, 590, "Translation error (RTE)", size=34, color=SL.DARK, weight="bold")
        S.text(1160, 530, "the distance between the two shifts", size=28, color=SL.MUTED)
        S.formula(1160, 445, r"$\mathrm{RTE} = \Vert t_{\mathrm{est}} - t_{\mathrm{true}}\Vert$", size=40)
    elif show == "thr":
        ax.remove()
        _error_scatter(S)
    elif show == "rr":
        _poly(ax, gt, SL.BLUE)
        _poly(ax, est, SL.ORANGE, fill=False, lw=3.5, ls="--")
        for p, q in zip(gt, est):
            C.line(ax, p, q, color=SL.RED, lw=2.5)
            ax.scatter(*p, s=60, c=SL.BLUE, zorder=5), ax.scatter(*q, s=60, c=SL.ORANGE, zorder=5)
        S.text(1140, 860, "Registration recall (RR)", size=34, color=SL.DARK, weight="bold")
        S.text(1160, 800, "move every point of the visit with both poses", size=28, color=SL.MUTED)
        S.formula(1160, 700, r"$\mathrm{RMSE} = \sqrt{\mathrm{mean}_p\,\Vert T_{\mathrm{est}}\,p - T_{\mathrm{true}}\,p\Vert^2}$",
                  size=38)
        S.text(1160, 590, "a visit counts if RMSE < 20 cm", size=30, color=SL.INK)
        S.callout(1140, 300, 680, 170, "why report it", "other papers use it, so our numbers can be compared with theirs",
                  size=28)


def _matrix(S, x, y):
    r = S.root
    S.text(x, y, "T  =", size=54, color=SL.DARK, va="center", weight="bold")
    bx = x + 170
    for (dx, dy, s, col) in ((0, 45, "R", SL.VIOLET), (120, 45, "t", SL.ORANGE), (0, -45, "0", SL.MUTED),
                             (120, -45, "1", SL.MUTED)):
        r.text(bx + 40 + dx, y + dy, s, fontsize=SL.px(50), color=col, ha="center", va="center", weight="bold",
               style="italic" if s in "Rt" else "normal")
    for xx, sgn in ((bx, 1), (bx + 205, -1)):
        r.plot([xx + 18 * sgn, xx, xx, xx + 18 * sgn], [y + 95, y + 95, y - 95, y - 95], color=SL.INK, lw=3)


def _error_scatter(S):
    d = D.per_pair()
    g = d[d.method == "ours_gtseg"]
    ax = S.axes(170, 290, 900, 600)
    ret = g[g.returned]
    ok = ret.succ_20cm_20deg
    ax.set_xscale("log"), ax.set_yscale("log")
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((0.05, 0.02), 20 - 0.05, 20 - 0.02, fc=SL.BLUE + "10", ec=SL.BLUE, lw=2, ls="--"))
    ax.add_patch(Rectangle((0.05, 0.02), 10 - 0.05, 10 - 0.02, fc=SL.BLUE + "18", ec=SL.BLUE, lw=2.5))
    ax.scatter(100 * ret.rte[ok], ret.rre[ok], s=70, c=SL.BLUE, ec="white", lw=0.8, zorder=3)
    ax.scatter(100 * ret.rte[~ok], ret.rre[~ok], s=90, c=SL.RED, ec="white", lw=0.8, zorder=3, marker="D")
    ax.set_xlim(0.3, 600), ax.set_ylim(0.05, 250)
    ax.set_xlabel("translation error RTE (cm)"), ax.set_ylabel("rotation error RRE (°)")
    ax.text(9, 9, "10 cm / 10°", ha="right", va="top", fontsize=SL.px(24), color=SL.BLUE, weight="bold")
    ax.text(18.5, 18.5, "20 cm / 20°", ha="right", va="top", fontsize=SL.px(24), color=SL.BLUE)
    S.text(1180, 880, "Success thresholds", size=36, color=SL.DARK, weight="bold")
    S.bullets(["relocalized: both errors below 10 cm and 10°, or the looser 20 cm and 20°",
               "no pose returned: also a failure"], x=1180, y=800, size=29, width=34)
    S.text(1180, 500, "Each dot: one of the 110 visits,\nCLANKER with annotated objects", size=27, color=SL.MUTED)
    S.root.scatter([1200], [395], s=150, c=SL.BLUE), S.text(1225, 395, f"inside 20 cm / 20°: {int(ok.sum())}", size=27,
                                                             va="center")
    S.root.scatter([1200], [350], s=150, c=SL.RED, marker="D")
    S.text(1225, 350, f"outside: {int((~ok).sum())}", size=27, va="center")
    S.text(1180, 300, f"no pose: {int((~g.returned).sum())}", size=27, va="center", color=SL.MUTED)


# ------------------------------------------------------------------------------------------------ RANSAC and ICP
@functools.lru_cache(maxsize=None)
def _toy():
    rng = np.random.default_rng(4)
    n = 26
    A = rng.uniform([0, 0], [4.2, 3.2], (n, 2))
    th, sh = np.deg2rad(48), np.array([0.0, 0.0])
    c = A.mean(0)
    B = C.move2(A, th, sh, c) + rng.normal(0, 0.03, A.shape)
    wrong = np.zeros(n, bool)
    wrong[rng.choice(n, 11, replace=False)] = True
    match = np.arange(n)
    idx = np.flatnonzero(wrong)
    match[idx] = np.roll(idx, 3)
    return A, B, match, wrong


def _kabsch2(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, d]) @ U.T
    return R, qc - pc @ R.T


TRIES = [(0, 4, 12), (0, 2, 7), (2, 7, 21), (1, 2, 9), (0, 5, 11), (0, 1, 16)]


def _tries():
    A, B, match, wrong = _toy()
    out = []
    for tr in TRIES:
        R, t = _kabsch2(A[list(tr)], B[match[list(tr)]])
        res = np.linalg.norm(A @ R.T + t - B[match], axis=1)
        out.append((tr, R, t, res < 0.25))
    return out


def _toy_axes(S):
    A, B, match, wrong = _toy()
    OFF = np.array([6.3, 0.0])
    Bd = B + OFF
    ax = S.axes(60, 225, 1220, 700, off=True, equal=True)
    allp = np.concatenate([A, Bd])
    ax.set_xlim(allp[:, 0].min() - 0.5, allp[:, 0].max() + 0.5)
    ax.set_ylim(allp[:, 1].min() - 0.7, allp[:, 1].max() + 0.5)
    ax.text(A[:, 0].mean(), allp[:, 1].max() + 0.35, "scan 1", ha="center", fontsize=SL.px(30), color=SL.DARK,
            weight="bold")
    ax.text(Bd[:, 0].mean(), allp[:, 1].max() + 0.35, "scan 2", ha="center", fontsize=SL.px(30), color=SL.DARK,
            weight="bold")
    return ax, A, Bd, match, wrong, OFF


def ransac(S, show, t=0.0, T=1.0):
    ax, A, Bd, match, wrong, OFF = _toy_axes(S)
    tries = _tries()
    if show == "corr":
        for i in range(len(A)):
            C.line(ax, A[i], Bd[match[i]], color=SL.RED if wrong[i] else SL.BLUE, lw=2, alpha=0.75)
        _pts(ax, A, Bd)
        S.text(1330, 860, "Matches from local descriptors", size=34, color=SL.DARK, weight="bold")
        S.bullets(["FPFH describes the shape of the surface around a point",
                   "match points whose descriptors are similar"], x=1330, y=790, size=28, width=30)
        _legend(S, 1340, 450, [(SL.BLUE, "right match"), (SL.RED, "wrong match")])
        return
    if show == "ransac":
        span = max(T - 1.0, 1.0) / len(tries)
        k = min(int(t / span), len(tries) - 1)
        phase = (t - k * span) / span
    else:
        k, phase = len(tries) - 1, 1.0
    best = max(range(k + 1 if show == "ransac" else len(tries)), key=lambda q: tries[q][3].sum())
    if show == "ransac":
        tr, R, tv, inl = tries[k]
        for i in range(len(A)):
            C.line(ax, A[i], Bd[match[i]], color=SL.FAINT, lw=1.2, alpha=0.5)
        for i in tr:
            C.line(ax, A[i], Bd[match[i]], color=SL.GOLD, lw=5, z=6)
        _pts(ax, A, Bd)
        if phase > 0.3:
            Ad = A @ R.T + tv + OFF
            ax.scatter(Ad[:, 0], Ad[:, 1], s=200, facecolors="none", edgecolors=SL.VIOLET, lw=2.2, zorder=7)
            agree = [i for i in range(len(A)) if inl[i]]
            for i in agree:
                ax.scatter(*Bd[match[i]], s=210, c=SL.GREEN, zorder=8, ec="white", lw=1.2)
        S.text(1330, 880, f"Try {k + 1}", size=46, color=SL.DARK, weight="bold")
        S.bullets(["pick 3 matches at random", "compute the transform they imply",
                   "count the matches that agree"], x=1330, y=800, size=29, width=28,
                  highlight=0 if phase <= 0.3 else 2)
        if phase > 0.3:
            S.text(1330, 520, f"{int(inl.sum())} agree", size=44, color=SL.GREEN, weight="bold")
        b = tries[best][3].sum() if (best < k or phase > 0.3) else 0
        if b:
            S.text(1330, 440, f"best so far: {int(b)}", size=32, color=SL.MUTED)
        _legend(S, 1340, 330, [(SL.GOLD, "the 3 picked matches"), (SL.VIOLET, "scan 1 moved by that transform"),
                               (SL.GREEN, "matches that agree")], marker_ring=1)
        return
    if show == "best":
        tr, R, tv, inl = tries[best]
        for i in range(len(A)):
            C.line(ax, A[i], Bd[match[i]], color=SL.BLUE if inl[i] else SL.FAINT, lw=2.6 if inl[i] else 1.2,
                   alpha=1 if inl[i] else 0.4)
        _pts(ax, A, Bd)
        S.text(1330, 880, "Keep the largest\nagreeing group", size=38, color=SL.DARK, weight="bold")
        S.text(1330, 735, "wrong matches rarely agree\nwith each other", size=29, color=SL.INK)
        S.callout(1310, 430, 560, 220, "TEASER++", "finds the agreeing set with a robust, certifiable solver "
                  "instead of random tries", size=27, color=SL.VIOLET)
        S.callout(1310, 230, 560, 170, "remember", "agreement between matches: it comes back in CLANKER",
                  size=27, color=SL.ORANGE)


def _pts(ax, A, Bd):
    ax.scatter(A[:, 0], A[:, 1], s=90, c=SL.INK, zorder=5, ec="white", lw=1)
    ax.scatter(Bd[:, 0], Bd[:, 1], s=90, c=SL.INK, zorder=5, ec="white", lw=1)


def _legend(S, x, y, items, marker_ring=0):
    for k, (col, txt) in enumerate(items):
        S.root.plot([x - 10, x + 40], [y - 50 * k, y - 50 * k], color=col, lw=5)
        S.text(x + 60, y - 50 * k, txt, size=26, va="center")


@functools.lru_cache(maxsize=None)
def _icp_runs():
    """2-D point-to-point ICP on a wall outline: a good start converges, a bad start gets stuck."""
    rng = np.random.default_rng(2)
    poly = np.array([[0, 0], [5, 0], [5, 0.9], [5.6, 0.9], [5.6, 3.6], [0, 3.6]])
    pts = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        if np.allclose(a, [0, 3.6]):
            continue
        n = int(np.linalg.norm(b - a) / 0.09)
        pts.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a))
    tgt = np.concatenate(pts)
    from scipy.spatial import cKDTree
    tree = cKDTree(tgt)
    runs = {}
    for name, th, sh in (("good", 14, (0.55, -0.35)), ("bad", 115, (0.8, 0.3))):
        src = C.move2(tgt[::2], np.deg2rad(th), sh, tgt.mean(0)) + rng.normal(0, 0.015, tgt[::2].shape)
        cur = src.copy()
        its = [cur.copy()]
        for _ in range(30):
            _, nn = tree.query(cur)
            R, t = _kabsch2(cur, tgt[nn])
            cur = cur @ R.T + t
            its.append(cur.copy())
        runs[name] = its
    return tgt, runs


def icp_panel(ax, tgt, its, frac, nn_lines=True):
    from scipy.spatial import cKDTree
    k = frac * (len(its) - 1)
    i0 = int(np.floor(k))
    i1 = min(i0 + 1, len(its) - 1)
    w = k - i0
    cur = (1 - w) * its[i0] + w * its[i1]
    ax.scatter(tgt[:, 0], tgt[:, 1], s=22, c=SL.FAINT, lw=0, zorder=2)
    if nn_lines and frac < 0.98:
        _, nn = cKDTree(tgt).query(cur)
        for p, q in zip(cur[::2], tgt[nn][::2]):
            ax.plot([p[0], q[0]], [p[1], q[1]], color=SL.ORANGE, lw=1.2, alpha=0.8, zorder=3)
    ax.scatter(cur[:, 0], cur[:, 1], s=26, c=SL.BLUE, lw=0, zorder=4)
    return i0


def icp_anim(S, t, T):
    tgt, runs = _icp_runs()
    frac = min(max((t - 0.5) / max(T - 2.0, 1.0), 0), 1)
    frac = frac ** 0.6
    ax = S.axes(70, 235, 1000, 640, off=True, equal=True)
    allp = np.concatenate([tgt] + runs["good"][:1])
    ax.set_xlim(allp[:, 0].min() - 0.4, allp[:, 0].max() + 0.4), ax.set_ylim(allp[:, 1].min() - 0.4,
                                                                              allp[:, 1].max() + 0.4)
    it = icp_panel(ax, tgt, runs["good"], frac)
    S.text(570, 905, f"ICP from a good start: iteration {it}", size=30, color=SL.DARK, weight="bold", ha="center",
           va="top")
    ax2 = S.axes(1180, 470, 640, 400, off=True, equal=True)
    allp = np.concatenate([tgt] + runs["bad"][:1])
    ax2.set_xlim(allp[:, 0].min() - 0.3, allp[:, 0].max() + 0.3), ax2.set_ylim(allp[:, 1].min() - 0.3,
                                                                               allp[:, 1].max() + 0.3)
    icp_panel(ax2, tgt, runs["bad"], frac, nn_lines=False)
    S.text(1500, 905, "from a bad start", size=30, color=SL.DARK, weight="bold", ha="center", va="top")
    if frac > 0.97:
        S.text(1500, 455, "stuck in a wrong pose", size=30, color=SL.RED, weight="bold", ha="center", va="top")
    S.bullets(["pair every point with its nearest neighbour", "solve for the best small correction",
               "repeat until nothing changes"], x=1180, y=390, size=27, width=40, gap=12)


def ransac_icp(S, show, t=0.0, T=1.0):
    if show == "icp":
        return icp_anim(S, t, T)
    return ransac(S, show, t, T)


# ------------------------------------------------------------------------------------------------ learned aligners
def _mini_graph(ax, cx, cy, seed, scale=1.0, color=SL.BLUE):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-1, 1, (7, 2)) * scale + [cx, cy]
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (0, 4), (2, 6)):
        ax.plot(*zip(p[a], p[b]), color=SL.MUTED, lw=2, zorder=1)
    ax.scatter(p[:, 0], p[:, 1], s=260, c=[C.CAT[k] for k in range(7)], ec="white", lw=2, zorder=2)
    return p


def _box(S, x, y, w, h, text, color=SL.BLUE, size=28):
    S.root.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=16", fc=color + "18",
                                    ec=color, lw=3))
    S.root.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=SL.px(size), color=SL.DARK,
                weight="bold", linespacing=1.15)


def _harrow(S, x0, x1, y, color=SL.MUTED):
    S.root.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=3.5,
                                                                    mutation_scale=28))


def learned(S, show):
    if show == 0:
        ax = S.canvas(60, 420, 360, 480)
        _mini_graph(ax, 180, 360, 3, 120)
        _mini_graph(ax, 180, 110, 5, 100)
        S.text(240, 920, "two scene graphs", size=28, color=SL.MUTED, ha="center")
        _harrow(S, 430, 520, 660)
        _box(S, 530, 560, 330, 200, "neural network\n(trained)", SL.VIOLET, 30)
        _harrow(S, 870, 960, 660)
        ax2 = S.canvas(970, 470, 300, 380)
        rng = np.random.default_rng(1)
        for k in range(7):
            v = rng.uniform(0.2, 1, 6)
            for q in range(6):
                ax2.add_patch(FancyBboxPatch((10 + q * 46, 330 - k * 50), 40, 36, boxstyle="round,pad=0,rounding_size=6",
                                             fc=C.CAT[k], alpha=0.25 + 0.75 * v[q], ec="none"))
        S.text(1120, 920, "one vector per object", size=28, color=SL.MUTED, ha="center")
        _harrow(S, 1280, 1370, 660)
        _box(S, 1380, 560, 220, 200, "match\nsimilar\nvectors", SL.BLUE, 28)
        _harrow(S, 1610, 1690, 660)
        _box(S, 1700, 590, 150, 140, "pose", SL.GREEN, 32)
        S.text(80, 340, "SGAligner (2023): object vectors from points, relations and attributes",
               size=29, color=SL.INK)
        S.text(80, 285, "SG-PGM (2024): object matching as learned graph matching", size=29, color=SL.INK)
        return
    if show == 1:
        E = C.example()
        _box(S, 70, 850, 840, 70, "how they are trained and tested", SL.VIOLET, 28)
        _box(S, 1010, 850, 840, 70, "a real revisit", SL.ORANGE, 28)
        allp = [E["st_m"]] + list(E["pts_m"].values())
        b = C.bounds_of(*allp)
        ax = C.room_axes(S, 70, 300, 840, 530, b, pad=0.3)
        xm = (b[0] + b[1]) / 2
        for side, col, dx in (("L", SL.BLUE, -0.25), ("R", SL.ORANGE, 0.25)):
            allm = np.concatenate([E["st_m"]] + list(E["pts_m"].values()))
            keep = allm[:, 0] < xm + 0.6 if side == "L" else allm[:, 0] > xm - 0.6
            q = allm[keep] + [dx, 0]
            C.draw_points(ax, q, col, s=1.3, alpha=0.5)
        S.text(490, 270, "two overlapping parts of ONE scan:\nnothing moved, frames roughly aligned", size=27,
               color=SL.INK, ha="center", va="top")
        vd = C.visit_display(E, shift=(0, 0))
        moved = [i for i, g in E["gt"].items() if g == "moved"]
        allv = [C.vis(E, E["st_v"], vd)] + [C.vis(E, p, vd) for p in E["pts_v"].values()]
        ax2 = C.room_axes(S, 1010, 300, 840, 530, C.bounds_of(*allp, *allv), pad=0.3)
        C.draw_points(ax2, E["st_m"], C.STRUCT, s=1.0)
        for i, p in E["pts_m"].items():
            C.draw_points(ax2, p, SL.BLUE, s=1.2, alpha=0.45)
        C.draw_points(ax2, allv[0], "#c9c5ba", s=1.0)
        for j, p in E["pts_v"].items():
            C.draw_points(ax2, C.vis(E, p, vd), SL.RED if j in moved else SL.ORANGE, s=1.3, alpha=0.8)
        S.text(1430, 270, "two scans months apart: objects moved,\nthe new scan comes in any orientation", size=27,
               color=SL.INK, ha="center", va="top")
        return
    # capability table
    rows = [["Dense registration (FPFH + RANSAC / TEASER++)", "✓", "–", "✓"],
            ["Learned aligners (SGAligner, SG-PGM)", "✓", "–", "–"],
            ["CLANKER", "✓", "✓", "✓"]]
    bx = SL.table(S, 110, 820, ["Method", "pose without\na first guess", "says what\nmoved", "training-\nfree"], rows,
                  [900, 270, 270, 270], row_h=96, size=31, header_size=27, color_rows={2: SL.DARK},
                  bold_cells={(2, -1)})
    for key, val in bx.items():
        if not isinstance(key, tuple):
            continue
        (i, j), (x, y, w, h) = key, val
        if j == 2 and i < 2:
            S.box(x + 30, y + 10, w - 60, h - 20, color=SL.RED, lw=3)
    S.text(960, 330, "Both families give you a pose. Moved objects are treated as noise.", size=31, color=SL.MUTED,
           ha="center")


# ------------------------------------------------------------------------------------------------ cliques
@functools.lru_cache(maxsize=None)
def _clique_graph():
    import igraph as ig
    rng = np.random.default_rng(7)
    n = 11
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.3
    pos = np.stack([np.cos(ang), np.sin(ang)], 1)
    Q = [0, 2, 3, 6, 8]
    E = {(a, b) for a in Q for b in Q if a < b}
    while True:
        extra = set()
        for a in range(n):
            for b in range(a + 1, n):
                if (a, b) not in E and rng.random() < 0.22:
                    extra.add((a, b))
        g = ig.Graph(n=n, edges=list(E | extra))
        cl = g.largest_cliques()
        if len(cl) == 1 and sorted(cl[0]) == Q:
            return pos, Q, sorted(E), sorted(extra)


def clique(S, show):
    pos, Q, EQ, EX = _clique_graph()
    ax = S.axes(150, 230, 700, 700, off=True, equal=True)
    ax.set_xlim(-1.25, 1.25), ax.set_ylim(-1.25, 1.25)
    hl = show in ("clique", "why")
    for a, b in EX:
        ax.plot(*zip(pos[a], pos[b]), color=SL.FAINT, lw=2.5, zorder=1)
    for a, b in EQ:
        ax.plot(*zip(pos[a], pos[b]), color=SL.BLUE if hl else SL.FAINT, lw=5 if hl else 2.5, zorder=2)
    for k, p in enumerate(pos):
        inq = k in Q and hl
        ax.scatter(*p, s=1500, c=SL.BLUE if inq else "white", ec=SL.BLUE if inq else SL.MUTED, lw=3, zorder=3)
        ax.text(*p, chr(65 + k), ha="center", va="center", fontsize=SL.px(30), color="white" if inq else SL.INK,
                weight="bold", zorder=4)
    S.text(1000, 860, "Clique", size=44, color=SL.DARK, weight="bold")
    S.text(1000, 790, "a group of nodes in which every node\nis connected to every other node", size=30)
    if show in ("clique", "why"):
        S.text(1000, 640, "Maximum clique", size=40, color=SL.BLUE, weight="bold")
        S.text(1000, 575, "the largest such group: here " + ", ".join(chr(65 + k) for k in Q), size=30)
    if show == "why":
        S.callout(990, 250, 840, 230, "coming up",
                  "node = an object match between map and visit\nedge = the two matches agree with each other",
                  size=30, color=SL.ORANGE)
