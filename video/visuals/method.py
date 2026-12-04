"""Chapter 4: the method, step by step, on the example pair."""
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

import slides as SL
from visuals import common as C
from visuals import data as D

DEPENDS = ["common.py", "data.py"]
CHAIR = {23: "A", 26: "B"}


def prepare():
    C.example()
    moved_trace()


# ------------------------------------------------------------------------------------------------ data
@D.cached("moved_trace")
def moved_trace():
    """Re-run Step 4 on the example with the project's own functions and record what each stage tested."""
    import lifelong.moved as LM
    from lifelong.transforms import apply
    g1, g2 = D.graphs(*C.EX)
    r = D.reloc(*C.EX)
    cfg = D.cfg()
    mcfg = {**cfg["moved"], "descriptor": cfg["candidates"]}
    up = g1.floor_normal
    out = {"groups": [], "S": None}
    ctx = {"stage": None, "members": None}
    o_mb, o_mc, o_mg, o_ms, o_lsa = LM._moved_better, LM.max_clique, LM.moved_groups, LM.moved_singles, \
        LM.linear_sum_assignment

    def mb(M, fit, f0, pts, up_, c):
        ok = o_mb(M, fit, f0, pts, up_, c)
        if ctx["stage"] == "groups":
            out["groups"].append(dict(members=ctx["members"], fit=fit, f0=f0, tilt=LM.tilt_deg(M, up_),
                                      disp=LM.mean_displacement(M, pts), ok=ok))
        return ok

    def mc(A, costs=None, subset=None):
        q = o_mc(A, costs, subset)
        ctx["members"] = [(r.candidates[k].map_id, r.candidates[k].new_id) for k in q]
        return q

    def mg(*a, **k):
        ctx["stage"] = "groups"
        return o_mg(*a, **k)

    def ms(mapg, newg, used_map, used_new, *a, **k):
        ctx["stage"] = "singles"
        out["free_m"] = [i for i in mapg.object_ids() if i not in used_map]
        out["free_n"] = [j for j in newg.object_ids() if j not in used_new]
        return o_ms(mapg, newg, used_map, used_new, *a, **k)

    def lsa(Sm):
        out["S"] = np.array(Sm)
        return o_lsa(Sm)

    LM._moved_better, LM.max_clique, LM.moved_groups, LM.moved_singles, LM.linear_sum_assignment = mb, mc, mg, ms, lsa
    try:
        res = LM.detect_moved(g1, g2, r, cfg)
    finally:
        LM._moved_better, LM.max_clique, LM.moved_groups, LM.moved_singles, LM.linear_sum_assignment = \
            o_mb, o_mc, o_mg, o_ms, o_lsa
    out["moved"] = {m.map_id: m.new_id for m in res.moved}
    # one test replayed in full for the slides: the table (single object) and the ventilator (static re-check)
    clouds = LM._Clouds(g1, g2, r.T, mcfg["icp_voxel"])
    for i in (24, 18):
        mo, no = g1.objects[i], g2.objects[i]
        M, fit = LM.best_yaw_alignment(clouds.map([i]), clouds.new([i]), mo.centroid,
                                       apply(r.T, no.centroid[None])[0], up, mcfg)
        f0 = LM.overlap(clouds.map([i]), clouds.new([i]), np.eye(4), mcfg["icp_distances"][-1])
        out[i] = dict(M=M, fit=fit, f0=f0, tilt=LM.tilt_deg(M, up), disp=LM.mean_displacement(M, mo.points))
    return out


def _cv(E, vd):
    return {j: C.vis(E, c[None], vd)[0] for j, c in E["c_v"].items()}


def _name(E, i, side="m"):
    lab = E["lab_" + side][i]
    return f"chair {CHAIR[i]}" if lab == "chair" and i in CHAIR else lab


def _two_rooms(S, E, box=(60, 400, 1800, 530), alpha=0.22, pad=0.1):
    vd = C.visit_display(E)
    allm = [E["st_m"]] + list(E["pts_m"].values())
    allv = [C.vis(E, E["st_v"], vd)] + [C.vis(E, p, vd) for p in E["pts_v"].values()]
    ax = C.room_axes(S, *box, C.bounds_of(*allm, *allv), pad=pad)
    C.draw_points(ax, E["st_m"], C.STRUCT, s=1.2)
    C.draw_points(ax, allv[0], C.STRUCT, s=1.2)
    for i, p in E["pts_m"].items():
        C.draw_points(ax, p, C.color_of(i), s=1.6, alpha=alpha)
    for j, p in E["pts_v"].items():
        C.draw_points(ax, C.vis(E, p, vd), C.color_of(j), s=1.6, alpha=alpha)
    ytop = ax.get_ylim()[1]
    C.label(ax, (np.concatenate(allm)[:, 0].mean(), ytop), "map", size=28, color=SL.DARK, va="top", bg=False)
    C.label(ax, (np.concatenate(allv)[:, 0].mean(), ytop), "new visit", size=28, color=SL.DARK, va="top", bg=False)
    return ax, vd


# ------------------------------------------------------------------------------------------------ overview
STAGES = [("Objects", "cut both scans\ninto objects"), ("Descriptors", "size and height,\nno coordinates"),
          ("Candidates", "possible matches\nmap ↔ visit"), ("Static set", "largest set that\nagrees on distances"),
          ("Pose", "from the static set,\nor decline"), ("Moved", "test the rest\non their points")]


def _icon(ax, k, col):
    rng = np.random.default_rng(k)
    if k == 0:
        for q in range(6):
            c = rng.uniform([20, 20], [180, 110])
            ax.add_patch(Circle(c, rng.uniform(12, 22), fc=C.CAT[q], ec="none", alpha=0.8))
    elif k == 1:
        ax.add_patch(Polygon([[40, 20], [150, 20], [150, 90], [40, 90]], fc=col + "30", ec=col, lw=2.5))
        ax.annotate("", xy=(150, 108), xytext=(40, 108), arrowprops=dict(arrowstyle="<|-|>", color=SL.INK, lw=2))
        ax.annotate("", xy=(172, 90), xytext=(172, 20), arrowprops=dict(arrowstyle="<|-|>", color=SL.INK, lw=2))
    elif k == 2:
        L = np.stack([np.full(4, 45), np.linspace(20, 110, 4)], 1)
        R = np.stack([np.full(4, 155), np.linspace(20, 110, 4)], 1)
        for a, b in ((0, 1), (1, 0), (2, 2), (3, 3), (1, 2)):
            ax.plot(*zip(L[a], R[b]), color=SL.MUTED, lw=2)
        ax.scatter(*L.T, s=80, c=SL.INK, zorder=3), ax.scatter(*R.T, s=80, c=SL.INK, zorder=3)
    elif k == 3:
        ang = np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.3
        p = np.stack([100 + 55 * np.cos(ang), 65 + 50 * np.sin(ang)], 1)
        for a in range(5):
            for b in range(a + 1, 5):
                ax.plot(*zip(p[a], p[b]), color=col, lw=2)
        ax.scatter(*p[:5].T, s=90, c=col, zorder=3)
        ax.scatter(*p[5], s=90, c="white", ec=SL.MUTED, lw=2, zorder=3)
    elif k == 4:
        from matplotlib.patches import Arc
        ax.add_patch(Arc((100, 65), 110, 110, theta1=30, theta2=300, color=col, lw=4))
        ax.annotate("", xy=(150, 85), xytext=(140, 60), arrowprops=dict(arrowstyle="-|>", color=col, lw=3,
                                                                        mutation_scale=22))
        ax.text(100, 65, "T", ha="center", va="center", fontsize=SL.px(34), color=SL.DARK, weight="bold")
    elif k == 5:
        ax.add_patch(Polygon([[20, 30], [70, 30], [70, 75], [20, 75]], fc="none", ec=SL.FAINT, lw=2.5, ls="--"))
        ax.add_patch(Polygon([[125, 50], [175, 50], [175, 95], [125, 95]], fc=SL.RED + "40", ec=SL.RED, lw=2.5))
        ax.annotate("", xy=(120, 70), xytext=(75, 55), arrowprops=dict(arrowstyle="-|>", color=SL.INK, lw=2.5,
                                                                       mutation_scale=20))


def overview(S, show):
    n = len(STAGES)
    w, gap, x0, y0, h = 262, 46, 75, 520, 380
    for k, (name, desc) in enumerate(STAGES):
        x = x0 + k * (w + gap)
        on = show == k + 1
        col = SL.BLUE if on else (SL.DARK if show == 0 else SL.FAINT)
        S.root.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=20",
                                        fc=(SL.BLUE + "16") if on else "white", ec=col, lw=4 if on else 2.5))
        S.root.text(x + 30, y0 + h - 34, str(k + 1), fontsize=SL.px(34), color=col, weight="bold", va="top")
        S.root.text(x + 72, y0 + h - 36, name, fontsize=SL.px(29), color=SL.DARK if (on or show == 0) else SL.MUTED,
                    weight="bold", va="top")
        ax = S.canvas(x + 31, y0 + 120, 200, 130)
        _icon(ax, k, SL.BLUE if (on or show == 0) else SL.FAINT)
        S.root.text(x + w / 2, y0 + 30, desc, fontsize=SL.px(23), color=SL.INK if (on or show == 0) else SL.FAINT,
                    ha="center", va="bottom", linespacing=1.2)
        if k < n - 1:
            S.root.annotate("", xy=(x + w + gap - 4, y0 + h / 2), xytext=(x + w + 4, y0 + h / 2),
                            arrowprops=dict(arrowstyle="-|>", color=SL.MUTED, lw=2.5, mutation_scale=22))
    S.root.text(x0, y0 + h + 0, "", fontsize=1)
    S.text(75, 450, "input: two scans, the map and the new visit", size=28, color=SL.MUTED)
    tips = {1: "annotated objects from the dataset, or objects predicted by a frozen network (chapter 5)",
            2: "class, three extents and the height above the floor: the same in every frame",
            3: "same class and similar size: several candidates per object are allowed",
            4: "the maximum clique of distance-consistent candidates",
            5: "weighted Kabsch on the centres, then ICP; or an honest 'I don't know'",
            6: "fit a motion to every object outside the static set and test it on its points"}
    if show in tips:
        S.callout(75, 250, 1770, 150, f"step {show}: {STAGES[show - 1][0]}", tips[show], size=31)


# ------------------------------------------------------------------------------------------------ descriptors
OBJ = 12   # the couch


def _obj_frames(E, i=OBJ):
    up = E["up_m"]
    p = E["pts_m3"][i]
    d = E["h_m"][i] - up @ E["c_m3"][i]
    h = p @ up + d
    e1 = E["P"][:, 0] / np.linalg.norm(E["P"][:, 0])
    e1 -= up * (e1 @ up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    xy = np.stack([p @ e1, p @ e2], 1)
    from lifelong.graph import _min_area_rect_axes
    ax2 = _min_area_rect_axes(xy)
    if np.linalg.det(ax2) < 0:
        ax2[1] *= -1
    uv = xy @ ax2.T
    if np.ptp(uv[:, 0]) < np.ptp(uv[:, 1]):
        uv = uv[:, ::-1] * [1, -1]
    return uv, h


def descriptors(S, show):
    E = C.example()
    uv, h = _obj_frames(E)
    ext = E["ext_m"][OBJ]
    col = C.color_of(OBJ)
    # side view: major horizontal axis vs height
    ax = S.axes(80, 300, 760, 560, off=True, equal=True)
    u = uv[:, 0] - uv[:, 0].mean()
    ax.scatter(u, h, s=4, c=col, lw=0, alpha=0.8)
    ax.set_xlim(-1.3, 1.9), ax.set_ylim(-0.25, 1.75)
    S.text(460, 900, "side view", size=30, color=SL.MUTED, ha="center")
    ax2 = S.axes(980, 300, 840, 560, off=True, equal=True)
    v = uv - uv.mean(0)
    ax2.set_xlim(-1.4, 1.6), ax2.set_ylim(-1.0, 1.0)
    S.text(1400, 900, "top view (footprint)", size=30, color=SL.MUTED, ha="center")
    if show != "why":
        ax2.scatter(v[:, 0], v[:, 1], s=4, c=col, lw=0, alpha=0.8)
    if show in ("floor", "extents", "why", "radius"):
        ax.plot([-1.25, 1.45], [0, 0], color=SL.MUTED, lw=4)
        ax.text(1.42, -0.05, "floor", ha="right", va="top", fontsize=SL.px(26), color=SL.MUTED)
        C.arrow(ax, (-1.05, 0.0), (-1.05, 0.55), color=SL.GREEN, lw=4, ms=28)
        ax.text(-1.0, 0.6, "up", fontsize=SL.px(26), color=SL.GREEN, weight="bold")
        hc = E["h_m"][OBJ]
        ax.scatter([0], [hc], s=180, c=SL.INK, zorder=5)
        ax.annotate("", xy=(0.0, hc), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="<|-|>", color=SL.ORANGE,
                                                                         lw=3, mutation_scale=22), zorder=6)
        ax.text(0.06, hc / 2, f"h = {hc:.2f} m", fontsize=SL.px(30), color=SL.ORANGE, weight="bold", va="center")
    if show in ("extents", "why", "radius"):
        lo, hi = np.percentile(h, [2, 98])
        ax.annotate("", xy=(1.0, hi), xytext=(1.0, lo), arrowprops=dict(arrowstyle="<|-|>", color=SL.VIOLET, lw=3,
                                                                        mutation_scale=22))
        ax.text(1.08, (lo + hi) / 2, f"{ext[2]:.2f} m", fontsize=SL.px(28), color=SL.VIOLET, weight="bold",
                ha="left", va="center")
    if show in ("extents", "radius"):
        lo, hi = np.percentile(v, [2, 98], axis=0)
        ax2.add_patch(Polygon([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]], fc="none",
                              ec=SL.VIOLET, lw=3))
        ax2.text((lo[0] + hi[0]) / 2, hi[1] + 0.06, f"{ext[0]:.2f} m", fontsize=SL.px(28), color=SL.VIOLET,
                 weight="bold", ha="center", va="bottom")
        ax2.text(hi[0] + 0.06, (lo[1] + hi[1]) / 2, f"{ext[1]:.2f} m", fontsize=SL.px(28), color=SL.VIOLET,
                 weight="bold", va="center")
    if show == "radius":
        r = E["r_m"][OBJ]
        ax2.add_patch(Circle((0, 0), r, fc="none", ec=SL.ORANGE, lw=3, ls="--"))
        ax2.plot([0, r * 0.8], [0, -r * 0.6], color=SL.ORANGE, lw=3)
        ax2.text(r * 0.42, -r * 0.3 - 0.12, f"r = {r:.2f} m", fontsize=SL.px(28), color=SL.ORANGE, weight="bold",
                 ha="center")
    if show == "why":
        _why_minrect(S, ax2)
    # descriptor card
    rows = [("class", "couch", True), ("height", f"{E['h_m'][OBJ]:.2f} m", show != "obj"),
            ("extents", f"{ext[0]:.2f} × {ext[1]:.2f} × {ext[2]:.2f} m", show in ("extents", "why", "radius")),
            ("radius", f"{E['r_m'][OBJ]:.2f} m  (half the box diagonal)", show == "radius")]
    for k, (a, b, vis) in enumerate(rows):
        S.text(110 + k * 450, 262, a, size=24, color=SL.MUTED)
        S.text(110 + k * 450, 225, b if vis else "?", size=29, color=SL.DARK if vis else SL.FAINT, weight="bold")


def _why_minrect(S, ax):
    rng = np.random.default_rng(3)
    for k, cx in enumerate((-0.75, 0.85)):
        sq = rng.uniform(-0.45, 0.45, (500, 2))
        sq = sq[(np.abs(sq) > 0.38).any(1) | (rng.random(len(sq)) < 0.25)]
        th = np.deg2rad(8)
        q = C.move2(sq, th, (cx, 0), (0, 0)) + rng.normal(0, 0.01, sq.shape)
        ax.scatter(q[:, 0], q[:, 1], s=5, c=SL.MUTED, lw=0)
        _, _, vt = np.linalg.svd(q - q.mean(0))
        for d, s in ((vt[0], 0.55), (vt[1], 0.35)):
            ax.annotate("", xy=q.mean(0) + d * s, xytext=q.mean(0), arrowprops=dict(arrowstyle="-|>",
                                                                                   color=SL.ORANGE, lw=3.5,
                                                                                   mutation_scale=22))
        corners = C.move2(np.array([[-0.45, -0.45], [0.45, -0.45], [0.45, 0.45], [-0.45, 0.45]]), th, (cx, 0),
                          (0, 0))
        ax.add_patch(Polygon(corners, fc="none", ec=SL.BLUE, lw=3))
        ax.text(cx, 0.6, f"visit {k + 1}", ha="center", fontsize=SL.px(26), color=SL.DARK)
    ax.text(0.05, -0.92, "square table: principal axes (orange) jump around,\nthe smallest rectangle (blue) does not",
            ha="center", va="top", fontsize=SL.px(25), color=SL.INK)


# ------------------------------------------------------------------------------------------------ candidates
def candidates(S, show):
    E = C.example()
    if show in ("formula", "log"):
        S.formula(960, 820, r"$\kappa(a,b) = \sum_{k=1}^{3} \left|\, \log(e_{a,k}+\varepsilon) - \log(e_{b,k}+\varepsilon)"
                  r"\,\right| \;+\; \frac{|h_a - h_b|}{\sigma_h}$", size=48, ha="center")
        S.text(960, 715, "only for objects of the same class;   ε = 5 cm,   σh = 30 cm", size=30, color=SL.MUTED,
               ha="center")
        k = [c for c in E["cands"] if c[0] == OBJ and c[1] == OBJ][0]
        if show == "formula":
            S.callout(360, 330, 1200, 250, "example: the couch, map vs visit",
                      f"three extents and the height almost agree, so κ = {k[2]:.2f}\n"
                      "(a candidate needs κ ≤ 2.5)", size=32)
        else:
            rows = [["cup", "10 cm", "20 cm", f"{abs(np.log(0.25) - np.log(0.15)):.2f}"],
                    ["wardrobe", "2.00 m", "2.10 m", f"{abs(np.log(2.15) - np.log(2.05)):.2f}"]]
            SL.table(S, 420, 610, ["object", "size in the map", "size in the visit", "log difference"], rows,
                     [280, 300, 300, 300], row_h=80, size=32, header_size=26)
            S.text(960, 300, "the same 10 cm matter a lot for a cup, and very little for a wardrobe", size=31,
                   color=SL.DARK, ha="center", weight="bold")
        return
    ax, vd = _two_rooms(S, E, box=(60, 300, 1800, 630))
    cv = _cv(E, vd)
    nc = len(E["cands"])
    for (i, j, cost), ok in zip(E["cands"], E["ok"]):
        chair = E["lab_m"][i] == "chair"
        if show == "lines":
            col, lw, al = SL.MUTED, 2.2, 0.8
        elif show == "chairs":
            col, lw, al = (SL.GOLD, 4.5, 1.0) if chair else (SL.FAINT, 1.8, 0.5)
        else:
            col, lw, al = (SL.BLUE if ok else SL.RED), 2.8, 0.9
        C.line(ax, E["c_m"][i], cv[j], color=col, lw=lw, alpha=al, z=4)
    used_m = {c[0] for c in E["cands"]}
    used_v = {c[1] for c in E["cands"]}
    for i in used_m:
        C.node(ax, E["c_m"][i], C.color_of(i), r=15)
    for j in used_v:
        C.node(ax, cv[j], C.color_of(j), r=15)
    if show == "chairs":
        for i in CHAIR:
            C.label(ax, E["c_m"][i], f"chair {CHAIR[i]}", size=24, dy=16, color=SL.DARK)
            C.label(ax, cv[i], f"chair {CHAIR[i]}", size=24, dy=16, color=SL.DARK)
        S.text(960, 245, "each map chair gets a candidate with each visit chair: geometry will decide",
               size=31, ha="center", va="center", color=SL.DARK)
    elif show == "lines":
        S.text(960, 245, "a candidate: same class, cost κ ≤ 2.5, and among the 3 cheapest for either object",
               size=31, ha="center", va="center")
    else:
        nok = int(sum(E["ok"]))
        S.text(960, 262, f"{nc} candidates:", size=34, ha="right", va="center", weight="bold", color=SL.DARK)
        S.text(975, 262, f"{nok} correct, static", size=34, ha="left", va="center", weight="bold", color=SL.BLUE)
        S.text(975, 214, f"{nc - nok} wrong, or the object moved", size=34, ha="left", va="center", weight="bold",
               color=SL.RED)


# ------------------------------------------------------------------------------------------------ compatibility test
P1, P2_ = 16, 13


def compat(S, show):
    E = C.example()
    if show == "graph":
        return _compat_graph_intro(S)
    ax, vd = _two_rooms(S, E, box=(60, 470, 1800, 470))
    cv = _cv(E, vd)
    dm = float(np.linalg.norm(E["c_m3"][P1] - E["c_m3"][P2_]))
    dv = float(np.linalg.norm(E["c_v3"][P1] - E["c_v3"][P2_]))
    for c, lab in ((E["c_m"], ("a", "a′")), (cv, ("b", "b′"))):
        C.line(ax, c[P1], c[P2_], color=SL.BLUE, lw=4)
        for i, nm in zip((P1, P2_), lab):
            C.node(ax, c[i], SL.BLUE, r=17)
            C.label(ax, c[i], f"{nm}: {E['lab_m'][i]}", size=25, dy=16)
    C.label(ax, (E["c_m"][P1] + E["c_m"][P2_]) / 2, f"d = {dm:.2f} m", size=27, color=SL.BLUE, va="center", dy=-36)
    C.label(ax, (cv[P1] + cv[P2_]) / 2, f"d′ = {dv:.2f} m", size=27, color=SL.BLUE, va="center", dy=-36)
    S.formula(80, 405, r"$|\,d(a,a') - d(b,b')\,| \;\leq\; \tau$", size=46, ha="left")
    ra = max(E["r_m"][P1], E["r_v"][P1])
    rb = max(E["r_m"][P2_], E["r_v"][P2_])
    tau = 0.10 + 0.10 * (ra + rb)
    if show == "pair":
        S.text(80, 320, "if both matches are right and both objects stayed, the two distances are equal", size=30)
        S.text(80, 262, f"here: |{dm:.2f} − {dv:.2f}| = {abs(dm - dv):.2f} m", size=30, color=SL.BLUE,
               weight="bold")
    if show in ("tol", "height"):
        S.formula(900, 405, r"$\tau = \varepsilon + \beta\,(r_a + r_{a'})$" + r"$\quad\varepsilon = 10$ cm, $\beta = 0.1$",
                  size=38, ha="left")
    if show == "tol":
        S.text(80, 320, "measurements are noisy, and a large object that is only partly seen has a shifted centre",
               size=29)
        S.text(80, 262, f"desk and cabinet: τ = 0.10 + 0.10 × ({ra:.2f} + {rb:.2f}) = {tau:.2f} m;"
                        f"  {abs(dm - dv):.2f} ≤ {tau:.2f}  ✓", size=30, color=SL.BLUE, weight="bold")
    if show == "height":
        S.formula(80, 318, r"$|\,(h_a - h_{a'}) - (h_b - h_{b'})\,| \;\leq\; \tau$", size=38, ha="left")
        S.text(900, 318, "height differences must agree too", size=29, va="center")
        S.text(80, 242, "two candidates that reuse the same object never agree (one-to-one)", size=29,
               color=SL.MUTED)


def _compat_graph_intro(S):
    ax = S.canvas(160, 260, 800, 640)
    pos = {0: (150, 480), 1: (560, 540), 2: (650, 220), 3: (220, 140)}
    names = {0: "desk → desk", 1: "cabinet → cabinet", 2: "printer → printer", 3: "chair A → chair B"}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        ax.plot(*zip(pos[a], pos[b]), color=SL.BLUE, lw=5, zorder=1)
    ax.plot(*zip(pos[3], pos[0]), color=SL.FAINT, lw=2.5, ls=(0, (3, 3)), zorder=1)
    for k, p in pos.items():
        ax.scatter(*p, s=1300, c=SL.BLUE if k < 3 else "white", ec=SL.BLUE if k < 3 else SL.MUTED, lw=3, zorder=2)
        ax.text(p[0], p[1] - 62, names[k], ha="center", va="top", fontsize=SL.px(27), color=SL.DARK, weight="bold")
    S.text(1050, 840, "The compatibility graph", size=42, color=SL.DARK, weight="bold")
    S.bullets(["node = one candidate match", "edge = the two candidates pass the distance and height tests",
               "no edge = they cannot both be right"], x=1050, y=760, size=31, width=34, gap=26)


# ------------------------------------------------------------------------------------------------ the clique
def _cand_layout(E):
    n = len(E["cands"])
    order = [k for k in range(n) if E["ok"][k]] + [k for k in range(n) if not E["ok"][k]]
    ang = np.pi / 2 + np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {k: np.array([np.cos(a), np.sin(a)]) for k, a in zip(order, ang)}
    return pos


def _cand_name(E, k):
    i, j, _ = E["cands"][k]
    a, b = _name(E, i), _name(E, j, "v")
    return a if a == b else f"{a} → {b}"


def clique(S, show, t=0.0, T=1.0):
    E = C.example()
    A = E["A"]
    n = len(E["cands"])
    pos = _cand_layout(E)
    static_idx = [k for k, c in enumerate(E["cands"]) if (c[0], c[1]) in set(E["static"])]
    group_idx = [k for k, c in enumerate(E["cands"]) if any((c[0], c[1]) in set(g) for g in E["groups"])]
    ax = S.axes(90, 220, 1000, 720, off=True, equal=True)
    ax.set_xlim(-1.7, 1.7), ax.set_ylim(-1.22, 1.22)
    edges = [(a, b) for a in range(n) for b in range(a + 1, n) if A[a, b]]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(edges))
    if show == "nodes":
        m = 0
    elif show == "edges":
        m = int(round(len(edges) * min(max((t - 0.4) / max(T - 2.0, 1.0), 0), 1)))
    else:
        m = len(edges)
    shown = [edges[q] for q in order[:m]]
    for a, b in shown:
        both = E["ok"][a] and E["ok"][b]
        inS = show in ("clique", "why", "groups") and a in static_idx and b in static_idx
        inG = show == "groups" and a in group_idx and b in group_idx
        col = SL.GOLD if inS else (SL.ORANGE if inG else (SL.BLUE if both else SL.FAINT))
        ax.plot(*zip(pos[a], pos[b]), color=col, lw=5 if (inS or inG) else (3 if both else 2), zorder=2 if both else 1)
    for k in range(n):
        col = SL.BLUE if E["ok"][k] else SL.RED
        ring = SL.GOLD if (show in ("clique", "why", "groups") and k in static_idx) else (
            SL.ORANGE if (show == "groups" and k in group_idx) else "white")
        ax.scatter(*pos[k], s=900, c=col, ec=ring, lw=6 if ring != "white" else 2, zorder=4)
        p = pos[k] * 1.0
        ha = "left" if p[0] > 0.05 else ("right" if p[0] < -0.05 else "center")
        off = np.array([0.13 if ha == "left" else (-0.13 if ha == "right" else 0), 0.0])
        ax.text(*(p + off + (0, 0.13 if abs(p[0]) <= 0.05 and p[1] > 0 else (-0.13 if abs(p[0]) <= 0.05 else 0))),
                _cand_name(E, k), ha=ha, va="center", fontsize=SL.px(23), color=SL.INK, zorder=5)
    x = 1180
    S.root.scatter([x + 15], [880], s=500, c=SL.BLUE), S.text(x + 50, 880, "correct match, object stayed", size=27,
                                                            va="center")
    S.root.scatter([x + 15], [830], s=500, c=SL.RED), S.text(x + 50, 830, "wrong match, or the object moved", size=27,
                                                           va="center")
    S.text(x, 785, "(colours from the ground truth: the method does not know them)", size=22, color=SL.MUTED)
    if show in ("edges",):
        S.text(x, 680, f"edges so far: {m} of {len(edges)}", size=32, color=SL.DARK, weight="bold")
    if show in ("clique", "why", "groups"):
        S.text(x, 690, f"maximum clique: {len(static_idx)} matches", size=36, color=SL.GOLD, weight="bold")
        S.text(x, 640, "= the static set S", size=32, color=SL.DARK, weight="bold")
        nok = sum(E["ok"][k] for k in static_idx)
        S.text(x, 590, f"{nok} of {len(static_idx)} correct, nothing else", size=29, color=SL.INK)
    if show == "why":
        S.callout(x - 10, 260, 690, 260, "why it is robust", "a wrong match must agree with EVERY member of S, "
                  "not with one or two: very unlikely by chance", size=29, color=SL.GOLD)
    if show == "groups":
        S.callout(x - 10, 260, 690, 260, "next clique: a group",
                  "the couch and chair A agree with each other but not with the room: a candidate for "
                  "objects that moved together", size=28, color=SL.ORANGE)


# ------------------------------------------------------------------------------------------------ pose
def pose(S, show, t=0.0, T=1.0):
    E = C.example()
    if show in ("icp", "result"):
        return _icp_zoom(S, E, show, t, T)
    vd = C.visit_display(E)
    allm = [E["st_m"]] + list(E["pts_m"].values())
    allv = [C.vis(E, E["st_v"], vd)] + [C.vis(E, p, vd) for p in E["pts_v"].values()]
    ax = C.room_axes(S, 60, 225, 1130, 700, C.bounds_of(*allm, *allv), pad=0.1)
    a = SL.ease((t - 0.8) / max(T - 2.6, 1.0)) if show == "kabsch" else 0.0
    stat = E["static"]
    T_c = E["T_cen"]
    vis = lambda x: C.move2(x, (1 - a) * vd["theta"], (1 - a) * vd["shift"], vd["about"])  # noqa: E731
    C.draw_points(ax, E["st_m"], C.STRUCT, s=1.2)
    for i, _ in stat:
        C.draw_points(ax, E["pts_m"][i], SL.BLUE, s=1.8, alpha=0.35)
    C.draw_points(ax, vis(C.P2(E, C.apply(T_c, E["st_v3"]))), "#e9c7b5", s=1.0, alpha=0.6, z=3)
    for _, j in stat:
        C.draw_points(ax, vis(C.P2(E, C.apply(T_c, E["pts_v3"][j]))), SL.ORANGE, s=1.8, alpha=0.35, z=3)
    cen = {j: C.P2(E, C.apply(T_c, E["c_v3"][j][None]))[0] for _, j in stat}
    for i, j in stat:
        b = vis(cen[j][None])[0]
        C.line(ax, E["c_m"][i], b, color=SL.MUTED, lw=1.8, ls=(0, (3, 3)), z=5)
        C.node(ax, E["c_m"][i], SL.BLUE, r=17, z=6)
        ax.scatter(*b, s=330, facecolors="none", edgecolors=SL.ORANGE, lw=3.5, zorder=7)
    S.root.scatter([1250], [880], s=300, c=SL.BLUE), S.text(1280, 880, "static set, map", size=27, va="center")
    S.root.scatter([1250], [835], s=300, facecolors="none", edgecolors=SL.ORANGE, lw=3)
    S.text(1280, 835, "the same objects, visit", size=27, va="center")
    S.formula(1240, 700, r"$\min_{R,\,t}\;\sum_i\; w_i\,\Vert R\,b_i + t - a_i \Vert^2$", size=44)
    S.text(1240, 610, "closed form: Kabsch / Umeyama", size=28, color=SL.MUTED)
    if show == "weights":
        S.formula(1240, 500, r"$w_i = \frac{1}{0.1 + r_i}$", size=44)
        S.text(1470, 500, "large objects count less", size=28, va="center")
        S.formula(1240, 380, r"$n_{\mathrm{map}} = R\; n_{\mathrm{visit}}$", size=40)
        S.text(1540, 380, "floors agree", size=28, va="center")
        S.text(1240, 290, "(the up directions of the two floors are\nadded as one more pair of directions)", size=25,
               color=SL.MUTED, va="center")


def _icp_zoom(S, E, show, t, T):
    a = SL.ease((t - 0.8) / max(T - 2.6, 1.0)) if show == "icp" else 1.0
    Tt = C.interp_T(E["T_cen"], E["T_est"], a)
    up = E["up_m"]
    d = E["h_m"][16] - up @ E["c_m3"][16]
    c = E["c_m"][16]
    win = np.array([[c[0] - 1.9, c[0] + 0.9], [c[1] - 1.3, c[1] + 0.65]])

    def keep(x3, x2):
        h = x3 @ up + d
        m = (h > 0.25) & (h < 2.0)
        m &= (x2[:, 0] > win[0, 0]) & (x2[:, 0] < win[0, 1]) & (x2[:, 1] > win[1, 0]) & (x2[:, 1] < win[1, 1])
        return x2[m]
    mp3 = np.concatenate([E["st_m3"]] + list(E["pts_m3"].values()))
    vp3 = C.apply(Tt, np.concatenate([E["st_v3"]] + list(E["pts_v3"].values())))
    ax = S.axes(70, 225, 1060, 670, off=True, equal=True)
    ax.set_xlim(*win[0]), ax.set_ylim(*win[1])
    q = keep(mp3, C.P2(E, mp3))
    ax.scatter(q[:, 0], q[:, 1], s=9, c=SL.MUTED, lw=0, alpha=0.7)
    q = keep(vp3, C.P2(E, vp3))
    ax.scatter(q[:, 0], q[:, 1], s=9, c=SL.ORANGE, lw=0, alpha=0.7)
    ax.plot([win[0, 0] + 0.1, win[0, 0] + 0.6], [win[1, 0] + 0.08] * 2, color=SL.INK, lw=4)
    ax.text(win[0, 0] + 0.35, win[1, 0] + 0.12, "50 cm", ha="center", fontsize=SL.px(24), color=SL.INK)
    S.text(600, 935, "zoom on the desk corner, seen from above: map (grey) and visit (orange)", size=26,
           color=SL.MUTED, ha="center", va="top")
    from lifelong.metrics import pose_errors
    err = pose_errors(Tt, E["T_gt"])
    S.text(1220, 860, "Point-to-plane ICP" if show == "icp" else "After ICP", size=40, color=SL.DARK, weight="bold")
    S.text(1220, 790, "static objects + floor, walls, ceiling;\nthree scales: 30, 10, 5 cm", size=28, color=SL.MUTED,
           va="top")
    S.text(1220, 620, f"rotation error   {err['rre']:.2f}°", size=36, color=SL.DARK, weight="bold")
    S.text(1220, 560, f"translation error   {100 * err['rte']:.1f} cm", size=36, color=SL.DARK, weight="bold")
    S.text(1220, 490, f"start (centres only): {E['errors']['cen']['rre']:.2f}°, {100 * E['errors']['cen']['rte']:.1f} cm",
           size=27, color=SL.MUTED)
    if show == "result":
        S.callout(1210, 240, 640, 210, "teamwork", "the clique gives ICP a good start; ICP gives the rough "
                  "pose its precision", size=28, color=SL.GREEN)


# ------------------------------------------------------------------------------------------------ declining
def decline(S, show):
    titles = [("fewer than 3 static objects", "too_few"), ("objects nearly on one line", "line"),
              ("poor ICP fit: under 30% of points find a partner", "fit")]
    for k, (txt, kind) in enumerate(titles):
        x = 80 + k * 600
        on = show == k + 1
        vis = show >= k + 1
        col = SL.ORANGE if on else (SL.MUTED if vis else SL.GRID)
        S.root.add_patch(FancyBboxPatch((x, 430), 560, 500, boxstyle="round,pad=0,rounding_size=20",
                                        fc=(SL.ORANGE + "10") if on else "white", ec=col, lw=4 if on else 2.5))
        S.text(x + 30, 905, f"{k + 1}", size=40, color=col, weight="bold", va="top")
        S.text(x + 80, 900, SL.wrap(txt, 26), size=28, color=SL.DARK if vis else SL.FAINT, weight="bold", va="top",
               linespacing=1.15)
        if vis:
            ax = S.canvas(x + 40, 450, 480, 330)
            _decline_icon(ax, kind)
    if show >= 4:
        S.callout(80, 225, 1760, 175, "why decline?",
                  "a wrong pose is worse than no pose: with no pose the robot looks around some more; "
                  "with a wrong pose it writes garbage into its map", size=31, color=SL.BLUE)
    else:
        S.text(960, 330, "CLANKER returns no pose ⊥ when the evidence is too weak", size=34, color=SL.DARK,
               ha="center", weight="bold")


def _decline_icon(ax, kind):
    from matplotlib.patches import Arc
    if kind == "too_few":
        p = np.array([[150, 160], [330, 190]])
        ax.plot(*p.T, color=SL.FAINT, lw=2, ls="--")
        ax.scatter(*p.T, s=500, c=SL.BLUE, zorder=3)
        ax.add_patch(Arc((240, 175), 330, 140, theta1=200, theta2=340, color=SL.ORANGE, lw=3.5))
        ax.annotate("", xy=(395, 140), xytext=(385, 120), arrowprops=dict(arrowstyle="-|>", color=SL.ORANGE, lw=3,
                                                                          mutation_scale=24))
        ax.text(240, 40, "two points: the scan can\nstill spin around them", ha="center", fontsize=SL.px(25))
    elif kind == "line":
        p = np.stack([np.linspace(80, 400, 5), np.linspace(150, 230, 5)], 1)
        ax.plot(*p.T, color=SL.FAINT, lw=2, ls="--")
        ax.scatter(*p.T, s=320, c=SL.BLUE, zorder=3)
        ax.add_patch(Arc((240, 190), 120, 220, theta1=100, theta2=420, color=SL.ORANGE, lw=3.5))
        ax.text(240, 40, "spread across the line\nbelow 20 cm", ha="center", fontsize=SL.px(25))
    else:
        rng = np.random.default_rng(1)
        x = np.linspace(60, 420, 60)
        ax.scatter(x, 200 + 25 * np.sin(x / 40) + rng.normal(0, 3, len(x)), s=30, c=SL.MUTED)
        ax.scatter(x * 0.9 + 30, 140 + 30 * np.cos(x / 30) + rng.normal(0, 3, len(x)), s=30, c=SL.ORANGE)
        ax.text(240, 40, "the two scans do not\nfit together", ha="center", fontsize=SL.px(25))


# ------------------------------------------------------------------------------------------------ moved objects
def moved(S, show):
    E = C.example()
    tr = moved_trace()
    if show == "intro":
        return _moved_intro(S, E)
    if show == "tests":
        return _tests(S)
    if show == "example":
        return _table_example(S, E, tr)
    if show == "stage1":
        return _stage1(S, E, tr)
    if show == "stage2":
        return _stage2(S, E, tr)
    return _stage3(S, E, tr)


def _moved_intro(S, E):
    allm = [E["st_m"]] + list(E["pts_m"].values())
    ax = C.room_axes(S, 60, 220, 1150, 720, C.bounds_of(*allm), pad=0.1)
    C.draw_points(ax, E["st_v"], C.STRUCT, s=1.6)
    for j, p in E["pts_v"].items():
        C.draw_points(ax, p, SL.MUTED, s=2.2, alpha=0.55)
    for i, p in E["pts_m"].items():
        C.draw_points(ax, p, SL.ORANGE, s=2.2, alpha=0.55, z=4)
    for i, txt, col in ((16, "desk: lands on itself", SL.BLUE), (24, "table: lands on nothing", SL.RED)):
        C.label(ax, E["c_m"][i], txt, size=26, color=col, dy=40)
    S.root.scatter([1270], [860], s=300, c=SL.MUTED), S.text(1300, 860, "the new visit", size=28, va="center")
    S.root.scatter([1270], [810], s=300, c=SL.ORANGE)
    S.text(1300, 810, "map objects, placed with the pose", size=28, va="center")
    S.text(1260, 700, "Static objects overlap their old selves.\nMoved objects do not.", size=31, color=SL.DARK,
           weight="bold", va="top")


TESTS = [("fits", "≥ 60% of the points land within\n5 cm of the new object"),
         ("clearly better than staying", "the overlap rises by at least\n30 percentage points"),
         ("stays upright", "at most 15° of tilt"),
         ("really moves", "at least 10 cm on average")]


def _tests(S, results=None, x0=110, y0=560, w=830, h=170, gap=40, size=29):
    S.text(x0, 920, "A proposed motion M is accepted only if it passes all four tests", size=34, color=SL.DARK,
           weight="bold", va="top")
    for k, (head, body) in enumerate(TESTS):
        r, c = divmod(k, 2)
        x, y = x0 + c * (w + gap), y0 - r * (h + gap)
        S.root.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=18", fc=SL.BLUE + "10",
                                        ec=SL.BLUE, lw=2.5))
        S.text(x + 30, y + h - 22, f"{k + 1}  {head}", size=size + 2, color=SL.DARK, weight="bold", va="top")
        S.text(x + 70, y + h - 72, body, size=size - 2, color=SL.INK, va="top")
        if results:
            ok, val = results[k]
            S.text(x + w - 30, y + h / 2, val, size=30, color=SL.GREEN if ok else SL.RED, weight="bold",
                   ha="right", va="center")


def _table_example(S, E, tr):
    i = 24
    rec = tr[i]
    M = rec["M"]
    before = E["pts_m"][i]
    after = C.P2(E, C.apply(M, E["pts_m3"][i]))
    vis_t = E["pts_v"][i]
    ax = C.room_axes(S, 60, 225, 900, 715, C.bounds_of(before, after, vis_t), pad=0.35)
    C.draw_points(ax, E["st_m"], C.STRUCT, s=1.4)
    C.draw_points(ax, vis_t, SL.INK, s=7, alpha=0.6)
    C.draw_points(ax, before, SL.BLUE, s=7, alpha=0.8)
    C.draw_points(ax, after, SL.ORANGE, s=7, alpha=0.8, z=4)
    C.arrow(ax, before.mean(0), after.mean(0), color=SL.MUTED, lw=3, ms=24)
    S.root.scatter([1010], [880], s=280, c=SL.BLUE), S.text(1040, 880, "table in the map (before)", size=27,
                                                          va="center")
    S.root.scatter([1010], [835], s=280, c=SL.ORANGE), S.text(1040, 835, "after the proposed motion", size=27,
                                                            va="center")
    S.root.scatter([1010], [790], s=280, c=SL.INK), S.text(1040, 790, "table in the new visit", size=27, va="center")
    rows = [(rec["fit"] >= 0.6, f"fit {100 * rec['fit']:.0f}%"),
            (rec["fit"] - rec["f0"] >= 0.3, f"{100 * rec['f0']:.0f}% → {100 * rec['fit']:.0f}%"),
            (rec["tilt"] <= 15, f"tilt {rec['tilt']:.1f}°"),
            (rec["disp"] >= 0.1, f"moved {rec['disp']:.2f} m")]
    for k, ((head, _), (ok, val)) in enumerate(zip(TESTS, rows)):
        y = 690 - k * 95
        S.text(1010, y, ("✓ " if ok else "✗ ") + head, size=30, color=SL.GREEN if ok else SL.RED, weight="bold",
               va="center")
        S.text(1580, y, val, size=30, color=SL.INK, va="center")
    S.text(1010, 290, "all four pass: the table moved", size=31, color=SL.DARK, weight="bold", va="center")


def _stage1(S, E, tr):
    S.text(110, 920, "Stage 1: static recovery and re-check", size=36, color=SL.DARK, weight="bold", va="top")
    S.bullets(["objects outside the static set that already sit in place: labelled static",
               "every static match re-checked on its points: catches objects turned or shifted in place"],
              x=110, y=850, size=30, width=56, gap=24)
    # toy: a chair turned in place
    for k, (th, title) in enumerate(((0, "map"), (75, "visit: same centre, turned"))):
        ax = S.axes(1180 + k * 340, 470, 300, 330, off=True, equal=True)
        ax.set_xlim(-0.8, 0.8), ax.set_ylim(-0.8, 0.8)
        seat = np.array([[-0.35, -0.35], [0.35, -0.35], [0.35, 0.35], [-0.35, 0.35]])
        back = np.array([[-0.35, 0.35], [0.35, 0.35], [0.35, 0.5], [-0.35, 0.5]])
        for p in (seat, back):
            ax.add_patch(Polygon(C.move2(p, np.deg2rad(th)), fc=(SL.BLUE if k == 0 else SL.ORANGE) + "40",
                                 ec=SL.BLUE if k == 0 else SL.ORANGE, lw=3))
        ax.scatter([0], [0], s=80, c=SL.INK, zorder=4)
        S.text(1330 + k * 340, 450, title, size=24, color=SL.MUTED, ha="center", va="top")
    v = tr[18]
    S.callout(110, 240, 1720, 170, "in our room",
              f"the re-check flags the ventilator: overlap {100 * v['f0']:.0f}% in place, {100 * v['fit']:.0f}% after a "
              f"{100 * v['disp']:.0f} cm shift. It really stayed: our false alarm.", size=29, color=SL.ORANGE)


def _stage2(S, E, tr):
    S.text(110, 920, "Stage 2: groups", size=36, color=SL.DARK, weight="bold", va="top")
    S.text(110, 860, "each leftover clique of at least two objects gets one shared motion, tested like a single object",
           size=29, va="top")
    allm = [E["st_m"]] + list(E["pts_m"].values())
    ax = C.room_axes(S, 60, 225, 860, 560, C.bounds_of(*allm), pad=0.1)
    C.draw_points(ax, E["st_v"], C.STRUCT, s=1.2)
    for i, nm in ((12, "couch"), (23, "chair A")):
        C.draw_points(ax, E["pts_m"][i], SL.BLUE, s=2.4, alpha=0.7)
        C.draw_points(ax, E["pts_v"][i], SL.ORANGE, s=2.4, alpha=0.8)
        C.arrow(ax, E["c_m"][i], E["c_v"][i], color=SL.INK, lw=3, ms=24)
        C.label(ax, E["c_v"][i], nm, size=25, dy=16)
    S.root.scatter([980], [730], s=260, c=SL.BLUE), S.text(1010, 730, "map", size=27, va="center")
    S.root.scatter([1120], [730], s=260, c=SL.ORANGE), S.text(1150, 730, "new visit", size=27, va="center")
    for k, g in enumerate(tr["groups"][:2]):
        names = " + ".join(_name(E, i) for i, _ in g["members"])
        y = 600 - k * 180
        S.text(980, y, f"group {{{names}}}", size=30, color=SL.DARK, weight="bold", va="top")
        S.text(1000, y - 55, f"shared motion: fit {100 * g['fit']:.0f}%, tilt {g['tilt']:.0f}°  →  "
                             f"{'accepted' if g['ok'] else 'rejected'}", size=28,
               color=SL.GREEN if g["ok"] else SL.RED, va="top")
    S.text(980, 260, "they did not move together: the cliques were coincidences", size=27, color=SL.MUTED)


def _stage3(S, E, tr):
    S.text(110, 920, "Stage 3: single objects", size=36, color=SL.DARK, weight="bold", va="top")
    S.text(110, 860, "align every remaining same-class pair by ICP from 8 headings, then pick the cheapest "
                     "one-to-one assignment (Hungarian algorithm)", size=28, va="top", width=100)
    # eight headings of the chair footprint
    ax = S.axes(90, 260, 520, 520, off=True, equal=True)
    ax.set_xlim(-1.5, 1.5), ax.set_ylim(-1.5, 1.5)
    seat = np.array([[-0.18, -0.18], [0.18, -0.18], [0.18, 0.18], [-0.18, 0.18]])
    back = np.array([[-0.18, 0.18], [0.18, 0.18], [0.18, 0.26], [-0.18, 0.26]])
    for k in range(8):
        th = 2 * np.pi * k / 8
        c = 1.0 * np.array([np.cos(th), np.sin(th)])
        best = k == 3
        for p in (seat, back):
            ax.add_patch(Polygon(C.move2(p, th, c), fc=(SL.GREEN if best else SL.FAINT) + "55",
                                 ec=SL.GREEN if best else SL.MUTED, lw=3 if best else 1.5))
    ax.text(0, 0, "8 start\nheadings", ha="center", va="center", fontsize=SL.px(26), color=SL.DARK)
    # assignment matrix
    Sm = tr["S"]
    fm, fn = tr["free_m"], tr["free_n"]
    rows_k = [a for a, i in enumerate(fm) if (Sm[a] < 1e5).any()]
    cols_k = [b for b, j in enumerate(fn) if (Sm[:, b] < 1e5).any()]
    from scipy.optimize import linear_sum_assignment
    ra, ca = linear_sum_assignment(Sm)
    chosen = {(a, b) for a, b in zip(ra, ca) if Sm[a, b] < 1e5}
    cols = ["map \\ visit"] + [_name(E, fn[b], "v") for b in cols_k]
    rows = []
    bold = set()
    for ri, a in enumerate(rows_k):
        row = [_name(E, fm[a])]
        for ci, b in enumerate(cols_k):
            row.append("–" if Sm[a, b] >= 1e5 else f"{Sm[a, b]:.2f}")
            if (a, b) in chosen:
                bold.add((ri, ci + 1))
        rows.append(row)
    bx = SL.table(S, 700, 740, cols, rows, [230] + [190] * len(cols_k), row_h=70, size=28, header_size=24,
                  bold_cells=bold)
    for (ri, cj) in bold:
        x, y, w, h = bx[(ri, cj)]
        S.box(x + 20, y + 8, w - 40, h - 16, color=SL.GREEN, lw=3)
    S.text(700, bx["bottom"] - 30, "cost = descriptor + fit + distance; green: the chosen assignment", size=24,
           color=SL.MUTED, va="top")
    S.text(700, 300, "couch, table and both chairs: each moved,\neach matched to the right object", size=29,
           color=SL.GREEN, weight="bold")


# ------------------------------------------------------------------------------------------------ recap
ALGO = ["input: map graph, visit graph (objects with class, size, height)",
        "1  candidates  ←  same class and κ ≤ 2.5, 3 cheapest each way",
        "2  A  ←  distance and height tests between candidate pairs",
        "3  S  ←  maximum clique of A;   groups  ←  next cliques",
        "4  if |S| < 3, collinear, or ICP fit < 0.3:  return ⊥",
        "5  T  ←  weighted Kabsch on S (+ floor normals), then ICP",
        "6  moved  ←  re-check S, then groups, then single objects",
        "output: pose T (or ⊥), per-object static / moved + motion"]


def recap(S, show):
    S.root.add_patch(FancyBboxPatch((90, 330), 1740, 590, boxstyle="round,pad=0,rounding_size=20", fc=SL.BAND_BG,
                                    ec=SL.FAINT, lw=2))
    for k, ln in enumerate(ALGO):
        S.text(130, 885 - k * 70, ln, size=31, color=SL.DARK if k in (0, 7) else SL.INK,
               weight="bold" if k in (0, 7) else "normal", family="DejaVu Sans Mono", va="top")
    if show >= 1:
        for k, txt in enumerate(["no training", "no initial guess", "any frame", "0.24 s per pair*"]):
            x = 90 + k * 445
            S.root.add_patch(FancyBboxPatch((x, 215), 405, 85, boxstyle="round,pad=0,rounding_size=40",
                                            fc=SL.GREEN + "18", ec=SL.GREEN, lw=2.5))
            S.text(x + 202, 257, txt, size=31, color=SL.DARK, weight="bold", ha="center", va="center")
        S.text(1830, 205, "* once the objects are known", size=20, color=SL.MUTED, ha="right", va="top")
