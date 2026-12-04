"""Chapter 3: the invariant: objects that did not move keep their mutual distances."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import slides as SL
from visuals import common as C

DEPENDS = ["common.py"]
A_, B_, M_ = 16, 13, 12        # desk, cabinet (static), couch (moved)


def prepare():
    C.example()


def d3(E, key, i, j):
    return float(np.linalg.norm(E[key][i] - E[key][j]))


def invariant(S, show):
    if show == "summary":
        return _summary(S)
    if show == "groups":
        return _groups(S)
    E = C.example()
    vd = C.visit_display(E)
    allm = [E["st_m"]] + list(E["pts_m"].values())
    allv = [C.vis(E, E["st_v"], vd)] + [C.vis(E, p, vd) for p in E["pts_v"].values()]
    ax = C.room_axes(S, 60, 320, 1800, 615, C.bounds_of(*allm, *allv), pad=0.1)
    C.draw_points(ax, E["st_m"], C.STRUCT, s=1.4)
    for i, p in E["pts_m"].items():
        C.draw_points(ax, p, C.color_of(i), s=2.0, alpha=0.25)
    keys = [A_, B_] + ([M_] if show == "moved" else [])
    for i in keys:
        C.draw_points(ax, E["pts_m"][i], C.color_of(i), s=2.4, alpha=0.9)
    vis = show != "map"
    if vis:
        C.draw_points(ax, allv[0], C.STRUCT, s=1.4)
        for j, p in E["pts_v"].items():
            C.draw_points(ax, C.vis(E, p, vd), C.color_of(j), s=2.0, alpha=0.25 if j not in keys else 0.9)
    cm = E["c_m"]
    cv = {j: C.vis(E, c[None], vd)[0] for j, c in E["c_v"].items()}
    dm = d3(E, "c_m3", A_, B_)
    dv = d3(E, "c_v3", A_, B_)
    C.line(ax, cm[A_], cm[B_], color=SL.BLUE, lw=4)
    for i in (A_, B_):
        C.node(ax, cm[i], SL.BLUE, r=18)
        C.label(ax, cm[i], E["lab_m"][i], size=26, dy=18)
    C.label(ax, (cm[A_] + cm[B_]) / 2, f"{dm:.2f} m", size=30, color=SL.BLUE, va="center", dy=-40)
    ytop = ax.get_ylim()[1]
    C.label(ax, (np.concatenate(allm)[:, 0].mean(), ytop), "map", size=32, color=SL.DARK, va="top", bg=False)
    if vis:
        C.label(ax, (np.concatenate(allv)[:, 0].mean(), ytop), "new visit (rotated, shifted)", size=32,
                color=SL.DARK, va="top", bg=False)
        C.line(ax, cv[A_], cv[B_], color=SL.BLUE, lw=4)
        for j in (A_, B_):
            C.node(ax, cv[j], SL.BLUE, r=18)
            C.label(ax, cv[j], E["lab_v"][j], size=26, dy=18)
        C.label(ax, (cv[A_] + cv[B_]) / 2, f"{dv:.2f} m", size=30, color=SL.BLUE, va="center", dy=-40)
    if show == "moved":
        dm2, dv2 = d3(E, "c_m3", A_, M_), d3(E, "c_v3", A_, M_)
        C.line(ax, cm[A_], cm[M_], color=SL.RED, lw=4, ls=(0, (3, 2)))
        C.line(ax, cv[A_], cv[M_], color=SL.RED, lw=4, ls=(0, (3, 2)))
        for c, lab in ((cm[M_], E["lab_m"][M_]), (cv[M_], E["lab_v"][M_])):
            C.node(ax, c, SL.RED, r=18)
            C.label(ax, c, lab, size=26, dy=18, color=SL.RED)
        C.label(ax, (cm[A_] + cm[M_]) / 2, f"{dm2:.2f} m", size=30, color=SL.RED, va="center", dx=70)
        C.label(ax, (cv[A_] + cv[M_]) / 2, f"{dv2:.2f} m", size=30, color=SL.RED, va="center", dx=70)
    # bottom strip
    if show == "map":
        S.text(960, 265, f"distance between the centres of the desk and the cabinet: {dm:.2f} m", size=32,
               ha="center", va="center")
    elif show == "visit":
        S.text(960, 265, f"map {dm:.2f} m    =    visit {dv:.2f} m:   rotations and shifts do not change distances",
               size=32, ha="center", va="center", color=SL.DARK, weight="bold")
    else:
        dm2, dv2 = d3(E, "c_m3", A_, M_), d3(E, "c_v3", A_, M_)
        S.text(960, 285, f"desk–cabinet: {dm:.2f} m = {dv:.2f} m  (both stayed)", size=31, ha="center",
               va="center", color=SL.BLUE, weight="bold")
        S.text(960, 235, f"desk–couch: {dm2:.2f} m ≠ {dv2:.2f} m  (the couch moved)", size=31, ha="center",
               va="center", color=SL.RED, weight="bold")


def _summary(S):
    S.text(960, 880, "Objects that did not move keep their mutual distances,\nwhatever the frame.", size=48,
           color=SL.DARK, weight="bold", ha="center", va="top", linespacing=1.25)
    S.formula(960, 690, r"$\Vert c_a - c_{a'} \Vert_{\mathrm{map}} \;=\; \Vert c_b - c_{b'} \Vert_{\mathrm{visit}}$"
              r"$\quad$ if $a{=}b$ and $a'{=}b'$ stayed", size=40, ha="center")
    r = S.root
    for k, (txt, col) in enumerate((("1   find the objects that stayed\n     using distances only", SL.BLUE),
                                    ("2   compute the pose\n     from those objects", SL.GREEN))):
        x = 230 + k * 820
        r.add_patch(FancyBboxPatch((x, 300), 640, 190, boxstyle="round,pad=0,rounding_size=20", fc=col + "16",
                                   ec=col, lw=3))
        r.text(x + 40, 395, txt, fontsize=SL.px(32), color=SL.DARK, weight="bold", va="center", linespacing=1.2)
    r.annotate("", xy=(1040, 395), xytext=(880, 395), arrowprops=dict(arrowstyle="-|>", lw=4, color=SL.MUTED,
                                                                      mutation_scale=34))
    S.text(960, 250, "no pose needed for step 1: the chicken-and-egg loop is broken", size=30, color=SL.ORANGE,
           ha="center", va="center", weight="bold")


def _furniture(ax, origin, theta, col, alpha=1.0):
    """Toy table with two chairs (metres), placed at origin with heading theta; returns the three centres."""
    from visuals.common import move2
    parts = [np.array([[-0.6, -0.4], [0.6, -0.4], [0.6, 0.4], [-0.6, 0.4]]),
             np.array([[-0.25, 0.55], [0.25, 0.55], [0.25, 0.95], [-0.25, 0.95]]),
             np.array([[-0.25, -0.95], [0.25, -0.95], [0.25, -0.55], [-0.25, -0.55]])]
    cs = []
    for p in parts:
        q = move2(p, theta, origin, (0, 0))
        ax.add_patch(plt_poly(q, col, alpha))
        cs.append(q.mean(0))
    return cs


def plt_poly(q, col, alpha):
    from matplotlib.patches import Polygon
    return Polygon(q, closed=True, fc=col + "40", ec=col, lw=3, alpha=alpha, zorder=3)


def _groups(S):
    for k, (title, org, th) in enumerate((("before", (1.4, 1.6), 0.0), ("after", (2.9, 2.0), np.deg2rad(35)))):
        ax = S.axes(110 + k * 880, 320, 820, 500, off=True, equal=True)
        ax.set_xlim(-0.3, 5.3), ax.set_ylim(-0.3, 3.6)
        ax.add_patch(Rectangle((0, 0), 5.0, 3.3, fc="none", ec=SL.FAINT, lw=3))
        ax.add_patch(plt_poly(np.array([[4.0, 0.1], [4.9, 0.1], [4.9, 1.2], [4.0, 1.2]]), SL.MUTED, 1))
        ax.add_patch(plt_poly(np.array([[0.1, 2.6], [1.6, 2.6], [1.6, 3.2], [0.1, 3.2]]), SL.MUTED, 1))
        cs = _furniture(ax, org, th, SL.ORANGE)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            ax.plot(*zip(cs[a], cs[b]), color=SL.ORANGE, lw=3, ls=(0, (2, 2)), zorder=4)
        for c in cs:
            ax.scatter(*c, s=120, c=SL.ORANGE, ec="white", lw=1.5, zorder=5)
        shelf = np.array([4.45, 0.65])
        ax.plot(*zip(cs[0], shelf), color=SL.RED, lw=2.5, zorder=2)
        ax.scatter(*shelf, s=120, c=SL.MUTED, zorder=5)
        d01 = np.linalg.norm(cs[0] - cs[1])
        box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)

        def side(a, b, dist):           # a point beside the segment's midpoint, on its left
            v = (b - a) / np.linalg.norm(b - a)
            return (a + b) / 2 + dist * np.array([-v[1], v[0]])
        ax.text(*side(cs[0], cs[1], 0.62 if k == 0 else -0.62), f"{d01:.2f} m", fontsize=SL.px(25),
                color=SL.ORANGE, weight="bold", ha="center", va="center", bbox=box, zorder=6)
        ax.text(*side(cs[0], shelf, -0.3), f"{np.linalg.norm(cs[0] - shelf):.2f} m", fontsize=SL.px(25),
                color=SL.RED, weight="bold", ha="center", va="center", bbox=box, zorder=6)
        S.text(110 + k * 880 + 410, 860, title, size=34, color=SL.DARK, weight="bold", ha="center")
    S.text(960, 238, "table and chairs moved together: distances inside the group are kept (orange),\n"
                     "distances to the rest of the room change (red)", size=29, ha="center", va="center",
           color=SL.INK)
