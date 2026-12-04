"""Chapter 1: a robot revisits a room; the two tasks and why they are entangled."""
import numpy as np

import slides as SL
from visuals import common as C

DEPENDS = ["common.py"]
NAMES = {7: "door", 12: "couch", 23: "chair", 24: "table", 26: "chair"}


def prepare():
    C.example()


def _scene_bounds(E, vd):
    allm = [E["st_m"]] + list(E["pts_m"].values())
    allv = [C.vis(E, E["st_v"], vd)] + [C.vis(E, p, vd) for p in E["pts_v"].values()]
    return C.bounds_of(*allm, *allv)


def frame_icon(ax, xy, theta, size=0.7, color=SL.MUTED):
    """Small x/y axes glyph showing a coordinate frame."""
    o = np.asarray(xy)
    for v, lab in ((np.array([1.0, 0]), "x"), (np.array([0, 1.0]), "y")):
        d = C.rot2(theta) @ v * size
        C.arrow(ax, o, o + d, color=color, lw=2.5, ms=16)
        ax.text(*(o + d * 1.28), lab, fontsize=SL.px(20), color=color, ha="center", va="center", style="italic")


def revisit(S, show, t=0.0, T=1.0):
    E = C.example()
    vd = C.visit_display(E)
    ax = C.room_axes(S, 60, 262, 1800, 640, _scene_bounds(E, vd), pad=0.15)
    moved = [i for i, g in E["gt"].items() if g == "moved"]
    if show == "map":
        a = 0.0
    elif show == "visit":
        a = 0.0
    elif show == "align":
        a = SL.ease((t - 0.6) / max(T - 3.2, 0.5))
    else:
        a = 1.0
    map_grey = show in ("align", "moved")
    # the map
    C.draw_points(ax, E["st_m"], C.STRUCT, s=1.5)
    for i, p in E["pts_m"].items():
        col = C.MAP_OBJ if map_grey else C.color_of(i)
        if show == "moved" and i in moved:
            col = "#f3c2bd"
        C.draw_points(ax, p, col, s=2.6, alpha=0.8 if map_grey else 1.0)
    allm = np.concatenate([E["st_m"]] + list(E["pts_m"].values()))
    mx = allm[:, 0].mean()
    ytop = ax.get_ylim()[1]
    if a < 0.05:
        C.label(ax, (mx, ytop - 0.05), "Map: the first visit", size=30, color=SL.DARK, va="top", bg=False)
        frame_icon(ax, (allm[:, 0].min() - 0.2, allm[:, 1].min() - 0.1), 0.0)
    # the new visit
    if show != "map":
        st = C.vis(E, E["st_v"], vd, a)
        C.draw_points(ax, st, "#bdb9ae" if a > 0.98 else C.STRUCT, s=1.5, alpha=0.75 if a > 0.98 else 1.0, z=3)
        for j, p in E["pts_v"].items():
            col = C.color_of(j)
            if show == "moved":
                col = SL.RED if j in moved else SL.BLUE
            C.draw_points(ax, C.vis(E, p, vd, a), col, s=2.8, z=4, alpha=0.95 if show != "moved" or j in moved else 0.6)
        if a < 0.05:
            vx = st[:, 0].mean()
            C.label(ax, (vx, ytop - 0.05), "New visit: its own, unknown frame", size=30, color=SL.DARK, va="top",
                    bg=False)
            frame_icon(ax, (st[:, 0].min() + 0.2, st[:, 1].min() + 0.2), vd["theta"])
            ax.text(vx, st[:, 1].mean(), "?", fontsize=SL.px(130), color=SL.ORANGE, ha="center", va="center",
                    alpha=0.35, weight="bold", zorder=1)
    if show == "align":
        S.text(960, 222, "the unknown rigid transform T: rotate, then shift", size=30, color=SL.MUTED,
               ha="center", va="bottom", style="italic")
    if show == "moved":
        for i in moved:
            a0, b0 = E["c_m"][i], E["c_v"][i]
            if np.linalg.norm(a0 - b0) > 0.25:
                C.arrow(ax, a0, b0, color=SL.INK, lw=3, ms=24)
            C.label(ax, b0, NAMES[i], size=24, color=SL.RED, dy=16)
        # legend
        lx, ly = 1450, 860
        for k, (col, txt) in enumerate(((SL.BLUE, "stayed in place"), (SL.RED, "moved (new place)"),
                                        ("#f3c2bd", "where it used to be"))):
            S.root.scatter([lx], [ly - 46 * k], s=260, c=col, lw=0)
            S.text(lx + 26, ly - 46 * k, txt, size=26, va="center")


def _card(S, x, y, w, h, num, head, sub, color):
    from matplotlib.patches import FancyBboxPatch
    S.root.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=20", fc="white", ec=color,
                                    lw=3, zorder=2))
    S.root.scatter([x + 56], [y + h - 56], s=3600, c=color, lw=0, zorder=3)
    S.root.text(x + 56, y + h - 56, num, ha="center", va="center", color="white", fontsize=SL.px(40),
                weight="bold", zorder=4)
    S.text(x + 110, y + h - 30, head, size=40, color=SL.DARK, weight="bold", va="top")
    S.text(x + 110, y + h - 86, sub, size=28, color=SL.MUTED, va="top")


def tasks(S, show):
    E = C.example()
    vd = C.visit_display(E)
    moved = [i for i, g in E["gt"].items() if g == "moved"]
    big = show < 3
    y0, h = (225, 705) if big else (700, 230)
    _card(S, 70, y0, 860, h, "1", "Where am I?",
          "relocalization: the rigid transform T\nfrom the visit to the map, no guess", SL.BLUE)
    if big:
        ax = C.room_axes(S, 100, 250, 800, 500, _scene_bounds(E, vd), pad=0.05)
        C.draw_points(ax, E["st_m"], C.STRUCT, s=1.4)
        for i, p in E["pts_m"].items():
            C.draw_points(ax, p, C.color_of(i), s=2.0)
        st = C.vis(E, E["st_v"], vd)
        C.draw_points(ax, st, C.STRUCT, s=0.9)
        for j, p in E["pts_v"].items():
            C.draw_points(ax, C.vis(E, p, vd), C.color_of(j), s=1.2)
        allm = np.concatenate([E["st_m"]] + list(E["pts_m"].values()))
        ax.annotate("", xy=(allm[:, 0].max() + 0.2, allm[:, 1].mean()), xytext=(st[:, 0].min(), st[:, 1].mean()),
                    arrowprops=dict(arrowstyle="-|>", color=SL.BLUE, lw=4, mutation_scale=30,
                                    connectionstyle="arc3,rad=0.4"), zorder=8)
        ax.text((allm[:, 0].max() + st[:, 0].min()) / 2, allm[:, 1].max(), "T = ?", fontsize=SL.px(40),
                color=SL.BLUE, weight="bold", ha="center", va="bottom")
    if show >= 2:
        _card(S, 990, y0, 860, h, "2", "What moved?",
              "change detection: for every object,\nstayed or moved, and where to", SL.RED)
        if big:
            ax2 = C.room_axes(S, 1020, 250, 800, 500, C.bounds_of(*([E["st_m"]] + list(E["pts_m"].values()))),
                              pad=0.05)
            C.draw_points(ax2, E["st_v"], C.STRUCT, s=0.9)
            for i in moved:
                C.draw_points(ax2, E["pts_m"][i], "#f3c2bd", s=1.2)
            for j, p in E["pts_v"].items():
                C.draw_points(ax2, p, SL.RED if j in moved else SL.BLUE, s=1.3, alpha=1 if j in moved else 0.5)
            for i in moved:
                if np.linalg.norm(E["c_m"][i] - E["c_v"][i]) > 0.3:
                    C.arrow(ax2, E["c_m"][i], E["c_v"][i], color=SL.INK, lw=2.5, ms=18)
    if show >= 3:
        _cycle(S, 480, 420)
    if show >= 4:
        _lifelong(S, 1020, 330)


def _cycle(S, cx, cy):
    """Chicken-and-egg: pose needs static objects, static objects need the pose."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    r = S.root
    for (x, txt, col) in ((cx - 250, "the pose", SL.BLUE), (cx + 250, "which objects\nstayed", SL.RED)):
        r.add_patch(FancyBboxPatch((x - 140, cy - 55), 280, 110, boxstyle="round,pad=0,rounding_size=20",
                                   fc=col + "18", ec=col, lw=3, zorder=2))
        r.text(x, cy, txt, ha="center", va="center", fontsize=SL.px(30), color=SL.DARK, weight="bold", zorder=3,
               linespacing=1.1)
    for (a, b, rad, txt, ty) in (((cx - 110, cy + 50), (cx + 110, cy + 50), -0.45, "needs", cy + 140),
                                 ((cx + 110, cy - 50), (cx - 110, cy - 50), -0.45, "needs", cy - 140)):
        r.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=32,
                                    lw=3.5, color=SL.MUTED, zorder=1))
        r.text(cx, ty, txt, ha="center", va="center", fontsize=SL.px(26), color=SL.MUTED, style="italic")
    r.text(cx, cy - 205, "a chicken-and-egg problem", ha="center", va="center", fontsize=SL.px(30), color=SL.ORANGE,
           weight="bold")


def _lifelong(S, x, y):
    """One map kept alive over many visits."""
    from matplotlib.patches import FancyBboxPatch
    r = S.root
    days = ["visit 1", "visit 2", "visit 3", "visit 4"]
    for k, d in enumerate(days):
        bx = x + k * 210
        r.add_patch(FancyBboxPatch((bx, y + 120), 170, 110, boxstyle="round,pad=0,rounding_size=14",
                                   fc=SL.BAND_BG, ec=SL.FAINT, lw=2))
        r.text(bx + 85, y + 175, d, ha="center", va="center", fontsize=SL.px(26), color=SL.INK)
        if k < len(days) - 1:
            C_ = bx + 170
            r.annotate("", xy=(C_ + 40, y + 175), xytext=(C_, y + 175),
                       arrowprops=dict(arrowstyle="-|>", color=SL.MUTED, lw=2.5, mutation_scale=20))
    r.add_patch(FancyBboxPatch((x, y - 10), 800, 90, boxstyle="round,pad=0,rounding_size=14", fc=SL.BLUE + "14",
                               ec=SL.BLUE, lw=2.5))
    r.text(x + 400, y + 35, "one map, kept alive:\nrelocalize, then update only what moved", ha="center",
           va="center", fontsize=SL.px(26), color=SL.DARK, weight="bold", linespacing=1.25)
