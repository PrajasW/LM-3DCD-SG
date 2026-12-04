"""Title and roadmap."""
import numpy as np

import slides as SL
from visuals import common as C

DEPENDS = ["common.py"]


def prepare():
    C.example()


def hero(S, x, y, w, h, arrows=True):
    """The example room after relocalization: objects that stayed in blue, objects that moved in red."""
    E = C.example()
    moved = [i for i, g in E["gt"].items() if g == "moved"]
    allp = [E["st_m"]] + list(E["pts_m"].values()) + list(E["pts_v"].values())
    ax = C.room_axes(S, x, y, w, h, C.bounds_of(*allp), pad=0.1)
    C.draw_points(ax, E["st_v"], C.STRUCT, s=1.6)
    for i in moved:
        C.draw_points(ax, E["pts_m"][i], "#f3c2bd", s=3)
    for j, p in E["pts_v"].items():
        C.draw_points(ax, p, SL.RED if j in moved else SL.BLUE, s=3, alpha=0.9 if j in moved else 0.55, z=3)
    if arrows:
        for i in moved:
            a, b = E["c_m"][i], E["c_v"][i]
            if np.linalg.norm(a - b) > 0.3:
                C.arrow(ax, a, b, color=SL.INK, lw=3, ms=24)
    return ax


def title(S, show):
    S.no_tag()
    S.text(100, 870, "CLANKER", size=120, color=SL.DARK, weight="bold", va="top")
    S.text(104, 718, "Training-free relocalization and moved-object\ndetection on object-level 3D scene graphs",
           size=36, color=SL.INK, va="top", linespacing=1.3)
    S.root.plot([104, 900], [600, 600], color=SL.BLUE, lw=3)
    if show >= 1:
        S.text(104, 568, "1   Where am I in my old map?", size=34, color=SL.DARK, weight="bold")
        S.text(104, 508, "2   Which objects moved since last time?", size=34, color=SL.DARK, weight="bold")
        S.text(104, 440, "no training  ·  no initial guess  ·  any frame", size=28, color=SL.MUTED)
    if show >= 2:
        S.text(104, 345, "Ch Shreyash  ·  Farzana S  ·  Prajas Wadekar", size=30, color=SL.INK, weight="bold")
        S.text(104, 295, "IIIT Hyderabad  ·  Mobile Robotics course project", size=26, color=SL.MUTED)
    hero(S, 1000, 230, 840, 700, arrows=show >= 1)
    S.text(1420, 248, "a real room, revisited: blue stayed, red moved", size=22, color=SL.MUTED, ha="center",
           va="bottom", style="italic")


ITEMS = [("The problem", "where am I, and what moved?"),
         ("Background", "scene graphs, rigid transforms, RANSAC, cliques, ICP"),
         ("The key idea", "static objects keep their distances"),
         ("The method", "step by step, on a real room"),
         ("Objects without labels", "a frozen 3D encoder instead of annotation"),
         ("Experiments", "every result, and what it lets us conclude"),
         ("Failures and limits", "where it breaks, and a recap")]


def roadmap(S, show):
    n = len(ITEMS)
    x0, x1, y = 170, 1750, 760
    xs = np.linspace(x0, x1, n)
    S.root.plot([x0, x1], [y, y], color=SL.GRID, lw=6, zorder=1, solid_capstyle="round")
    act = show - 1
    for k, (xk, (name, desc)) in enumerate(zip(xs, ITEMS)):
        on = k == act
        done = act >= 0 and k < act
        col = SL.BLUE if on else (SL.LIGHTBLUE if done else (SL.DARK if act < 0 else SL.FAINT))
        r = 46 if on else 34
        S.root.scatter([xk], [y], s=(2 * r) ** 2 * 0.52, c="white", ec=col, lw=5 if on else 3.5, zorder=3)
        S.root.text(xk, y, str(k + 1), ha="center", va="center", fontsize=SL.px(40 if on else 30), color=col,
                    weight="bold", zorder=4)
        S.text(xk, y - 70, SL.wrap(name, 13), size=27 if on else 25, color=SL.DARK if (on or act < 0) else SL.MUTED,
               weight="bold", ha="center", va="top", linespacing=1.15)
    if act >= 0:
        name, desc = ITEMS[act]
        S.callout(330, 300, 1260, 170, f"Part {act + 1}:  {name}", desc[0].upper() + desc[1:] + ".", color=SL.BLUE,
                  size=36, title_size=28)
    else:
        S.text(960, 380, "Seven parts. Every new word is explained when it first appears.",
               size=30, color=SL.MUTED, ha="center", va="center")
