"""Shared figure data and drawing helpers for the video: the worked example pair and top-down room drawings.

The walkthrough pair is 10b17940 / c2d99349 (19 map objects, 16 visit objects, 5 annotated moves; every CLANKER
variant relocalizes it). Everything is precomputed once with the project's own code and pickled (data.cached).
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import slides as SL
from visuals import data as D

EX = ("10b17940", "c2d99349")

# Object colours: a fixed categorical order (never cycled by rank), softened for dense point drawings.
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100", "#e87ba4", "#3fa7b5", "#a5673f", "#7b8a2e",
       "#c2468e", "#4f6bd8", "#d9822b", "#2f9e6a", "#8e5cc4", "#c9a227", "#5aa0d8", "#b85450", "#63a36b"]
STRUCT = "#d6d3ca"
MAP_OBJ = "#b8b5ab"


@D.cached("example")
def example():
    """Everything the method slides draw about the example pair, in plain arrays (2-D = room top-down view)."""
    import pandas as pd
    from make_figures_final import room_frame
    from lifelong.transforms import apply
    ref, rescan = EX
    g1, g2 = D.graphs(ref, rescan)
    r = D.reloc(ref, rescan)
    p = D.find_pair(ref, rescan)
    T_gt = np.asarray(p["T_gt"])
    from lifelong.graph import _min_area_rect_axes
    proj0 = room_frame(g1)
    ax2 = _min_area_rect_axes(proj0(g1.structure_points()[::7]))      # walls parallel to the drawing axes
    if np.linalg.det(ax2) < 0:
        ax2[1] *= -1
    proj = lambda x: proj0(x) @ ax2.T  # noqa: E731
    rng = np.random.default_rng(0)

    def sub(x, n):
        return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]

    E = {"T_gt": T_gt, "T_est": r.T, "T_cen": r.T_centroid, "fitness": r.fitness}
    # projection basis so other modules can project 3-D points the same way
    probe = np.eye(3)
    o = proj(np.zeros((1, 3)))[0]
    E["P"] = np.stack([proj(probe[k:k + 1])[0] - o for k in range(3)])     # (3, 2): p_2d = p @ P + o
    E["o"] = o
    E["lab_m"] = {i: ob.label for i, ob in g1.objects.items()}
    E["lab_v"] = {j: ob.label for j, ob in g2.objects.items()}
    E["pts_m"] = {i: proj(sub(ob.points, 1800)) for i, ob in g1.objects.items()}
    E["pts_m3"] = {i: sub(ob.points, 1800) for i, ob in g1.objects.items()}
    E["pts_v3"] = {j: sub(ob.points, 1800) for j, ob in g2.objects.items()}            # visit frame (T_rand)
    E["pts_v"] = {j: proj(apply(T_gt, x)) for j, x in E["pts_v3"].items()}             # truly aligned
    E["st_m3"] = sub(g1.structure_points(), 30000)
    E["st_v3"] = sub(g2.structure_points(), 30000)
    E["st_m"] = proj(E["st_m3"])
    E["st_v"] = proj(apply(T_gt, E["st_v3"]))
    E["c_m"] = {i: proj(ob.centroid[None])[0] for i, ob in g1.objects.items()}
    E["c_v"] = {j: proj(apply(T_gt, ob.centroid[None]))[0] for j, ob in g2.objects.items()}
    E["c_m3"] = {i: ob.centroid for i, ob in g1.objects.items()}
    E["c_v3"] = {j: ob.centroid for j, ob in g2.objects.items()}
    E["h_m"] = {i: ob.height_center for i, ob in g1.objects.items()}
    E["h_v"] = {j: ob.height_center for j, ob in g2.objects.items()}
    E["r_m"] = {i: ob.radius for i, ob in g1.objects.items()}
    E["r_v"] = {j: ob.radius for j, ob in g2.objects.items()}
    E["ext_m"] = {i: ob.extents for i, ob in g1.objects.items()}
    E["up_m"] = g1.floor_normal
    E["n_points_m"] = int(sum(len(ob.points) for ob in g1.objects.values()) + len(g1.structure_points()))
    from make_figures import DRAWN_RELATIONS
    E["edges_m"] = [(a, b, rel) for a, b, rel in g1.edges if rel in DRAWN_RELATIONS]
    E["n_scan_points"] = int(len(D.scan(p["ref"]).points))
    E["n_pts_obj"] = {i: len(ob.points) for i, ob in g1.objects.items()}
    # ground truth and predictions per map object (the evaluation's own rows)
    mo = D.moved_objects()
    rows = mo[(mo.method == "ours") & mo.ref.str.startswith(ref) & mo.rescan.str.startswith(rescan)]
    E["gt"] = dict(zip(rows.map_id, rows["gt"]))
    E["gt_disp"] = dict(zip(rows.map_id, rows.gt_disp))
    E["pred"] = dict(zip(rows.map_id, rows.pred))
    E["pred_disp"] = dict(zip(rows.map_id, rows.pred_disp))
    # Steps 1-3 internals
    E["cands"] = [(c.map_id, c.new_id, c.cost) for c in r.candidates]
    E["ok"] = [c.map_id == c.new_id and E["gt"].get(c.map_id) == "static" for c in r.candidates]
    E["A"] = r.A
    E["static"] = list(r.static_pairs)
    E["groups"] = [list(g) for g in r.moved_groups]
    m = D.moved(ref, rescan)
    E["motions"] = {mm.map_id: {"new": mm.new_id, "M": mm.M, "disp": mm.displacement, "fit": mm.fitness}
                    for mm in m.moved}
    E["errors"] = {}
    from lifelong.metrics import pose_errors
    E["errors"]["est"] = pose_errors(r.T, T_gt)
    E["errors"]["cen"] = pose_errors(r.T_centroid, T_gt)
    return E


def P2(E, x3):
    """Project 3-D map-frame points with the example's top-down basis."""
    return np.asarray(x3) @ E["P"] + E["o"]


def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def move2(x, theta=0.0, shift=(0.0, 0.0), about=(0.0, 0.0)):
    """2-D rigid motion of drawn points: rotate by theta about `about`, then shift."""
    about = np.asarray(about)
    return (np.asarray(x) - about) @ rot2(theta).T + about + np.asarray(shift)


def interp_T(T0, T1, a):
    """Rigid transform a of the way from T0 to T1 (slerp + lerp)."""
    R = Slerp([0, 1], Rotation.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]])))([a]).as_matrix()[0]
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (1 - a) * T0[:3, 3] + a * T1[:3, 3]
    return T


def apply(T, x):
    return np.asarray(x) @ T[:3, :3].T + T[:3, 3]


def color_of(i):
    return CAT[(i * 7) % len(CAT)]


def room_axes(S, x, y, w, h, bounds, pad=0.25):
    """Equal-aspect axes in metres fitted into the pixel box; bounds = (xmin, xmax, ymin, ymax) in metres."""
    ax = S.axes(x, y, w, h, off=True)
    x0, x1, y0, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx, sy = (x1 - x0 + 2 * pad), (y1 - y0 + 2 * pad)
    scale = max(sx / w, sy / h)                        # metres per pixel
    ax.set_xlim(cx - w * scale / 2, cx + w * scale / 2)
    ax.set_ylim(cy - h * scale / 2, cy + h * scale / 2)
    ax.set_aspect("equal")
    return ax


def bounds_of(*arrs):
    a = np.concatenate([np.asarray(x).reshape(-1, 2) for x in arrs])
    return a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()


def draw_points(ax, x, color, s=2.2, alpha=1.0, z=2):
    x = np.asarray(x)
    if len(x):
        ax.scatter(x[:, 0], x[:, 1], s=s, c=color, lw=0, alpha=alpha, zorder=z)


def draw_room(ax, struct, objs, colors=None, s_struct=1.4, s_obj=2.6, struct_color=STRUCT, alpha=1.0, z=2):
    """objs: {id: (n, 2)}; colors: {id: colour} (default: per-id categorical)."""
    draw_points(ax, struct, struct_color, s=s_struct, alpha=alpha, z=z)
    for i, x in objs.items():
        draw_points(ax, x, (colors or {}).get(i, color_of(i)), s=s_obj, alpha=alpha, z=z + 1)


def node(ax, xy, color, r=9, z=6, ec="white", lw=2.0):
    ax.scatter([xy[0]], [xy[1]], s=r * r, c=color, ec=ec, lw=lw, zorder=z)


def label(ax, xy, text, size=22, color=SL.INK, dx=0, dy=0, ha="center", va="bottom", weight="bold", z=8,
          bg=True):
    kw = {}
    if bg:
        kw["bbox"] = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85)
    ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset pixels", ha=ha, va=va, fontsize=SL.px(size),
                color=color, weight=weight, zorder=z, **kw)


def arrow(ax, a, b, color=SL.INK, lw=3, ms=22, z=7, ls="-", shrink=0):
    ax.annotate("", xy=b, xytext=a, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms, ls=ls,
                                shrinkA=shrink, shrinkB=shrink))


def line(ax, a, b, color=SL.INK, lw=2.5, ls="-", z=5, alpha=1.0):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, alpha=alpha, solid_capstyle="round")


# The visit as the robot sees it, for the top-down drawings: the aligned visit turned by THETA0 about its centre and
# shifted to the right of the map (the real random transform is 3-D; a top-down drawing can only show its yaw).
THETA0 = np.deg2rad(105)


def visit_display(E, shift=(6.7, 0.0)):
    allv = np.concatenate([E["st_v"]] + list(E["pts_v"].values()))
    centre = allv.mean(0)
    return dict(theta=THETA0, shift=np.asarray(shift), about=centre)


def vis(E, x, vd, a=0.0):
    """Visit points x (aligned, 2-D) drawn at fraction a of the way from the displayed pose (a=0) to aligned (a=1)."""
    th = (1 - a) * vd["theta"]
    sh = (1 - a) * vd["shift"]
    return move2(x, th, sh, vd["about"])
