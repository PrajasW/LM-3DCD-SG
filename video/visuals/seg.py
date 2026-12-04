"""Chapter 5: objects without annotation: frozen self-supervised encoders, superpoints and grouping."""
import os

import numpy as np
from matplotlib.patches import FancyBboxPatch

import slides as SL
from visuals import common as C
from visuals import data as D

DEPENDS = ["common.py", "data.py"]
ROOM = "43b8cae1"
ENCODERS = [("Utonia", "utonia", "ICML 2026", "137M", "one encoder for indoor rooms,\noutdoor scenes and single objects"),
            ("Sonata", "sonata", "CVPR 2025", "108M", "self-distillation on\n3D point clouds"),
            ("Concerto", "concerto", "NeurIPS 2025", "208M", "joint 2D and 3D\nself-distillation")]
CLASS_COL = {"wall": "#d6d3ca", "floor": "#ebe9e2", "cabinet": "#2a78d6", "bed": "#6250d6", "chair": "#eb6834",
             "sofa": "#1baf7a", "table": "#eda100", "door": "#a5673f", "window": "#3fa7b5", "bookshelf": "#7b8a2e",
             "picture": "#e87ba4", "counter": "#c2468e", "desk": "#d9822b", "curtain": "#8e5cc4",
             "refrigerator": "#4f6bd8", "shower curtain": "#63a36b", "toilet": "#5aa0d8", "sink": "#b85450",
             "bathtub": "#2f9e6a", "otherfurniture": "#9c9a92"}


def prepare():
    seg_room()
    for _, enc, *_ in ENCODERS:
        pieces(enc)


def _full_id(prefix):
    for p in D.pairs():
        if p["ref"].startswith(prefix):
            return p["ref"]
    raise KeyError(prefix)


@D.cached("seg_room")
def seg_room():
    """Utonia's view of the room: classes, superpoints, the merge sequence and the final pieces, top-down."""
    import lifelong.segment as SG
    from lifelong.graph import _min_area_rect_axes, build_graph
    from make_figures_final import room_frame
    sid = _full_id(ROOM)
    scan = D.scan(sid)
    c = D.cfg("seg/utonia")["segmentation"]
    pred = SG.load_prediction(os.path.join(D.REPO, c["pred_dir"]), sid)
    g = build_graph(scan)
    proj0 = room_frame(g)
    ax2 = _min_area_rect_axes(proj0(g.structure_points()[::5]))
    if np.linalg.det(ax2) < 0:
        ax2[1] *= -1
    n = len(scan.points)
    rng = np.random.default_rng(0)
    # top-down drawing order: low points first, so objects are drawn over the floor
    sel = rng.choice(n, min(n, 40000), replace=False)
    sel = sel[np.argsort(scan.points[sel] @ g.floor_normal)]
    xy = proj0(scan.points[sel]) @ ax2.T
    # log the merges of the grouping (a root b is attached to a)
    log = []

    class LogArr(np.ndarray):
        def __setitem__(self, k, v):
            if isinstance(k, (int, np.integer)) and int(np.ndarray.__getitem__(self, k)) == int(k) and int(v) != int(k):
                log.append((int(k), int(v)))
            np.ndarray.__setitem__(self, k, v)

    orig = SG._UnionFind.__init__

    def init(self, n_):
        self.p = np.arange(n_).view(LogArr)
    SG._UnionFind.__init__ = init
    try:
        ids, labels = SG.group_instances(scan.points, pred, c["grouping"])
    finally:
        SG._UnionFind.__init__ = orig
    cls = pred.prob.argmax(1)
    S_ = int(pred.sp.max()) + 1
    count = np.bincount(pred.sp, minlength=S_).astype(float)
    sp_prob = np.zeros((S_, pred.prob.shape[1]))
    np.add.at(sp_prob, pred.sp, pred.prob)
    sp_cls = (sp_prob / np.maximum(count, 1)[:, None]).argmax(1)
    struct_sp = np.isin(sp_cls, [SG.WALL, SG.FLOOR]) | (np.bincount(pred.sp, weights=(ids < SG.FIRST_OBJECT_ID),
                                                                     minlength=S_) > 0.5 * count)
    return dict(sel=sel, xy=xy, cls=np.asarray(SG.CLASS_NAMES)[cls[sel]], sp=pred.sp[sel], n_sp=S_, merges=log,
                ids=ids[sel], first=SG.FIRST_OBJECT_ID, gt=scan.object_ids[sel], gt_labels=scan.labels,
                struct_sp=struct_sp, n_pieces=len([i for i in labels if i >= SG.FIRST_OBJECT_ID]),
                n_gt=len(g.objects))


@D.cached("seg_pieces")
def pieces(enc):
    import lifelong.segment as SG
    from lifelong.graph import build_graph
    sid = _full_id(ROOM)
    scan = D.scan(sid)
    c = D.cfg(f"seg/{enc}")["segmentation"]
    c = {**c, "pred_dir": os.path.join(D.REPO, c["pred_dir"])}
    s2, _ = SG.apply_segmentation(scan, "pred", c)
    return len(build_graph(s2).objects)



@__import__("functools").lru_cache(maxsize=None)
def room():
    """seg_room() turned to landscape (the slides are wide)."""
    R = dict(seg_room())
    xy = R["xy"]
    if np.ptp(xy[:, 1]) > np.ptp(xy[:, 0]):
        R["xy"] = np.stack([xy[:, 1], -xy[:, 0]], 1)
    return R


def _palette(k):
    rng = np.random.default_rng(k * 7919 + 13)
    base = C.CAT[k % len(C.CAT)]
    from matplotlib.colors import to_rgb
    r = np.clip(np.array(to_rgb(base)) * rng.uniform(0.75, 1.15), 0, 1)
    return r


def _room_ax(S, R, x, y, w, h):
    ax = C.room_axes(S, x, y, w, h, C.bounds_of(R["xy"]), pad=0.1)
    return ax


def _draw_ids(ax, R, ids, structure_mask, s=3.0):
    xy = R["xy"]
    cols = np.zeros((len(xy), 3))
    uniq = {v: k for k, v in enumerate(np.unique(ids))}
    for v, k in uniq.items():
        cols[ids == v] = _palette(k)
    cols[structure_mask] = np.array([0.86, 0.85, 0.81])
    ax.scatter(xy[:, 0], xy[:, 1], s=s, c=cols, lw=0)


def why(S, show):
    R = room()
    ax = _room_ax(S, R, 60, 400, 860, 520)
    gt = R["gt"]
    struct = np.array([R["gt_labels"].get(int(i), "").lower() in ("floor", "wall", "ceiling", "") for i in gt])
    _draw_ids(ax, R, gt, struct)
    S.text(490, 385, "annotation: every object outlined by people, by hand", size=28, ha="center", va="top",
           color=SL.DARK, weight="bold")
    ax2 = _room_ax(S, R, 1000, 400, 860, 520)
    ax2.scatter(R["xy"][:, 0], R["xy"][:, 1], s=3, c=SL.MUTED, lw=0, alpha=0.6)
    S.text(1430, 385, "what a robot gets: just points", size=28, ha="center", va="top", color=SL.DARK, weight="bold")
    if show >= 1:
        S.root.add_patch(FancyBboxPatch((140, 222), 1640, 88, boxstyle="round,pad=0,rounding_size=20",
                                        fc=SL.ORANGE + "12", ec=SL.ORANGE, lw=3.5, zorder=10))
        S.text(960, 266, "Can we get the objects automatically, without training anything ourselves?", size=33,
               color=SL.DARK, weight="bold", ha="center", va="center", zorder=11)


def encoders(S, show):
    if show == 0:
        r = S.root
        rng = np.random.default_rng(3)
        for k, (x, lab) in enumerate(((200, "view 1"), (200, "view 2"))):
            y = 720 - k * 300
            pts = rng.normal(0, 1, (300, 2)) * [70, 40]
            th = 0.5 * k
            pts = pts @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T
            r.scatter(pts[:, 0] + x + 60, pts[:, 1] + y, s=6, c=SL.MUTED, lw=0)
            S.text(x + 60 + 120, y - 60, lab, size=26, color=SL.MUTED, ha="left", va="center")
            r.annotate("", xy=(560, y), xytext=(360, y), arrowprops=dict(arrowstyle="-|>", lw=3, color=SL.MUTED,
                                                                         mutation_scale=26))
            r.add_patch(FancyBboxPatch((570, y - 70), 330, 140, boxstyle="round,pad=0,rounding_size=18",
                                       fc=SL.VIOLET + "18", ec=SL.VIOLET, lw=3))
            S.text(735, y, "Point Transformer V3", size=27, color=SL.DARK, weight="bold", ha="center", va="center")
            r.annotate("", xy=(1050, y), xytext=(910, y), arrowprops=dict(arrowstyle="-|>", lw=3, color=SL.MUTED,
                                                                          mutation_scale=26))
            for q in range(8):
                r.add_patch(FancyBboxPatch((1060 + q * 34, y - 25), 28, 50, boxstyle="round,pad=0,rounding_size=5",
                                           fc=SL.BLUE, alpha=0.25 + 0.7 * ((q * 37 + k * 3) % 10) / 10, ec="none"))
        r.annotate("", xy=(1200, 470), xytext=(1200, 680), arrowprops=dict(arrowstyle="<|-|>", lw=3,
                                                                           color=SL.GREEN, mutation_scale=26))
        S.text(1250, 575, "should agree", size=32, color=SL.GREEN, weight="bold", va="center")
        S.text(110, 300, "Self-supervised: no labels. The network learns from huge amounts of unlabelled 3D data,\n"
                         "by agreeing with itself on different views of the same scene.", size=30, color=SL.INK,
               va="top")
        return
    for k, (name, enc, venue, params, desc) in enumerate(ENCODERS):
        x = 80 + k * 600
        S.root.add_patch(FancyBboxPatch((x, 460), 560, 450, boxstyle="round,pad=0,rounding_size=20",
                                        fc=SL.BLUE + "0c", ec=SL.BLUE, lw=3))
        S.text(x + 35, 880, name, size=48, color=SL.DARK, weight="bold", va="top")
        S.text(x + 35, 805, venue, size=29, color=SL.BLUE, weight="bold", va="top")
        S.text(x + 35, 758, f"{params} parameters", size=27, color=SL.MUTED, va="top")
        S.text(x + 35, 690, desc, size=28, color=SL.INK, va="top")
        S.text(x + 35, 580, "+ released linear head:\n   20 ScanNet classes", size=26, color=SL.MUTED, va="top")
    if show >= 2:
        for k, txt in enumerate(["frozen: used exactly as released", "3RScan is not in their training data"]):
            x = 160 + k * 820
            S.root.add_patch(FancyBboxPatch((x, 270), 760, 100, boxstyle="round,pad=0,rounding_size=50",
                                            fc=SL.GREEN + "18", ec=SL.GREEN, lw=3))
            S.text(x + 380, 320, txt, size=32, color=SL.DARK, weight="bold", ha="center", va="center")


def stages(S, show, t=0.0, T=1.0):
    R = room()
    xy = R["xy"]
    if show == "tuning":
        return _tuning(S)
    if show == "pieces":
        ax = _room_ax(S, R, 60, 280, 860, 620)
        _draw_ids(ax, R, R["ids"], R["ids"] < R["first"])
        S.text(490, 265, f"Utonia + grouping: {pieces('utonia')} pieces", size=30, ha="center", va="top",
               color=SL.DARK, weight="bold")
        ax2 = _room_ax(S, R, 1000, 280, 860, 620)
        gt = R["gt"]
        struct = np.array([R["gt_labels"].get(int(i), "").lower() in ("floor", "wall", "ceiling", "") for i in gt])
        _draw_ids(ax2, R, gt, struct)
        S.text(1430, 265, f"annotation: {R['n_gt']} objects", size=30, ha="center", va="top", color=SL.DARK,
               weight="bold")
        return
    ax = _room_ax(S, R, 60, 225, 1150, 700)
    if show == "classes":
        cols = np.array([CLASS_COL.get(c, "#9c9a92") for c in R["cls"]])
        ax.scatter(xy[:, 0], xy[:, 1], s=4, c=cols, lw=0)
        names, cnt = np.unique(R["cls"], return_counts=True)
        top = [n for n in names[np.argsort(-cnt)] if n not in ("wall", "floor")][:7]
        for k, n in enumerate(["floor", "wall"] + top):
            S.root.scatter([1300], [880 - 52 * k], s=420, c=CLASS_COL.get(n, "#9c9a92"), lw=0)
            S.text(1335, 880 - 52 * k, n, size=29, va="center")
        S.text(1290, 360, "the predicted class\nof every point", size=30, color=SL.MUTED, va="top")
        return
    sp = R["sp"]
    struct = R["struct_sp"][sp]
    if show == "superpoints":
        k = 0
    else:
        frac = min(max((t - 0.5) / max(T - 2.2, 1.0), 0), 1)
        k = int(round(len(R["merges"]) * frac))
    parent = np.arange(R["n_sp"])
    for b, a in R["merges"][:k]:
        parent[b] = a

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    roots = np.array([root(s) for s in range(R["n_sp"])])
    _draw_ids(ax, R, roots[sp], struct, s=4)
    n_regions = len(np.unique(roots[~R["struct_sp"]]))
    S.text(1300, 880, "superpoints" if show == "superpoints" else "merging", size=40, color=SL.DARK, weight="bold")
    if show == "superpoints":
        S.bullets(["small patches from a geometric over-segmentation (ships with 3RScan)",
                   "features and class probabilities averaged per patch",
                   "floor and walls: structure (grey)"], x=1300, y=800, size=28, width=30)
    else:
        S.bullets(["join neighbouring patches of the same class", "most similar pair first",
                   "while cosine similarity ≥ threshold"], x=1300, y=800, size=28, width=30)
        S.text(1300, 380, f"merges: {k} of {len(R['merges'])}", size=32, color=SL.BLUE, weight="bold")
    S.text(1300, 320, f"regions (not structure): {n_regions}", size=30, color=SL.MUTED)


def _tuning(S):
    rows = []
    for name, enc, *_ in ENCODERS:
        g = D.cfg(f"seg/{enc}")["segmentation"]["grouping"]
        rows.append([name, f"{g['feat_thresh']:.2f}", f"{100 * g['adjacency_radius']:.0f} cm"])
    S.text(110, 900, "Two knobs per encoder", size=40, color=SL.DARK, weight="bold", va="top")
    S.bullets(["similarity threshold: how alike two neighbouring regions must be to merge",
               "neighbourhood radius: how close two patches must be to count as neighbours"], x=110, y=820,
              size=30, width=80, gap=20)
    SL.table(S, 300, 640, ["encoder", "similarity threshold", "neighbourhood radius"], rows, [330, 420, 420],
             row_h=66, size=31, header_size=26)
    S.callout(110, 225, 1700, 140, "chosen on training rooms only, by one fixed rule",
              "highest relocalization success first, then the best instance quality", size=30, color=SL.GREEN)
