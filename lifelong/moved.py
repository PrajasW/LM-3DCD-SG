"""Step 4: objects that moved.

Works in the map frame, after Step 3 has placed the new visit there with the pose T:

1. **Static recovery.** A same-class object of the new visit that lands on a map object under T did not move, even if
   the maximum clique of Step 2 missed it (it then sits in one of the smaller consistent groups, or was not a Step-1
   candidate): first by centroid residual, then by the overlap of the points left in place (for objects whose
   centroid shifts: curtains opened or closed, objects seen from another side). Greedy and one-to-one. Every static
   match is then verified on its points: one that no longer overlaps in place but fits clearly better after a local
   alignment was shifted or turned in place (its centroid barely moved), and is labelled moved.
2. **Groups that moved together.** The remaining Step-1 candidates are re-grouped into maximum cliques of the Step-2
   compatibility graph. Each clique with at least two objects gets one rigid motion (weighted Kabsch on the
   centroids with the floor normal, then ICP on the objects' points). It is kept if the points fit, the motion is
   upright (rotation about the floor normal), the objects actually moved, and the motion explains the points
   clearly better than leaving them in place.
3. **Objects that moved alone.** Map and new objects that are still unmatched are paired by class. Each pair is
   aligned directly (ICP from several headings about the floor normal); a one-to-one assignment then prefers good
   fits, similar descriptors and short moves (identical objects are otherwise interchangeable).

Objects left unmatched go to Step 5 (removed / added / not observed), which needs the depth images.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from scipy.optimize import linear_sum_assignment

from .candidates import descriptor_cost
from .consistency import max_clique
from .transforms import apply, inv, kabsch, make_T


@dataclass
class ObjectMotion:
    map_id: int
    new_id: int
    M: np.ndarray            # 4x4 rigid motion in the map frame: map position -> position on the new visit
    group: int               # index of the group that moved together; -1 for an object that moved alone
    displacement: float      # mean distance travelled by the map object's points under M (m)
    fitness: float           # ICP inlier share (better of the two directions)


@dataclass
class ChangeResult:
    static_pairs: list                   # [(map_id, new_id)]: Step-2 static set + recovered static matches
    moved: list                          # [ObjectMotion]
    groups: list                         # per group: {"M", "members": [(map_id, new_id)], "fitness"}
    unmatched_map: list                  # map ids for Step 5 (removed or not observed)
    unmatched_new: list                  # new ids for Step 5 (added or newly observed)
    n_recovered_static: int = 0
    n_rejected_groups: int = 0
    timings: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------- geometry helpers

def _rot_about(axis, angle):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def mean_displacement(M, pts):
    return float(np.linalg.norm(apply(M, pts) - pts, axis=1).mean())


def tilt_deg(M, up):
    """Angle by which M tips the floor normal (0 for a motion that keeps the object upright)."""
    return float(np.degrees(np.arccos(np.clip(up @ (M[:3, :3] @ up), -1.0, 1.0))))


class _Clouds:
    """Downsampled Open3D clouds of map objects and of new objects already moved into the map frame by T."""

    def __init__(self, map_graph, new_graph, T, voxel):
        self.mg, self.ng, self.T, self.voxel = map_graph, new_graph, T, voxel
        self._m, self._n = {}, {}

    def _make(self, pts):
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(self.voxel)
        if len(pcd.points) < 3:  # tiny objects: keep the raw points
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        return pcd

    def map(self, ids):
        key = tuple(ids)
        if key not in self._m:
            self._m[key] = self._make(np.concatenate([self.mg.objects[i].points for i in ids]))
        return self._m[key]

    def new(self, ids):
        key = tuple(ids)
        if key not in self._n:
            self._n[key] = self._make(apply(self.T, np.concatenate([self.ng.objects[j].points for j in ids])))
        return self._n[key]


def align(src, dst, M0, cfg):
    """Point-to-point ICP src -> dst from M0 (coarse to fine). Returns (M, fitness) with the better-direction fitness.

    Taking the better of the two directions keeps partly seen objects: the seen part of the new visit lies on the
    map object even though most of the map object has no counterpart.
    """
    M = M0
    est = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=cfg["icp_iterations"])
    for d in cfg["icp_distances"]:
        M = o3d.pipelines.registration.registration_icp(src, dst, d, M, est, crit).transformation
    M = np.asarray(M)
    return M, overlap(src, dst, M, cfg["icp_distances"][-1])


def overlap(src, dst, M, d):
    """Share of points with a counterpart within d after src is moved by M (better of the two directions)."""
    f1 = o3d.pipelines.registration.evaluate_registration(src, dst, d, M).fitness
    f2 = o3d.pipelines.registration.evaluate_registration(dst, src, d, inv(M)).fitness
    return float(max(f1, f2))


# --------------------------------------------------------------------------------------------- the three stages

def _static_tol(mo, no, cfg, radius_beta):
    """Tolerance on the centroid residual of an unmoved object (Step 2's tau for a pair of an object with itself)."""
    return cfg["static_eps"] + 2 * radius_beta * max(mo.radius, no.radius)


def _residual(mo, no, T):
    return float(np.linalg.norm(mo.centroid - apply(T, no.centroid[None])[0]))


def recover_static(map_graph, new_graph, T, used_map, used_new, cfg, radius_beta):
    """Same-class pairs that coincide under T (centroid residual within the Step-2 style tolerance), one-to-one."""
    free_m = [i for i in map_graph.object_ids() if i not in used_map]
    free_n = [j for j in new_graph.object_ids() if j not in used_new]
    if not free_m or not free_n:
        return []
    cm = map_graph.centroids(free_m)
    cn = apply(T, new_graph.centroids(free_n))
    D = np.linalg.norm(cm[:, None] - cn[None], axis=-1)
    rm = np.array([map_graph.objects[i].radius for i in free_m])
    rn = np.array([new_graph.objects[j].radius for j in free_n])
    tol = cfg["static_eps"] + 2 * radius_beta * np.maximum(rm[:, None], rn[None])
    out = []
    for a, b in sorted(zip(*np.nonzero(D <= tol)), key=lambda ab: D[ab]):
        i, j = free_m[a], free_n[b]
        if i in used_map or j in used_new:
            continue
        if not np.isfinite(descriptor_cost(map_graph.objects[i], new_graph.objects[j], cfg["descriptor"])):
            continue  # different class
        out.append((i, j))
        used_map.add(i)
        used_new.add(j)
    return out


def recover_static_points(map_graph, new_graph, used_map, used_new, clouds, cfg):
    """Same-class pairs whose points still overlap in place (no motion), one-to-one by overlap.

    Catches unmoved objects whose centroid shifted too far for the centroid test: curtains and blinds that were
    opened or closed, clothes, and large objects seen from a different side.
    """
    free_m = [i for i in map_graph.object_ids() if i not in used_map]
    free_n = [j for j in new_graph.object_ids() if j not in used_new]
    d, I = cfg["icp_distances"][-1], np.eye(4)
    scored = []
    for i in free_m:
        mo = map_graph.objects[i]
        for j in free_n:
            no = new_graph.objects[j]
            c_new = apply(clouds.T, no.centroid[None])[0]
            if np.linalg.norm(c_new - mo.centroid) > mo.radius + no.radius:
                continue  # bounding spheres apart: cannot overlap
            if not np.isfinite(descriptor_cost(mo, no, cfg["descriptor"])):
                continue
            f0 = overlap(clouds.map([i]), clouds.new([j]), I, d)
            if f0 >= cfg["static_overlap"]:
                scored.append((f0, i, j))
    out = []
    for _, i, j in sorted(scored, reverse=True):
        if i in used_map or j in used_new:
            continue
        out.append((i, j))
        used_map.add(i)
        used_new.add(j)
    return out


def _moved_better(M, fit, f0, pts, up, cfg):
    """Accept a motion only if it fits, keeps the object upright, moves it, and explains the points clearly better
    than leaving it in place (a flat or partly seen object otherwise slides along itself under ICP)."""
    return (fit >= cfg["min_fitness"] and tilt_deg(M, up) <= cfg["max_tilt_deg"]
            and fit - f0 >= cfg["min_overlap_gain"] and mean_displacement(M, pts) >= cfg["min_displacement"])


def moved_groups(map_graph, new_graph, T, cands, A, used_map, used_new, clouds, up, cfg):
    """Re-group the free Step-1 candidates into maximum cliques and fit one motion per clique."""
    costs = np.array([c.cost for c in cands])
    idx = [k for k, c in enumerate(cands) if c.map_id not in used_map and c.new_id not in used_new]
    groups, motions, n_rejected = [], [], 0
    while idx:
        q = max_clique(A, costs, idx)
        if len(q) < cfg["min_group_size"]:
            break
        members = [(cands[k].map_id, cands[k].new_id) for k in q]
        mids, nids = [i for i, _ in members], [j for _, j in members]
        src = map_graph.centroids(mids)
        dst = apply(T, new_graph.centroids(nids))
        w = np.array([1.0 / (0.1 + max(map_graph.objects[i].radius, new_graph.objects[j].radius))
                      for i, j in members])
        M0 = kabsch(src, dst, w, up, up)
        M, fit = align(clouds.map(mids), clouds.new(nids), M0, cfg)
        f0 = overlap(clouds.map(mids), clouds.new(nids), np.eye(4), cfg["icp_distances"][-1])
        pts = np.concatenate([map_graph.objects[i].points for i in mids])
        if _moved_better(M, fit, f0, pts, up, cfg):
            g = len(groups)
            groups.append({"M": M, "members": members, "fitness": fit})
            for i, j in members:
                motions.append(ObjectMotion(i, j, M, g, mean_displacement(M, map_graph.objects[i].points), fit))
                used_map.add(i)
                used_new.add(j)
            idx = [k for k in idx if cands[k].map_id not in used_map and cands[k].new_id not in used_new]
        else:
            # A consistent clique that did not move (but escaped static recovery) is still not a moved group; drop
            # this clique's candidates and look for the next one.
            n_rejected += 1
            drop = set(q)
            idx = [k for k in idx if k not in drop]
    return groups, motions, n_rejected


def moved_singles(map_graph, new_graph, used_map, used_new, clouds, up, cfg):
    """One-to-one assignment of the remaining same-class objects, each pair aligned directly."""
    free_m = [i for i in map_graph.object_ids() if i not in used_map]
    free_n = [j for j in new_graph.object_ids() if j not in used_new]
    if not free_m or not free_n:
        return []
    # The Step-1 descriptor, height term included: dropping it (a moved object may change height, e.g. taken off a
    # shelf) recovered one such object on the dev rooms but caused more identity confusions than it fixed.
    dcfg = cfg["descriptor"]
    BIG = 1e6
    S = np.full((len(free_m), len(free_n)), BIG)
    fits = {}
    for a, i in enumerate(free_m):
        mo = map_graph.objects[i]
        for b, j in enumerate(free_n):
            no = new_graph.objects[j]
            dc = descriptor_cost(mo, no, dcfg)
            if not np.isfinite(dc) or dc > dcfg["max_cost"]:
                continue
            c_new = apply(clouds.T, no.centroid[None])[0]
            M, fit = best_yaw_alignment(clouds.map([i]), clouds.new([j]), mo.centroid, c_new, up, cfg)
            if M is None:
                continue
            f0 = overlap(clouds.map([i]), clouds.new([j]), np.eye(4), cfg["icp_distances"][-1])
            if not _moved_better(M, fit, f0, mo.points, up, cfg):
                continue
            dist = float(np.linalg.norm(c_new - mo.centroid))
            S[a, b] = dc + cfg["fitness_weight"] * (1 - fit) + cfg["distance_weight"] * dist
            fits[a, b] = (M, fit)
    rows, cols = linear_sum_assignment(S)
    out = []
    for a, b in zip(rows, cols):
        if S[a, b] >= BIG:
            continue
        M, fit = fits[a, b]
        i, j = free_m[a], free_n[b]
        out.append(ObjectMotion(i, j, M, -1, mean_displacement(M, map_graph.objects[i].points), fit))
        used_map.add(i)
        used_new.add(j)
    return out


def best_yaw_alignment(src, dst, c_src, c_dst, up, cfg):
    """ICP from several headings about the floor normal (object centroid moved onto c_dst); best upright fit."""
    best = (None, -1.0)
    for yaw in np.linspace(0, 2 * np.pi, cfg["yaw_samples"], endpoint=False):
        M0 = make_T(_rot_about(up, yaw), np.zeros(3))
        M0[:3, 3] = c_dst - M0[:3, :3] @ c_src
        M, fit = align(src, dst, M0, cfg)
        if fit > best[1] + 1e-9 and tilt_deg(M, up) <= cfg["max_tilt_deg"]:
            best = (M, fit)
    return best


def verify_static(map_graph, new_graph, static, clouds, up, cfg):
    """Static matches whose points no longer overlap in place but fit clearly better after a local alignment
    (shifted or turned in place): they moved although their centroids agree."""
    d, out = cfg["icp_distances"][-1], []
    for i, j in static:
        src, dst = clouds.map([i]), clouds.new([j])
        f0 = overlap(src, dst, np.eye(4), d)
        if f0 >= cfg["static_overlap"]:
            continue
        mo = map_graph.objects[i]
        M, fit = best_yaw_alignment(src, dst, mo.centroid, apply(clouds.T, new_graph.objects[j].centroid[None])[0],
                                    up, cfg)
        if M is not None and _moved_better(M, fit, f0, mo.points, up, cfg):
            out.append(ObjectMotion(i, j, M, -1, mean_displacement(M, mo.points), fit))
    return out


# --------------------------------------------------------------------------------------------- Step 4

def detect_moved(map_graph, new_graph, reloc, cfg, T=None, use_groups=True, use_singles=True):
    """Step 4 on top of a relocalization (Steps 1-3). `T` overrides the estimated pose (oracle-pose ablation)."""
    mcfg = {**cfg["moved"], "descriptor": cfg["candidates"]}
    beta = cfg["consistency"]["radius_beta"]
    T = reloc.T if T is None else T
    up = map_graph.floor_normal if map_graph.floor_normal is not None else np.array([0.0, 0, 1])
    t0 = time.perf_counter()

    # Keep the Step-2 static matches that also coincide under T (all of them for the estimated pose; with an
    # overriding pose, a wrong clique is released), then recover the static objects the clique missed.
    static = [(i, j) for i, j in reloc.static_pairs
              if _residual(map_graph.objects[i], new_graph.objects[j], T) <= _static_tol(
                  map_graph.objects[i], new_graph.objects[j], mcfg, beta)]
    used_map = {i for i, _ in static}
    used_new = {j for _, j in static}
    clouds = _Clouds(map_graph, new_graph, T, mcfg["icp_voxel"])
    recovered = recover_static(map_graph, new_graph, T, used_map, used_new, mcfg, beta)
    recovered += recover_static_points(map_graph, new_graph, used_map, used_new, clouds, mcfg)
    static += recovered
    turned = verify_static(map_graph, new_graph, static, clouds, up, mcfg) if mcfg["verify_static"] else []
    static = [s for s in static if s not in {(m.map_id, m.new_id) for m in turned}]
    t1 = time.perf_counter()

    groups, motions, n_rej = [], [], 0
    if use_groups and reloc.candidates:
        groups, motions, n_rej = moved_groups(map_graph, new_graph, T, reloc.candidates, reloc.A,
                                              used_map, used_new, clouds, up, mcfg)
    t2 = time.perf_counter()
    if use_singles:
        motions += moved_singles(map_graph, new_graph, used_map, used_new, clouds, up, mcfg)
    motions += turned
    t3 = time.perf_counter()

    return ChangeResult(
        static_pairs=static, moved=motions, groups=groups,
        unmatched_map=[i for i in map_graph.object_ids() if i not in used_map],
        unmatched_new=[j for j in new_graph.object_ids() if j not in used_new],
        n_recovered_static=len(recovered), n_rejected_groups=n_rej,
        timings={"static": t1 - t0, "groups": t2 - t1, "singles": t3 - t2, "total": t3 - t0},
    )
