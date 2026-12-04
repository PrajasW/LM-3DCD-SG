"""Step 4 (objects that moved) on every two-visit pair, with ablations and a simple baseline.

Methods (all in the map frame):
  ours            Steps 1-4 with the estimated pose (no output when Step 3 declines)
  ours_gtpose     Step 4 with the ground-truth pose: isolates Step 4 from relocalization errors
  ours_singles    no group stage: every object is aligned on its own (ablation of "moved together")
  ours_noverify   static matches are not re-checked on their points (ablation: objects turned in place)
  nearest         baseline: after our pose, one-to-one same-class matching by centroid distance (Hungarian);
                  matched objects further apart than the static tolerance are "moved", with a translation-only motion

Writes, per method,
  <out>/moved_objects<tag>.csv   one row per map object: prediction, ground truth and motion errors
  <out>/moved<tag>.jsonl         one line per pair: counts and timings
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lifelong.candidates import descriptor_cost  # noqa: E402
from lifelong.config import load_config  # noqa: E402
from lifelong.data import SSG3D, Meta3RScan, _T_from_list  # noqa: E402
from lifelong.graph import build_graph  # noqa: E402
from lifelong.metrics import is_success, pose_errors  # noqa: E402
from lifelong.moved import ChangeResult, ObjectMotion, detect_moved, mean_displacement  # noqa: E402
from lifelong.protocol import load_pair_scans, load_pairs  # noqa: E402
from lifelong.relocalize import relocalize  # noqa: E402
from lifelong.transforms import apply, make_T, rotation_error_deg  # noqa: E402

METHODS = ("ours", "ours_gtpose", "ours_singles", "ours_noverify", "nearest")


def nearest_centroid(map_graph, new_graph, T, cfg):
    """Baseline: Hungarian matching of same-class objects by centroid distance under T, no geometry check."""
    t0 = time.perf_counter()
    mids, nids = map_graph.object_ids(), new_graph.object_ids()
    cm = map_graph.centroids(mids)
    cn = apply(T, new_graph.centroids(nids))
    D = np.linalg.norm(cm[:, None] - cn[None], axis=-1)
    same = np.array([[np.isfinite(descriptor_cost(map_graph.objects[i], new_graph.objects[j], cfg["candidates"]))
                      for j in nids] for i in mids])
    D[~same] = 1e6
    static, moved = [], []
    rows, cols = linear_sum_assignment(D)
    beta, eps = cfg["consistency"]["radius_beta"], cfg["moved"]["static_eps"]
    for a, b in zip(rows, cols):
        if D[a, b] >= 1e6:
            continue
        i, j = mids[a], nids[b]
        r = max(map_graph.objects[i].radius, new_graph.objects[j].radius)
        if D[a, b] <= eps + 2 * beta * r:
            static.append((i, j))
        else:
            M = make_T(np.eye(3), cn[b] - cm[a])
            moved.append(ObjectMotion(i, j, M, -1, mean_displacement(M, map_graph.objects[i].points), float("nan")))
    um = {i for i, _ in static} | {m.map_id for m in moved}
    un = {j for _, j in static} | {m.new_id for m in moved}
    return ChangeResult(static, moved, [], [i for i in mids if i not in um], [j for j in nids if j not in un],
                        timings={"total": time.perf_counter() - t0})


def observable_displacement(M, pts, symmetry):
    """How far an object's geometry moved: the mean point displacement, or for objects 3RScan marks as symmetric
    (symmetry > 0) the mean distance to the closest original point (ADD-S style). A table turned by 180 degrees on
    its own footprint looks unchanged, although its points travel up to its length."""
    if not symmetry:
        return mean_displacement(M, pts)
    pts = pts[:: max(1, len(pts) // 3000)]
    return float(cKDTree(pts).query(apply(M, pts))[0].mean())


def ground_truth(pair, meta, g_map, g_new):
    """Per map object: GT label, counterpart id in the new visit and motion in the map (reference) frame."""
    _, entry = meta.rescans[pair["rescan"]]
    T_r2r = meta.T_rescan_to_ref(pair["rescan"])
    rigid = {r["instance_reference"]: r for r in entry.get("rigid", []) if isinstance(r, dict)}
    ch = pair["changes"]
    gt = {}
    for i, o in g_map.objects.items():
        if i in rigid:
            new_id = rigid[i]["instance_rescan"]
            M = T_r2r @ _T_from_list(rigid[i]["transform"])
            label = "moved"
        else:
            new_id, M = i, np.eye(4)
            label = "deformed" if i in ch["nonrigid"] else ("removed" if i in ch["removed"] else "static")
        if label != "removed" and new_id not in g_new.objects:
            label = "absent"  # not in the new visit's graph (unannotated there, or under min_points)
        sym = rigid.get(i, {}).get("symmetry", 0)
        gt[i] = {"gt": label, "gt_new_id": new_id, "M_gt": M, "sym": sym,
                 "gt_disp": observable_displacement(M, o.points, sym),
                 "gt_disp_raw": mean_displacement(M, o.points),
                 "gt_rot": rotation_error_deg(M[:3, :3], np.eye(3))}
    return gt


def object_rows(method, pair, g_map, gt, res, pose_ok):
    pred = {}
    if res is not None:
        pred.update({i: ("static", j, None) for i, j in res.static_pairs})
        pred.update({m.map_id: ("moved", m.new_id, m) for m in res.moved})
        group_size = {k: len(g["members"]) for k, g in enumerate(res.groups)}
    rows = []
    for i, o in g_map.objects.items():
        g = gt[i]
        lab, j, m = pred.get(i, ("unmatched" if res is not None else "none", -1, None))
        row = {"method": method, "ref": pair["ref"], "rescan": pair["rescan"], "map_id": i, "label": o.label,
               "n_points": len(o.points), "gt": g["gt"], "gt_new_id": g["gt_new_id"], "gt_disp": g["gt_disp"],
               "gt_disp_raw": g["gt_disp_raw"], "gt_rot": g["gt_rot"], "symmetry": g["sym"], "pred": lab,
               "pred_new_id": j, "pose_ok": pose_ok, "correct_id": j == g["gt_new_id"]}
        if m is not None:
            row.update(pred_disp=m.displacement, group=m.group,
                       group_size=group_size.get(m.group, 1) if m.group >= 0 else 1, fitness=m.fitness)
            # Object pose error: ADD (mean point distance) and ADD-S (to the closest point, for symmetric objects).
            pts = o.points[:: max(1, len(o.points) // 2000)]
            est, ref = apply(m.M, pts), apply(g["M_gt"], pts)
            row["add"] = float(np.linalg.norm(est - ref, axis=1).mean())
            row["adds"] = float(cKDTree(ref).query(est)[0].mean())
            row["rot_err"] = rotation_error_deg(m.M[:3, :3], g["M_gt"][:3, :3])
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pairs = load_pairs(args.pairs or cfg["data"]["pairs"])
    ssg = SSG3D(cfg["data"]["meta"])
    meta = Meta3RScan(cfg["data"]["meta"])

    noverify = {**cfg, "moved": {**cfg["moved"], "verify_static": False}}
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    with open(os.path.join(args.out_dir, f"moved{args.tag}.jsonl"), "w") as fj:
        for pair in tqdm(pairs, desc="step 4"):
            ref, new = load_pair_scans(pair, cfg["data"]["root"], ssg)
            g_map = build_graph(ref, cfg["graph"]["min_points"])
            g_new = build_graph(new, cfg["graph"]["min_points"])
            gt = ground_truth(pair, meta, g_map, g_new)
            reloc = relocalize(g_map, g_new, cfg)
            err = pose_errors(reloc.T, pair["T_gt"])
            pose_ok = bool(reloc.success and is_success(err, 0.2, 20.0))

            results = {
                "ours": detect_moved(g_map, g_new, reloc, cfg) if reloc.success else None,
                "ours_gtpose": detect_moved(g_map, g_new, reloc, cfg, T=pair["T_gt"]),
                "ours_singles": detect_moved(g_map, g_new, reloc, cfg, use_groups=False) if reloc.success else None,
                "ours_noverify": detect_moved(g_map, g_new, reloc, noverify) if reloc.success else None,
                "nearest": nearest_centroid(g_map, g_new, reloc.T, cfg) if reloc.success else None,
            }
            for method, res in results.items():
                rows += object_rows(method, pair, g_map, gt, res, pose_ok if method != "ours_gtpose" else True)
                rec = {"method": method, "ref": pair["ref"], "rescan": pair["rescan"], "returned": res is not None,
                       "pose_ok": pose_ok, "reloc_time_s": reloc.timings["total"]}
                if res is not None:
                    rec.update(n_static=len(res.static_pairs), n_recovered_static=res.n_recovered_static,
                               n_moved=len(res.moved), n_groups=len(res.groups),
                               n_rejected_groups=res.n_rejected_groups, group_sizes=[len(g["members"]) for g in
                                                                                     res.groups],
                               n_unmatched_map=len(res.unmatched_map), n_unmatched_new=len(res.unmatched_new),
                               timings=res.timings, time_s=res.timings["total"])
                fj.write(json.dumps(rec) + "\n")
            fj.flush()
    df = pd.DataFrame(rows)
    out = os.path.join(args.out_dir, f"moved_objects{args.tag}.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} object rows -> {out}")


if __name__ == "__main__":
    main()
