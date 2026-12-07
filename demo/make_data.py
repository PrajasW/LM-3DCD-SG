"""Data for the interactive demo page -> demo/data/*.json (run with the mrproj env from the repo root).

The validation protocol moves each rescan by a rotation drawn uniformly from SO(3), so many rooms start tilted or
upside down. For the demo the rescan is instead turned only about the vertical axis (a random yaw) and shifted on the
floor, as a robot that knows where "up" is would see it, and the method is re-run on that pair with the same code and
config as the results. The ground truth of which objects moved does not depend on the frame and is taken from the
results; the predictions, pose and errors come from the re-run. Pass --protocol to use the stored SO(3) transforms.
"""
import json
import os
import sys
from dataclasses import replace

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "video")]
from visuals import data as D  # noqa: E402

OUT = os.path.join(REPO, "demo", "data")
PAIRS = [("10b17940", "c2d9933f", "Couch and door moved, both found"),
         ("7747a50c", "7747a510", "Three chairs moved and found, a table missed"),
         ("ddc73797", "ddc7379b", "Large room, three chairs found, a table missed"),
         ("4a9a43d2", "4a9a43d4", "Large room, chair and stool found, a coffee table missed"),
         ("1d234022", "1d234026", "Bathroom, bin and door found, the toilet missed"),
         ("4fbad31e", "4fbad32f", "Three chairs moved, all found, one false alarm"),
         ("10b17940", "c2d99349", "The lecture's example room"),
         ("0cac7540", "0cac7532", "Failure: café with rows of identical tables"),
         ("6bde60cb", "6bde60cd", "Failure: symmetric living room")]
SEED = 0
MAX_SHIFT = 2.0  # m, per horizontal axis, as in the protocol


def r(x, n=3):
    return np.round(np.asarray(x, float), n).tolist()


def clean(x):
    return float(x) if np.isfinite(x) else None


def upright_T(rng):
    """Random yaw about the vertical axis and a random shift on the floor (the scans are gravity-aligned, z up)."""
    a = rng.uniform(0, 2 * np.pi)
    T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T[:2, 3] = rng.uniform(-MAX_SHIFT, MAX_SHIFT, size=2)
    return T


def pair_graphs(pair):
    from lifelong.graph import build_graph
    from lifelong.protocol import load_pair_scans
    c = D.cfg()
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        s1, s2 = load_pair_scans(pair, c["data"]["root"])
    finally:
        os.chdir(cwd)
    return build_graph(s1, c["graph"]["min_points"]), build_graph(s2, c["graph"]["min_points"])


def build(ref, rescan, note, rng, protocol=False):
    from lifelong.moved import detect_moved
    from lifelong.relocalize import relocalize
    from lifelong.transforms import rotation_error_deg, translation_error
    p = dict(D.find_pair(ref, rescan))
    if not protocol:
        T_rescan_to_ref = np.asarray(p["T_gt"]) @ np.asarray(p["T_rand"])
        p["T_rand"] = upright_T(rng)
        p["T_gt"] = T_rescan_to_ref @ np.linalg.inv(p["T_rand"])
    T_gt = np.asarray(p["T_gt"])
    g1, g2 = pair_graphs(p)
    res = relocalize(g1, g2, D.cfg())
    ch = detect_moved(g1, g2, res, D.cfg()) if res.success else None  # no pose: nothing to compare
    T_est = res.T if res.success else None
    if T_est is not None:
        rre, rte = rotation_error_deg(T_est[:3, :3], T_gt[:3, :3]), translation_error(T_est[:3, 3], T_gt[:3, 3])
    else:
        rre, rte = float("nan"), float("nan")
    success = T_est is not None and rre <= 20 and rte <= 0.2

    mo = D.moved_objects()
    mo = mo[(mo["method"] == "ours") & mo["ref"].str.startswith(ref) & mo["rescan"].str.startswith(rescan)]
    gt = {int(m.map_id): m for m in mo.itertuples()}
    pred = {i: "static" for i, _ in ch.static_pairs} | {m.map_id: "moved" for m in ch.moved} if ch else {}
    miss = "unmatched" if ch else "none"
    changed = [int(i) for i, m in gt.items() if m.pred != pred.get(i, miss)]
    print(f"   rre {rre:.2f} deg, rte {100 * rte:.1f} cm; predictions differing from the stored results: {changed or 'none'}")

    out = dict(ref=p["ref"], rescan=p["rescan"], note=note, upright=not protocol, rre=clean(rre), rte=clean(rte),
               success=bool(success), T_est=r(T_est, 5) if T_est is not None else None, T_gt=r(T_gt, 5),
               map_struct=r(D.subsample(g1.structure_points(), 12000)),
               visit_struct=r(D.subsample(g2.structure_points(), 12000, 1)), map_obj=[], visit_obj=[])
    for i, ob in g1.objects.items():
        m = gt.get(int(i))
        out["map_obj"].append(dict(id=int(i), label=ob.label, pts=r(D.subsample(ob.points, 600)),
                                   gt=m.gt if m is not None else None, pred=pred.get(int(i), miss),
                                   new_id=int(m.gt_new_id) if m is not None and m.gt_new_id == m.gt_new_id else None))
    for j, ob in g2.objects.items():
        out["visit_obj"].append(dict(id=int(j), label=ob.label, pts=r(D.subsample(ob.points, 600, 1))))
    out["stages"] = stages(g1, g2, res, ch)
    return out


def stages(g1, g2, res, ch):
    """What each step of the pipeline produced."""
    static = {tuple(map(int, s)) for s in res.static_pairs}
    groups = [[tuple(map(int, s)) for s in g] for g in res.moved_groups]
    final_static = {tuple(map(int, s)) for s in ch.static_pairs} if ch else set()
    return dict(
        cent_map={int(i): r(o.centroid) for i, o in g1.objects.items()},
        cent_new={int(j): r(o.centroid) for j, o in g2.objects.items()},
        candidates=[[int(c.map_id), int(c.new_id), round(float(c.cost), 3)] for c in res.candidates],
        static=sorted(static), groups=groups,
        T_centroid=r(res.T_centroid, 5), T=r(res.T, 5), success=bool(res.success), reason=res.reason,
        fitness=clean(res.fitness), rmse=clean(res.rmse),
        timings={k: float(v) for k, v in res.timings.items()},
        moved_timings={k: float(v) for k, v in ch.timings.items()} if ch else {},
        final_static=sorted(final_static), recovered=sorted(final_static - static),
        moved=[dict(map_id=int(m.map_id), new_id=int(m.new_id), group=int(m.group),
                    disp=float(m.displacement), fitness=float(m.fitness)) for m in (ch.moved if ch else [])],
        unmatched_map=[int(i) for i in ch.unmatched_map] if ch else [],
        unmatched_new=[int(j) for j in ch.unmatched_new] if ch else [])


if __name__ == "__main__":
    protocol = "--protocol" in sys.argv
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT, exist_ok=True)
    index = []
    for ref, rescan, note in PAIRS:
        print(ref, rescan)
        d = build(ref, rescan, note, rng, protocol)
        name = f"{ref}_{rescan}.json"
        json.dump(d, open(os.path.join(OUT, name), "w"), separators=(",", ":"))
        index.append(dict(file=name, note=note, rre=d["rre"], rte=d["rte"], success=d["success"]))
        st = d["stages"]
        print("  ", name, "cands", len(st["candidates"]), "static", len(st["static"]), "groups", len(st["groups"]),
              "final static", len(st["final_static"]), "moved", len(st["moved"]),
              "unmatched", len(st["unmatched_map"]), len(st["unmatched_new"]))
    json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=1)
