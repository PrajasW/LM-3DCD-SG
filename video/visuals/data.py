"""Cached access to the project's real data for the video's figures.

Everything heavy (scans, graphs, relocalization, moved-object detection) is computed once with the project's own code
and pickled under video/build/data/, so the parallel render workers only unpickle.
"""
import functools
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
for p in (REPO, os.path.join(REPO, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
DATA = os.path.join(HERE, "build", "data")
os.makedirs(DATA, exist_ok=True)


def repo(*p):
    return os.path.join(REPO, *p)


def cached(name):
    """Decorator: pickle the function's result under build/data/<name>_<args>.pkl."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args):
            path = os.path.join(DATA, name + ("_" + "_".join(str(a)[:12] for a in args) if args else "") + ".pkl")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    return pickle.load(f)
            val = fn(*args)
            tmp = path + f".{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                pickle.dump(val, f)
            os.replace(tmp, path)
            return val
        return functools.lru_cache(maxsize=None)(wrapper)
    return deco


@functools.lru_cache(maxsize=None)
def cfg(name="full_val"):
    from lifelong.config import load_config
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        c = load_config(f"configs/{name}.yaml")
    finally:
        os.chdir(cwd)
    c["data"]["root"] = repo(c["data"]["root"]) if not os.path.isabs(c["data"]["root"]) else c["data"]["root"]
    return c


@functools.lru_cache(maxsize=None)
def pairs():
    from lifelong.protocol import load_pairs
    return load_pairs(repo("data", "pairs_val_full.json"))


def find_pair(ref, rescan):
    for p in pairs():
        if p["ref"].startswith(ref) and p["rescan"].startswith(rescan):
            return p
    raise KeyError((ref, rescan))


@cached("graphs")
def graphs(ref, rescan, seg="gt"):
    """(map graph, visit graph) for a validation pair; the visit is under its stored random transform."""
    from lifelong.graph import build_graph
    from lifelong.protocol import load_pair_scans
    from lifelong.segment import apply_segmentation
    c = cfg("full_val") if seg == "gt" else cfg(f"seg/{seg}")
    p = find_pair(ref, rescan)
    segfn = None
    if seg != "gt":
        segfn = lambda s: apply_segmentation(s, "pred", c["segmentation"])[0]  # noqa: E731
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        s1, s2 = load_pair_scans(p, c["data"]["root"], segment=segfn)
    finally:
        os.chdir(cwd)
    return build_graph(s1, c["graph"]["min_points"]), build_graph(s2, c["graph"]["min_points"])


@cached("reloc")
def reloc(ref, rescan, seg="gt"):
    from lifelong.relocalize import relocalize
    g1, g2 = graphs(ref, rescan, seg)
    c = cfg("full_val") if seg == "gt" else cfg(f"seg/{seg}")
    r = relocalize(g1, g2, c)
    return r


@cached("moved")
def moved(ref, rescan):
    from lifelong.moved import detect_moved
    g1, g2 = graphs(ref, rescan)
    r = reloc(ref, rescan)
    return detect_moved(g1, g2, r, cfg())


@cached("scan")
def scan(scan_id, seg="gt"):
    """A single scan (own frame) as (points, colors, object_ids, labels)."""
    from lifelong.data import load_scan
    s = load_scan(os.path.join(cfg()["data"]["root"], scan_id))
    return s


# ------------------------------------------------------------------------------------------- result tables
@functools.lru_cache(maxsize=None)
def per_pair():
    return pd.read_csv(repo("results", "full_val_pred", "per_pair.csv"))


@functools.lru_cache(maxsize=None)
def per_pair_aligned():
    return pd.read_csv(repo("results", "full_val", "per_pair_aligned.csv"))


@functools.lru_cache(maxsize=None)
def moved_objects():
    d = pd.read_csv(repo("results", "full_val", "moved_objects.csv"))
    d["correct_id"] = d["correct_id"].astype(str) == "True"
    return d


def md_table(path):
    """Parse the first markdown table of a results .md file into a DataFrame."""
    rows = [l for l in open(repo(*path.split("/"))) if l.startswith("|")]
    head = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    out = []
    for l in rows[2:]:
        cells = [c.strip() for c in l.strip().strip("|").split("|")]
        if len(cells) != len(head):
            break
        out.append(cells)
    return pd.DataFrame(out, columns=head)


@functools.lru_cache(maxsize=None)
def two_visit():
    d = md_table("results/full_val_pred/two_visit_table.md").set_index("method")
    return d


@functools.lru_cache(maxsize=None)
def two_visit_aligned():
    return md_table("results/full_val/two_visit_table_aligned.md").set_index("method")


@functools.lru_cache(maxsize=None)
def moved_table():
    return md_table("results/full_val/moved_table.md").set_index("method")


@functools.lru_cache(maxsize=None)
def seg_summary(enc):
    import glob
    if enc == "utonia":
        f = repo("results", "full_val_pred", "segmentation_summary.json")
    else:
        f = glob.glob(repo("results", "full_val_pred", f"seg_{enc}", "*summary*.json"))[0]
    return json.load(open(f))["summary"]


@functools.lru_cache(maxsize=None)
def tuning_grid(enc):
    import glob
    d = pd.concat([pd.read_csv(f).assign(input="faces" if "_d2" in f else "vertices")
                   for f in sorted(glob.glob(repo("results", "tune_seg", f"grid_{enc}*.csv")))])
    d["ppo"] = d.pred_objects / d.gt_objects
    return d


@functools.lru_cache(maxsize=None)
def t_est(method, ref, rescan):
    with open(repo("results", "full_val_pred", f"{method}.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["ref"].startswith(ref) and r["rescan"].startswith(rescan):
                return np.array(r["T_est"]) if r.get("T_est") is not None else None, r
    raise KeyError((method, ref, rescan))


# ------------------------------------------------------------------------------------------- geometry
def floor_proj(g):
    """2-D projection onto the graph's floor plane, axes along the room's principal directions."""
    from make_figures_final import room_frame
    return room_frame(g)


def apply(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def subsample(p, n, seed=0):
    if len(p) <= n:
        return p
    return p[np.random.default_rng(seed).choice(len(p), n, replace=False)]
