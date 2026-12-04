"""Score Step 4 (objects that moved) from <results>/moved_objects<tag>.csv and write moved_table<tag>.md.

Ground truth per map object comes from 3RScan's per-rescan change annotations:
  moved     annotated rigid motion (with its transform), present in the new visit's graph
  static    not annotated as changed, present in the new visit's graph
  deformed / removed / absent (not in the new visit's graph): never "moved"

A predicted moved object is a true positive only if it is annotated as moved AND matched to the right instance of the
new visit. Every map object with no output (relocalization declined) counts as a miss. Many annotated motions are
small (an object nudged by a few cm), so recall is also reported for motions above the detection threshold
(`moved.min_displacement`). Displacement is the mean distance travelled by the object's points, or, for objects
3RScan marks as symmetric, the mean distance to the closest original point (a table turned by 180 degrees on its own
footprint has not visibly moved).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lifelong.config import load_config  # noqa: E402

LABELS = {"ours": "Ours (Step 4)", "ours_gtpose": "Ours, GT pose", "ours_singles": "Ours, no groups",
          "ours_noverify": "Ours, no static check", "nearest": "Nearest centroid"}
BINS = [0, 0.05, 0.10, 0.20, 0.50, 1.0, np.inf]


def prf(d, min_disp):
    moved = d["gt"] == "moved"
    pred = d["pred"] == "moved"
    tp = pred & moved & d["correct_id"]
    big = moved & (d["gt_disp"] >= min_disp)
    out = {
        "GT moved": int(moved.sum()), f"GT moved ≥{int(100 * min_disp)}cm": int(big.sum()),
        "pred. moved": int(pred.sum()), "TP": int(tp.sum()),
        "precision (%)": 100 * tp.sum() / max(pred.sum(), 1),
        "recall (%)": 100 * tp.sum() / max(moved.sum(), 1),
        f"recall ≥{int(100 * min_disp)}cm (%)": 100 * (tp & big).sum() / max(big.sum(), 1),
    }
    p, r = out["precision (%)"], out[f"recall ≥{int(100 * min_disp)}cm (%)"]
    out[f"F1 ≥{int(100 * min_disp)}cm (%)"] = 2 * p * r / max(p + r, 1e-9)
    # where the false positives come from
    fp = pred & ~tp
    out["FP: static"] = int((fp & (d["gt"] == "static")).sum())
    out["FP: wrong instance"] = int((fp & moved).sum())
    out["FP: other"] = int((fp & d["gt"].isin(["deformed", "removed", "absent"])).sum())
    t = d[tp]
    out["median ADD (cm)"] = 100 * t["add"].median() if len(t) else np.nan
    out["median ADD-S (cm)"] = 100 * t["adds"].median() if len(t) else np.nan
    out["ADD-S<10cm (%)"] = 100 * (t["adds"] < 0.10).mean() if len(t) else np.nan
    return out


MISS_KINDS = ["found", "moved, wrong instance", "static (moved too little to see)",
              "static (identical object in its place)", "unmatched (to Step 5)", "no pose"]


def fate(d):
    """What a method made of each annotated move (one category per object)."""
    tp = (d["pred"] == "moved") & d["correct_id"]
    return np.select(
        [tp, d["pred"] == "moved", (d["pred"] == "static") & d["correct_id"], d["pred"] == "static",
         d["pred"] == "unmatched", d["pred"] == "none"], MISS_KINDS, "other")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    min_disp = cfg["moved"]["min_displacement"]
    d = pd.read_csv(os.path.join(args.results, f"moved_objects{args.tag}.csv"))
    pairs = pd.read_json(os.path.join(args.results, f"moved{args.tag}.jsonl"), lines=True)

    main_rows, ok_rows, bin_rows, fate_rows = [], [], [], []
    for m in LABELS:
        g = d[d.method == m]
        if g.empty:
            continue
        pm = pairs[pairs.method == m]
        s = {"method": LABELS[m], **prf(g, min_disp)}
        s["groups (≥2 obj.)"] = int(pm["n_groups"].fillna(0).sum())
        grp = g[(g.pred == "moved") & (g.group_size >= 2)]
        s["group purity (%)"] = (100 * ((grp["gt"] == "moved") & grp.correct_id).mean()) if len(grp) else np.nan
        s["time/pair (s)"] = pm["time_s"].mean()
        main_rows.append(s)
        ok_rows.append({"method": LABELS[m], **prf(g[g.pose_ok], min_disp)})
        big = g[(g["gt"] == "moved") & (g["gt_disp"] >= min_disp)]
        fate_rows.append({"method": LABELS[m], **pd.Series(fate(big)).value_counts().reindex(MISS_KINDS, fill_value=0)})
        mv = g[g["gt"] == "moved"].copy()
        mv["bin"] = pd.cut(mv.gt_disp, BINS, right=False)
        tp = (mv.pred == "moved") & mv.correct_id
        for b, sub in mv.groupby("bin", observed=False):
            bin_rows.append({"method": LABELS[m], "GT displacement": str(b), "n": len(sub),
                             "recall (%)": 100 * tp[sub.index].mean() if len(sub) else np.nan})

    n_pairs = d.groupby(["ref", "rescan"]).ngroups
    base = d[d.method == "ours"]
    counts = base["gt"].value_counts().to_dict()
    mv = base[base["gt"] == "moved"]
    lines = [f"# Step 4: objects that moved ({n_pairs} pairs)", "",
             f"Map objects: {len(base)} ({', '.join(f'{k} {v}' for k, v in counts.items())}). "
             f"Annotated moves: median displacement {100 * mv.gt_disp.median():.1f} cm "
             f"(symmetry-aware; {100 * mv.gt_disp_raw.median():.1f} cm as raw mean point displacement), "
             f"{100 * (mv.gt_disp < min_disp).mean():.0f}% below {int(100 * min_disp)} cm. "
             f"Detection threshold {int(100 * min_disp)} cm.", "",
             "## All pairs (a declined relocalization = no output)", "",
             pd.DataFrame(main_rows).to_markdown(index=False, floatfmt=".1f"), "",
             f"## Only pairs relocalized within 20 cm / 20° ({int(base.drop_duplicates(['ref', 'rescan']).pose_ok.sum())} pairs)",
             "", pd.DataFrame(ok_rows).to_markdown(index=False, floatfmt=".1f"), "",
             f"## Where the annotated moves ≥{int(100 * min_disp)} cm go", "",
             pd.DataFrame(fate_rows).to_markdown(index=False), "",
             "## Recall by annotated displacement (m)", "",
             pd.DataFrame(bin_rows).pivot(index="GT displacement", columns="method", values="recall (%)")
             .reindex(columns=[LABELS[m] for m in LABELS if m in d.method.unique()])
             .join(pd.DataFrame(bin_rows).drop_duplicates("GT displacement").set_index("GT displacement")["n"])
             .to_markdown(floatfmt=".1f")]
    out = os.path.join(args.results, f"moved_table{args.tag}.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("->", out)
    with open(os.path.join(args.results, f"moved_summary{args.tag}.json"), "w") as f:
        json.dump({"all": main_rows, "pose_ok": ok_rows, "bins": bin_rows, "fate": fate_rows}, f, indent=1,
                  default=float)


if __name__ == "__main__":
    main()
