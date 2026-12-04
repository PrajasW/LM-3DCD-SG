"""Paired comparison of methods on the same pairs: Wilson 95% intervals and exact McNemar tests at 20 cm / 20 deg.

McNemar (exact): of the pairs where exactly one of two methods succeeds, is the split different from 50/50?
Reads <results>/per_pair.csv (scripts/evaluate.py); writes <results>/paired_tests.md.
usage: python scripts/compare_pairs.py --results results/full_val_pred --main ours_pred \
           --against ours fpfh_ransac fpfh_teaser
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest

COL = "succ_20cm_20deg"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--against", nargs="+", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="further 'a:b' comparisons")
    args = ap.parse_args()
    d = pd.read_csv(os.path.join(args.results, "per_pair.csv"))
    s = d.pivot_table(index=["ref", "rescan"], columns="method", values=COL, aggfunc="first").astype(bool)

    rows = []
    for m in sorted(set([args.main] + args.against + [x for e in args.extra for x in e.split(":")])):
        k, n = int(s[m].sum()), len(s)
        lo, hi = wilson(k, n)
        rows.append({"method": m, "success": f"{k}/{n} ({100 * k / n:.1f}%)", "Wilson 95% CI": f"{lo:.1f}-{hi:.1f}%"})
    tests = []
    for a, b in [(args.main, x) for x in args.against] + [tuple(e.split(":")) for e in args.extra]:
        both, only_a = int((s[a] & s[b]).sum()), int((s[a] & ~s[b]).sum())
        only_b, neither = int((~s[a] & s[b]).sum()), int((~s[a] & ~s[b]).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        tests.append({"A": a, "B": b, "both": both, "only A": only_a, "only B": only_b, "neither": neither,
                      "McNemar p (exact)": round(p, 4)})
    out = os.path.join(args.results, "paired_tests.md")
    with open(out, "w") as f:
        f.write(f"# Paired comparison at 20 cm / 20 deg ({len(s)} pairs)\n\n"
                + pd.DataFrame(rows).to_markdown(index=False) + "\n\n"
                + pd.DataFrame(tests).to_markdown(index=False) + "\n")
    print(open(out).read())


if __name__ == "__main__":
    main()
