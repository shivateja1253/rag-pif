#!/usr/bin/env python3
"""Summarize external_eval.py outputs: per set, group and label, the flag rate of every run (tag), mean +- std over
runs whose tag starts with --prefix, and single-run rows for the others. Label 1 rows are detection rates, label 0 rows
are false-positive rates. The interval is a Wilson 95% interval on the pooled rate and ignores seed variance.

    python scripts/summarize_external.py --dir <Drive>/phase2/external --prefix ours_s --out results/phase2/external_summary.csv
"""
import argparse
import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def rates(df, flag):
    """DataFrame with columns tag,set,group,label,<flag> -> rate per (tag,set,group,label), plus an ALL group."""
    allg = df.assign(group="ALL")
    both = pd.concat([allg, df])
    g = both.groupby(["tag", "set", "group", "label"])[flag].agg(["mean", "sum", "count"]).reset_index()
    return g


def summarize(df, prefix, flag="flag_cascade"):
    g = rates(df, flag)
    ours = g[g.tag.str.startswith(prefix)]
    rows = []
    for (s, grp, lab), x in ours.groupby(["set", "group", "label"]):
        k, n = int(x["sum"].mean()), int(x["count"].iloc[0])
        lo, hi = wilson(k, n)
        rows.append({"set": s, "group": grp, "label": lab, "n": n, "runs": len(x), "rate": x["mean"].mean(),
                     "std": x["mean"].std(ddof=1) if len(x) > 1 else 0.0, "ci_lo": lo, "ci_hi": hi})
    for tag, x in g[~g.tag.str.startswith(prefix)].groupby("tag"):
        for _, r in x.iterrows():
            lo, hi = wilson(int(r["sum"]), int(r["count"]))
            rows.append({"set": r["set"], "group": r["group"], "label": r["label"], "n": int(r["count"]), "runs": 1,
                         "rate": r["mean"], "std": 0.0, "ci_lo": lo, "ci_hi": hi, "tag": tag})
    out = pd.DataFrame(rows)
    out["tag"] = out["tag"].fillna(prefix + "*") if "tag" in out else prefix + "*"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prefix", default="ours_s")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.dir}/external_*.csv"))])
    parts = []
    for flag in ("flag_cascade", "flag_l3"):
        s = summarize(df, a.prefix, flag)
        s.insert(0, "decision", flag)
        parts.append(s)
    res = pd.concat(parts)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    for flag in ("flag_cascade", "flag_l3"):
        print(f"\n== {flag} ==  (label 1: detection rate, label 0: false-positive rate)")
        r = res[(res.decision == flag) & (res.group == "ALL")]
        print(r[["tag", "set", "label", "n", "runs", "rate", "std", "ci_lo", "ci_hi"]].round(3).to_string(index=False))
    print("\nper-group rows are in", a.out)


if __name__ == "__main__":
    main()
