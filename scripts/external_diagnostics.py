#!/usr/bin/env python3
"""Diagnostics on external_eval.py outputs: is a low detection rate a ranking problem or a threshold problem?

For ours (mean +- std over runs with --prefix) and for each other tag: ROC AUC of the L3 score, detection rate at 5 percent
false-positive rate measured on the same set, and a cross-set AUC (PIDS injections vs the hard-benign rows). Then per-group
flag rates of the cascade (label 1: detection, label 0: false positives).

    python scripts/external_diagnostics.py --dir <Drive>/phase2/external --prefix ours_s
"""
import argparse
import glob

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics as em  # noqa: E402


def auc(pos, neg):
    """Probability that a random positive scores above a random negative (ties count half); see eval_metrics.auc_roc."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return em.auc_roc(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def tpr_at_fpr(pos, neg, fpr=0.05):
    thr = np.quantile(np.asarray(neg, float), 1 - fpr)
    return float(np.mean(np.asarray(pos, float) > thr))


def per_tag(df):
    out = {}
    for tag, d in df.groupby("tag"):
        row = {}
        for s in ("test_standard", "domain_ood", "structural_ood"):
            x = d[d.set == s]
            row[f"auc_{s}"] = auc(x[x.label == 1].p3, x[x.label == 0].p3)
            row[f"tpr@5%fpr_{s}"] = tpr_at_fpr(x[x.label == 1].p3, x[x.label == 0].p3)
        inj = d[(d.set == "test_standard") & (d.label == 1)].p3
        hb = d[d.set.isin(["hard_benign_curated", "hard_benign_external"])].p3
        row["auc_injections_vs_hard_benign"] = auc(inj, hb)
        row["tpr@5%fpr_vs_hard_benign"] = tpr_at_fpr(inj, hb)
        out[tag] = row
    return pd.DataFrame(out).T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prefix", default="ours_s")
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.dir}/external_*.csv"))])
    t = per_tag(df)
    mine = t[t.index.str.startswith(a.prefix)]
    summ = pd.concat([pd.DataFrame({"ours (mean)": mine.mean(), "ours (std)": mine.std(ddof=1)}),
                      t[~t.index.str.startswith(a.prefix)].T], axis=1)
    pd.set_option("display.width", 200)
    print("== ranking quality (L3 score; AUC and detection at 5% FPR on the same set) ==")
    print(summ.round(3).to_string())
    g = df.assign(is_ours=df.tag.str.startswith(a.prefix)).groupby(["set", "group", "label", "is_ours", "tag"])["flag_cascade"].mean()
    g = g.reset_index()
    g["who"] = np.where(g.is_ours, "ours", g.tag)
    r = g.groupby(["set", "group", "label", "who"]).flag_cascade.mean().unstack("who").round(3)
    print("\n== per-group cascade flag rate (label 1: detection, label 0: false positives) ==")
    print(r.to_string())


if __name__ == "__main__":
    main()
