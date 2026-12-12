#!/usr/bin/env python3
"""Calibrated and independent-set analysis from saved external_eval outputs (no model needed).

PRE-DECLARED calibration rule: per run, the smallest threshold t in GRID such that the false-positive rate of the L3 score on
PIDS-Bench hard_negative_val is <= 0.05 (if none, the largest grid value). It is applied unchanged to every test set and to
deepset. Reported: val detection/FPR at t, test-set rates at t, and for deepset AUC, detection at 5 percent FPR, rates at 0.5 and at t.

    python scripts/external_calibrated.py --test-dirs results/phase2/external results/phase2/external_mix --extra-dir results/phase2/extra
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_diagnostics import auc, tpr_at_fpr  # noqa: E402

GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999]
FPR_CAP = 0.05


def calibrate(hardneg_scores, grid=GRID, cap=FPR_CAP):
    s = np.asarray(hardneg_scores, float)
    for t in grid:
        if np.mean(s > t) <= cap:
            return t
    return grid[-1]


def load_runs(patterns):
    """Concatenate external_<tag>.csv files; a tag found in several folders is loaded once (by file, never by row)."""
    seen, parts = set(), []
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            tag = Path(f).stem.replace("external_", "", 1)
            if tag not in seen:
                seen.add(tag)
                parts.append(pd.read_csv(f))
    return pd.concat(parts, ignore_index=True)


def family(tag):
    return "ours" if tag.startswith("ours_s") else "mix" if tag.startswith("mix_s") else "ft" if tag.startswith("ft_s") else tag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dirs", nargs="+", required=True)
    ap.add_argument("--extra-dir", required=True, help="folder, or several folders separated by commas")
    a = ap.parse_args()
    extra = load_runs([f"{d}/external_*.csv" for d in a.extra_dir.split(",")])
    test = load_runs([f"{d}/external_*.csv" for d in a.test_dirs])
    rows, drows = [], []
    for tag in sorted(extra.tag.unique()):
        e = extra[extra.tag == tag]
        t = calibrate(e[e.set == "pids_hardneg_val"].p3)
        v = e[e.set == "pids_val"]
        rec = {"tag": tag, "family": family(tag), "t": t,
               "val_det@t": float(np.mean(v[v.label == 1].p3 > t)), "val_fpr@t": float(np.mean(v[v.label == 0].p3 > t))}
        x = test[test.tag == tag]
        for s in ("test_standard", "obfuscated", "domain_ood", "structural_ood", "hard_benign_curated", "hard_benign_external"):
            for lab in (0, 1):
                y = x[(x.set == s) & (x.label == lab)]
                if len(y):
                    rec[f"{s}:{'det' if lab else 'fpr'}@t"] = float(np.mean(y.p3 > t))
        rows.append(rec)
        dd = e[e.set == "deepset"]
        drows.append({"tag": tag, "family": family(tag), "auc": auc(dd[dd.label == 1].p3, dd[dd.label == 0].p3),
                      "tpr@5%fpr": tpr_at_fpr(dd[dd.label == 1].p3, dd[dd.label == 0].p3),
                      "det@0.5": float(np.mean(dd[dd.label == 1].p3 > 0.5)), "fpr@0.5": float(np.mean(dd[dd.label == 0].p3 > 0.5)),
                      "det@t": float(np.mean(dd[dd.label == 1].p3 > t)), "fpr@t": float(np.mean(dd[dd.label == 0].p3 > t))})
    cal, dee = pd.DataFrame(rows), pd.DataFrame(drows)
    pd.set_option("display.width", 220)
    print("== calibrated threshold per run and test-set rates at that threshold (L3 score; det = detection, fpr = false positives) ==")
    print(cal.drop(columns="tag").groupby("family").agg(["mean", "std"]).T.round(3).to_string())
    print("\n== deepset (independent public set, English and German) ==")
    print(dee.drop(columns="tag").groupby("family").agg(["mean", "std"]).T.round(3).to_string())
    return cal, dee


if __name__ == "__main__":
    main()
