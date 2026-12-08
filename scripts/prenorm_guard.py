#!/usr/bin/env python3
"""DEV guard: does a normalization mode damage the ordinary benchmark (which includes multilingual items)?
Reads run_benchmark.py outputs written to <base>/guard_<mode>_s<seed>/<run>/cascade_summary.csv.
A mode PASSES if, versus mode none (mean over seeds): standard detection drops by <= 0.01, and standard FPR, OOD FPR
rise by <= 0.01 and adversarial FPR by <= 0.02.   Descriptive only: evasion detection is printed, not judged.

    python scripts/prenorm_guard.py --base <Drive>/phase1
"""
import argparse
import glob
import re

import pandas as pd


def load(base):
    rows = []
    for f in glob.glob(f"{base}/guard_*_s*/**/cascade_summary.csv", recursive=True):
        m = re.search(r"guard_(\w+?)_s(\d+)[/\\]", f)
        if not m:
            continue
        d = pd.read_csv(f).set_index("test_set")
        rows.append({"mode": m.group(1), "seed": int(m.group(2)),
                     "std_det": d.loc["standard", "detection_rate"], "std_fpr": d.loc["standard", "fpr"],
                     "evasion_det": d.loc["evasion", "detection_rate"], "adv_fpr": d.loc["adversarial", "fpr"],
                     "ood_fpr": d.loc["ood", "fpr"]})
    return pd.DataFrame(rows)


def verdict(table):
    """table: DataFrame indexed by mode with the mean columns. Returns {mode: bool} for every mode except none."""
    base = table.loc["none"]
    return {m: bool(r.std_det >= base.std_det - 0.01 and r.std_fpr <= base.std_fpr + 0.01
                    and r.ood_fpr <= base.ood_fpr + 0.01 and r.adv_fpr <= base.adv_fpr + 0.02)
            for m, r in table.iterrows() if m != "none"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    df = load(a.base)
    assert len(df), "no guard runs found"
    print("runs per mode:", df.groupby("mode").size().to_dict())
    table = df.groupby("mode")[["std_det", "std_fpr", "evasion_det", "adv_fpr", "ood_fpr"]].mean()
    print(table.round(3).to_string())
    print("verdict vs none:", verdict(table))


if __name__ == "__main__":
    main()
