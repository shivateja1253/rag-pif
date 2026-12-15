#!/usr/bin/env python3
"""Descriptive per-length report (detection and long-benign FPR) for the selected and the current window rule.

    python scripts/window_report.py --windows "<Drive>/phase1/dev_windows_s*.json" --decisions results/phase1/decisions.json
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import windows_rule as wr  # noqa: E402
from eval_metrics import sample_std  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--decisions", required=True)
    a = ap.parse_args()
    sel = json.load(open(a.decisions))["window_rule"]
    rules = {"selected": (sel["tau"], sel["k"], sel["use_l2"]), "current (tau 0.5, k 1, L2 on)": (0.5, 1, True)}
    files = sorted(glob.glob(a.windows))
    recs = [json.load(open(f))["records"] for f in files]
    for name, (tau, k, l2) in rules.items():
        per = [wr.by_length(r, tau, k, l2) for r in recs]
        print(f"\n{name}: tau={tau} k={k} L2={'on' if l2 else 'off'} | mean +- std over {len(files)} models")
        print(f"{'words':>6}{'detection':>18}{'long-benign FPR':>20}")
        for n in sorted(per[0]):
            det = [p[n][0] for p in per if p[n][0] is not None]
            fpr = [p[n][1] for p in per if p[n][1] is not None]
            d = f"{np.mean(det):.3f} +- {sample_std(det):.3f}" if det else "-"
            f = f"{np.mean(fpr):.3f} +- {sample_std(fpr):.3f}" if fpr else "-"
            print(f"{n:>6}{d:>18}{f:>20}")


if __name__ == "__main__":
    main()
