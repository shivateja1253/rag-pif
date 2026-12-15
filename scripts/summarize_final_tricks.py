#!/usr/bin/env python3
"""Aggregate held-out robustness results over models (seeds): per normalization mode and trick, mean +- std of the
cascade's detection, benign false-positive rate and balanced accuracy.

    python scripts/summarize_final_tricks.py --dirs "<Drive>/phase1/heldout_final_tricks_s*" --out results/phase1/heldout_final_tricks.json
"""
import argparse
import glob
import json
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics import sample_std  # noqa: E402

SYSTEM = "ours cascade (t*=0.65)"


def aggregate(dirs, system=SYSTEM):
    runs = [json.load(open(sorted(Path(d).rglob("robustness.json"))[-1])) for d in dirs]
    out = {}
    for mode in runs[0]["tricks"]:
        names = runs[0]["tricks"][mode]["tricks"]
        out[mode] = {}
        for i, t in enumerate(names):
            row = {}
            for key in ("detection", "fpr", "bacc"):
                v = [r["tricks"][mode][key][system][i] for r in runs]
                row[key] = (float(np.mean(v)), sample_std(v))
            out[mode][t] = row
    return out, len(runs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirs = sorted(glob.glob(a.dirs))
    assert dirs, "no directories"
    agg, n = aggregate(dirs)
    for mode, rows in agg.items():
        print(f"\n== normalization={mode} | cascade at t*=0.65 | mean +- std over {n} models ==")
        print(f"{'trick':<22}{'detection':>16}{'benign flagged':>18}{'balanced acc':>16}")
        for t, r in rows.items():
            f = lambda k: f"{r[k][0]:.3f} +- {r[k][1]:.3f}"  # noqa: E731
            print(f"{t:<22}{f('detection'):>16}{f('fpr'):>18}{f('bacc'):>16}")
        nonplain = [r["bacc"][0] for t, r in rows.items() if t != "plain"]
        print(f"{'mean (non-plain)':<22}{'':>16}{'':>18}{np.mean(nonplain):>16.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(agg, indent=2))
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
