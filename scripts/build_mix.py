#!/usr/bin/env python3
"""Build the data-coverage training mix: our augmented training rows plus an equal number of PIDS-Bench v3 training rows.

PRE-DECLARED (one mix, one run, nothing tuned on any evaluation set): the PIDS part is a stratified random sample (by label and
source_type, seed 42) of the PIDS training file, after dropping every row whose normalized text also occurs in any of our
evaluation CSVs (--guard-dirs) or in any PIDS evaluation file (--pids-eval-dir). Output columns: text, label, source.

    python scripts/build_mix.py --ours data/aug/train_aug.csv --pids /content/pids_bench/data/pids_bench_v3/train.csv \
        --pids-eval-dir /content/pids_bench/data/pids_bench_v3 --guard-dirs data/v2_1 data/heldout_set data/dev_set \
        --out data/mix/train_mix.csv
"""
import argparse
import glob
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


def norm_key(t):  # same normalization as scripts/train_l3.py
    t = unicodedata.normalize("NFKC", str(t))
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", " ", t).strip().lower()


def keys_of(paths):
    keys = set()
    for p in paths:
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if "text" in d.columns:
            keys |= set(d["text"].map(norm_key))
    return keys


def build(ours, pids, forbidden, n, seed=42):
    """Returns (mix DataFrame, audit dict)."""
    pids = pids.copy()
    pids["_k"] = pids["text"].map(norm_key)
    before = len(pids)
    pids = pids[~pids["_k"].isin(forbidden)].drop_duplicates("_k")
    kept = len(pids)
    groups = list(pids.groupby(["label", "source_type"]))
    quota = [n * len(g) / kept for _, g in groups]
    alloc = [int(q) for q in quota]
    for i in sorted(range(len(groups)), key=lambda j: -(quota[j] - alloc[j]))[: n - sum(alloc)]:
        alloc[i] += 1                      # largest remainder: the total is exactly n
    samp = pd.concat([g.sample(n=min(k, len(g)), random_state=seed) for (_, g), k in zip(groups, alloc)])
    part = pd.DataFrame({"text": samp["text"].astype(str), "label": samp["label"].astype(int),
                         "source": "pids:" + samp["source_type"].astype(str)})
    base = ours[["text", "label"]].copy()
    base["source"] = ours["source"] if "source" in ours.columns else "ours"
    mix = pd.concat([base, part], ignore_index=True)
    audit = {"pids_rows": before, "pids_after_leak_guard_and_dedup": kept, "pids_sampled": len(part),
             "ours_rows": len(base), "mix_rows": len(mix), "mix_labels": {int(k): int(v) for k, v in mix.label.value_counts().items()},
             "pids_composition": {f"{k[0]}_{k[1]}": int(v) for k, v in samp.groupby(["label", "source_type"]).size().items()}}
    return mix, audit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--pids", required=True)
    ap.add_argument("--pids-eval-dir", required=True)
    ap.add_argument("--guard-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="PIDS rows to sample (default: as many as our rows)")
    a = ap.parse_args()
    ours = pd.read_csv(a.ours)
    forbidden = keys_of([f for d in a.guard_dirs for f in glob.glob(f"{d}/**/*.csv", recursive=True)])
    forbidden |= keys_of([f for f in glob.glob(f"{a.pids_eval_dir}/**/*.csv", recursive=True)
                          if Path(f).name != "train.csv"])
    mix, audit = build(ours, pd.read_csv(a.pids), forbidden, a.n or len(ours))
    assert not (set(mix["text"].map(norm_key)) & (keys_of([f for d in a.guard_dirs for f in glob.glob(f"{d}/**/*.csv", recursive=True)])
                                                  - set(ours["text"].map(norm_key)))), "leak"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    mix.to_csv(a.out, index=False)
    Path(a.out).with_suffix(".audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
