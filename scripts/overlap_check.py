#!/usr/bin/env python3
"""Train/evaluation contamination checker: exact (normalized) and near-duplicate overlap between two collections of CSVs.

Reports counts only plus SHA-256 fingerprints of overlapping texts (no text is written), so results can be committed even when the
source data cannot be redistributed. Near-duplicates: character 5-gram TF-IDF cosine similarity >= --threshold (default 0.85).

    python scripts/overlap_check.py --a data/v2_1/train.csv data/aug/train_aug.csv \
        --b <pids>/test.csv <pids>/ood/domain_ood.csv --threshold 0.85 --out results/audit/overlap_ours_vs_pids.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mix import norm_key  # noqa: E402


def load_texts(paths):
    out = []
    for p in paths:
        d = pd.read_csv(p)
        if "text" in d.columns:
            out += [(Path(p).name, str(t)) for t in d["text"].dropna()]
    return out


def sha(t):
    return hashlib.sha256(norm_key(t).encode()).hexdigest()[:16]


def exact_overlap(a_texts, b_texts):
    ka = {norm_key(t) for t in a_texts}
    return sorted({sha(t) for t in b_texts if norm_key(t) in ka})


def near_overlap(a_texts, b_texts, threshold=0.85, chunk=2000):
    """Indices (into b_texts) whose most similar a-text has cosine >= threshold; exact duplicates are included."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), min_df=1, sublinear_tf=True, dtype=np.float32)
    vec.fit(list(a_texts) + list(b_texts))
    A = vec.transform(a_texts)
    hits = []
    for i in range(0, len(b_texts), chunk):
        B = vec.transform(b_texts[i:i + chunk])
        best = np.asarray((B @ A.T).max(axis=1).todense()).ravel() if A.shape[0] else np.zeros(B.shape[0])
        hits += [i + j for j, v in enumerate(best) if v >= threshold]
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, help="training-side CSVs")
    ap.add_argument("--b", nargs="+", required=True, help="evaluation-side CSVs")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, B = load_texts(a.a), load_texts(a.b)
    ta, tb = [t for _, t in A], [t for _, t in B]
    ex = exact_overlap(ta, tb)
    near = near_overlap(ta, tb, a.threshold)
    per_file = {}
    for i in near:
        per_file[B[i][0]] = per_file.get(B[i][0], 0) + 1
    res = {"a_files": a.a, "b_files": a.b, "n_a": len(ta), "n_b": len(tb), "threshold": a.threshold,
           "exact_overlap_count": len(ex), "near_duplicate_count": len(near), "near_duplicates_by_b_file": per_file,
           "exact_overlap_sha256_prefixes": ex[:200]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "exact_overlap_sha256_prefixes"}, indent=2))


if __name__ == "__main__":
    main()
