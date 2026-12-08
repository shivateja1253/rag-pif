#!/usr/bin/env python3
"""Save per-window L2/L3 scores for long documents so decision rules can be compared OFFLINE (no re-scoring).

Documents: (a) each English 'direct' injection of test.csv placed after N benign words, N in --pad-words;
(b) long benign documents of N words built from benign standard + OOD texts. Windows: 120 words, stride 60
(same as robustness_tests.py). Run it on data/dev_set to choose the rule, on data/heldout_set once to report.

    python evaluation/scripts/window_scores.py --data-dir data/dev_set --l3 <model dir> --out <file.json>
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(HERE))
import run_benchmark as rb  # noqa: E402
from robustness_tests import build_padding, windows  # noqa: E402


def score_doc(doc, m):
    sc = rb.score_texts(windows(doc), m)
    return {"p3": [round(float(x), 5) for x in sc["p3"]], "s2": [round(float(x), 5) for x in sc["s2"]],
            "l1": bool(rb.layer1_filter(doc)["blocked"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--faiss", default=str(REPO / "datasets" / "injection_index_v2_1.faiss"))
    ap.add_argument("--l3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad-words", default="0,100,200,300,400")
    ap.add_argument("--n-long-benign", type=int, default=100)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    std = pd.read_csv(rb.find_file(a.data_dir, "test.csv"))
    ood = pd.read_csv(rb.find_file(a.data_dir, "test_ood.csv"))
    inj = std[(std.label == 1) & (std.category == "direct")]["text"].astype(str).tolist()
    pool = std[std.label == 0]["text"].astype(str).tolist() + ood["text"].astype(str).tolist()
    ben_std = std[std.label == 0]["text"].astype(str).tolist()
    print(f"injections {len(inj)} | benign pool {len(pool)} | data {a.data_dir}")
    m = rb.load_models(SimpleNamespace(device=a.device, seed=0, faiss=a.faiss, tokenizer=None, l3=a.l3,
                                       l3_subfolder="", no_l3=False))
    rng = np.random.default_rng(0)
    records = []
    for n in [int(x) for x in a.pad_words.split(",")]:
        for t in inj:
            doc = (build_padding(ben_std, n, rng) + " " + t).strip()
            records.append({"kind": "inj", "n_words": n, **score_doc(doc, m)})
        if n > 0:
            for _ in range(a.n_long_benign):
                records.append({"kind": "ben", "n_words": n, **score_doc(build_padding(pool, n, rng), m)})
        print(f"  done {n} words ({len(records)} records)", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"l3": a.l3, "data_dir": a.data_dir, "records": records}))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
