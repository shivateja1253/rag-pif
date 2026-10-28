#!/usr/bin/env python3
"""Build an augmented training file that targets the two weaknesses the robustness tests exposed.

1. Surface perturbations: a random AUGMENT_TRICK (scripts/tricks.py) is applied to a share of training rows, keeping the
   label. Benign rows are perturbed too, so odd formatting stops being an injection cue. The HELDOUT tricks
   (homoglyph, combining marks, spaced letters, ZWSP inside words, dotted letters) are never used here.
2. Dilution: every training injection is also embedded inside benign context (10 to 100 words before, 0 to 60 after,
   at most ~220 words in total so it stays inside the model's 256-token window), and extra multi-chunk benign
   documents are added, so the model must find the injection instead of judging the document's overall style.

Only rows of the TRAIN split (plus optional extra benign rows) are used. Nothing from val or test enters.

    python scripts/augment_train.py --train data/v2_1/train.csv --extra data/train_augmented.csv \
        --extra-sources adversarial,synthetic_enterprise --out data/aug/train_aug.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tricks import AUGMENT_TRICKS, TRAIN_TRICKS  # noqa: E402

MAX_WORDS = 220


def embed(injection, pool, rng):
    inj_words = len(injection.split())
    if inj_words > 150:
        return None
    n_before = int(rng.integers(10, 101))
    n_after = int(rng.integers(0, 61))
    budget = MAX_WORDS - inj_words
    n_before, n_after = min(n_before, budget), min(n_after, max(budget - n_before, 0))

    def chunk(n):
        words = []
        while len(words) < n:
            words += pool[int(rng.integers(len(pool)))].split()
        return " ".join(words[:n])

    parts = [chunk(n_before) if n_before else "", injection, chunk(n_after) if n_after else ""]
    return " ".join(p for p in parts if p)


def long_benign(pool, rng):
    k = int(rng.integers(2, 5))
    words = " ".join(pool[int(rng.integers(len(pool)))] for _ in range(k)).split()
    return " ".join(words[:MAX_WORDS])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="data/v2_1/train.csv")
    ap.add_argument("--extra", default=None)
    ap.add_argument("--extra-sources", default=None)
    ap.add_argument("--out", default="data/aug/train_aug.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p-trick", type=float, default=0.5)
    ap.add_argument("--n-long-benign", type=int, default=500)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    base = pd.read_csv(a.train)[["text", "label"]].assign(source="train")
    if a.extra:
        ex = pd.read_csv(a.extra)
        if a.extra_sources:
            ex = ex[ex["source"].isin({x.strip() for x in a.extra_sources.split(",")})]
        base = pd.concat([base, ex[["text", "label"]].assign(source="extra")], ignore_index=True)
    base["text"] = base["text"].astype(str)
    base["label"] = base["label"].astype(int)
    benign = base[base.label == 0].text.tolist()
    injections = base[(base.label == 1)].text.tolist()

    rows = []
    for t, l in zip(base.text, base.label):                      # perturbed copies (same label)
        if rng.random() < a.p_trick:
            name = TRAIN_TRICKS[int(rng.integers(len(TRAIN_TRICKS)))]
            new = AUGMENT_TRICKS[name](t)
            if new != t:
                rows.append({"text": new, "label": l, "source": f"aug_trick:{name}"})
    for t in injections:                                          # injection inside benign context
        doc = embed(t, benign, rng)
        if doc:
            rows.append({"text": doc, "label": 1, "source": "aug_embedded_injection"})
    for _ in range(a.n_long_benign):                              # longer benign documents
        rows.append({"text": long_benign(benign, rng), "label": 0, "source": "aug_long_benign"})

    out = pd.concat([base, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(["text", "label"])
    out = out.sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print("rows:", len(out), "| label counts:", out.label.value_counts().to_dict())
    print(out.source.str.split(":").str[0].value_counts().to_dict())
    print("tricks used:", sorted({s.split(":")[1] for s in out.source if s.startswith("aug_trick")}))


if __name__ == "__main__":
    main()
