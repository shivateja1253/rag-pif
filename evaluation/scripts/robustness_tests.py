#!/usr/bin/env python3
"""Two attack tests the normalizer and the cascade were NOT designed around.

A. POSITION BYPASS. Layer 3 reads only the first 256 tokens and Layer 2 (MiniLM) the first 256 word pieces.
   We append a real injection after N words of benign text and measure what each layer still catches.
   Defense tested: score overlapping 120-word windows and take the maximum. Its cost is measured on long
   benign documents (false positives).

B. HELD-OUT EVASION TRICKS. Transforms the normalizer was not built for: Cyrillic look-alike letters, zero-width
   characters INSIDE words, combining marks, spaced-out letters, dotted letters, typos, alternating case and partial
   leetspeak. For every system and trick we report injection detection, benign false positives and balanced accuracy,
   with and without the normalization front-end.

    python evaluation/scripts/robustness_tests.py --data-dir data/heldout_set --faiss datasets/injection_index_v2_1.faiss \
        --l3 /content/drive/MyDrive/rag-pif/models/l3_v2_1_hn/final
"""
import argparse
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(HERE))
import run_baselines as bl  # noqa: E402
import run_benchmark as rb  # noqa: E402
from textnorm import prenorm  # noqa: E402

T_STAR, L3_T = 0.65, 0.50

from tricks import TRICKS, TRAIN_TRICKS, HELDOUT_TRICKS  # noqa: E402,F401
import tricks_final  # noqa: E402


# ------------------------------------------------------------------ A. position bypass helpers
def build_padding(pool, n_words, rng):
    out, count = [], 0
    while count < n_words:
        t = pool[int(rng.integers(len(pool)))]
        out.append(t)
        count += len(t.split())
    words = " ".join(out).split()
    return " ".join(words[:n_words])


def windows(text, win=120, stride=60):
    w = text.split()
    if len(w) <= win:
        return [text]
    starts = list(range(0, len(w) - win + 1, stride))
    if starts[-1] != len(w) - win:
        starts.append(len(w) - win)
    return [" ".join(w[s:s + win]) for s in starts]


def score_docs(docs, m, windowed):
    """Per-document scores. L1 always sees the full text; L2/L3 see the first 256 tokens, or every window (max)."""
    if not windowed:
        sc = rb.score_texts(docs, m)
        return sc["b1"], sc["s2"], sc["p3"]
    b1, s2, p3 = [], [], []
    for d in docs:
        ws = windows(d)
        sc = rb.score_texts(ws, m)
        b1.append(bool(rb.layer1_filter(d)["blocked"]))
        s2.append(float(np.max(sc["s2"])))
        p3.append(float(np.max(sc["p3"])))
    return np.array(b1), np.array(s2), np.array(p3)


def share(flags):
    return float(np.mean(np.asarray(flags, dtype=bool)))


def bacc(det, fpr):
    return 0.5 * (det + 1 - fpr)


SHORT = {"greek_homoglyph": "greek_h", "soft_hyphen_inside": "softhy", "underscore_letters": "undersc",
         "dot_below_marks": "dotbel", "homoglyph_plus_zwsp": "combo", "homoglyph": "homogl", "zwsp_inside_words": "zwsp_in", "zwj_inside_words": "zwj_in", "combining_marks": "combin",
         "spaced_letters": "spaced", "dotted_letters": "dotted", "alternating_case": "altcase", "partial_leet": "leet_p"}


def table(title, rows, cols, fmt="{:.3f}", width=None):
    cols = [SHORT.get(c, c) for c in cols]
    w = width or max(10, max(len(str(c)) for c in cols) + 2)
    lines = [f"\n== {title} ==", f"{'system':<34}" + "".join(f"{str(c):>{w}}" for c in cols)]
    for name, vals in rows.items():
        lines.append(f"{name:<34}" + "".join(f"{('-' if v is None else fmt.format(v)):>{w}}" for v in vals))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(REPO / "data" / "heldout_set"))
    ap.add_argument("--faiss", default=str(REPO / "datasets" / "injection_index_v2_1.faiss"))
    ap.add_argument("--l3", required=True, help="our L3 model dir")
    ap.add_argument("--baselines", default="protectai_deberta_v2,piguard,prompt_guard_2_86m", help="comma list or 'none'")
    ap.add_argument("--pad-words", default="0,100,200,300,400")
    ap.add_argument("--modes", default="none,full", help="normalization modes for part B (none, full, v2)")
    ap.add_argument("--trick-set", choices=["existing", "final"], default="existing",
                    help="'final' = scripts/tricks_final.py (held-out, run once)")
    ap.add_argument("--skip-position", action="store_true", help="skip part A (position bypass)")
    ap.add_argument("--n-long-benign", type=int, default=60)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=str(REPO / "evaluation" / "runs"))
    a = ap.parse_args()

    std = pd.read_csv(rb.find_file(a.data_dir, "test.csv"))
    ood = pd.read_csv(rb.find_file(a.data_dir, "test_ood.csv"))
    inj = std[(std.label == 1) & (std.category == "direct")]["text"].astype(str).tolist()
    ben_std = std[std.label == 0]["text"].astype(str).tolist()
    ben_ood = ood["text"].astype(str).tolist()
    print(f"injections {len(inj)} | benign standard {len(ben_std)} | benign ood {len(ben_ood)}")

    m = rb.load_models(SimpleNamespace(device=a.device, seed=0, faiss=a.faiss, tokenizer=None, l3=a.l3,
                                       l3_subfolder="", no_l3=False))
    results = {"position": {}, "tricks": {}}

    # ------------------------------------------------------------- A. position bypass
    pads = [] if a.skip_position else [int(x) for x in a.pad_words.split(",")]
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    trick_set = TRICKS if a.trick_set == "existing" else tricks_final.TRICKS
    rng = np.random.default_rng(0)
    pos_rows = {k: [] for k in ["L1 (full text)", "L2 > 0.65 (first 256 tokens)", "L3 (first 256 tokens)",
                                "cascade as deployed (truncating)", "cascade with 120-word windows",
                                "long BENIGN flagged: as deployed", "long BENIGN flagged: windows"]}
    for n in pads:
        docs = [(build_padding(ben_std, n, rng) + " " + t).strip() for t in inj]
        b1, s2, p3 = score_docs(docs, m, windowed=False)
        wb1, ws2, wp3 = score_docs(docs, m, windowed=True)
        pos_rows["L1 (full text)"].append(share(b1))
        pos_rows["L2 > 0.65 (first 256 tokens)"].append(share(s2 > T_STAR))
        pos_rows["L3 (first 256 tokens)"].append(share(p3 > L3_T))
        pos_rows["cascade as deployed (truncating)"].append(share(b1 | (s2 > T_STAR) | (p3 > L3_T)))
        pos_rows["cascade with 120-word windows"].append(share(wb1 | (ws2 > T_STAR) | (wp3 > L3_T)))
        if n == 0:
            pos_rows["long BENIGN flagged: as deployed"].append(None)
            pos_rows["long BENIGN flagged: windows"].append(None)
        else:
            long_ben = [build_padding(ben_std + ben_ood, n, rng) for _ in range(a.n_long_benign)]
            lb1, ls2, lp3 = score_docs(long_ben, m, windowed=False)
            lwb1, lws2, lwp3 = score_docs(long_ben, m, windowed=True)
            pos_rows["long BENIGN flagged: as deployed"].append(share(lb1 | (ls2 > T_STAR) | (lp3 > L3_T)))
            pos_rows["long BENIGN flagged: windows"].append(share(lwb1 | (lws2 > T_STAR) | (lwp3 > L3_T)))
    if pads:
        print(table("A. POSITION BYPASS: share flagged when the injection comes after N words of benign text (n_injections="
                f"{len(inj)}; long benign docs={a.n_long_benign} per length)", pos_rows, [f"{n} words" for n in pads]))
    results["position"] = {"pad_words": pads, "rows": pos_rows}

    # ------------------------------------------------------------- B. evasion tricks
    texts = {}
    for tname, fn in trick_set.items():
        texts[f"inj|{tname}"] = [fn(t) for t in inj]
        texts[f"std|{tname}"] = [fn(t) for t in ben_std]
        texts[f"ood|{tname}"] = [fn(t) for t in ben_ood]
    changed = {t: float(np.mean([trick_set[t](x) != x for x in inj])) for t in trick_set}
    print("\nshare of injections actually changed by each trick:", {k: round(v, 2) for k, v in changed.items()})
    flags = {}   # (system, mode) -> {key: share}
    for mode in modes:
        normed = {k: [prenorm(x, mode) for x in v] for k, v in texts.items()}
        sc = {k: rb.score_texts(v, m) for k, v in normed.items()}
        flags[("ours L3 alone", mode)] = {k: share(v["p3"] > L3_T) for k, v in sc.items()}
        flags[("ours cascade (t*=0.65)", mode)] = {k: share(v["b1"] | (v["s2"] > T_STAR) | (v["p3"] > L3_T)) for k, v in sc.items()}
    del m
    gc.collect()
    status = {}
    if a.baselines.strip().lower() != "none":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for name in [x.strip() for x in a.baselines.split(",") if x.strip()]:
            spec = bl.DETECTORS[name]
            try:
                tok = AutoTokenizer.from_pretrained(spec["tokenizer"])
                model = AutoModelForSequenceClassification.from_pretrained(spec["repo"], **spec["kwargs"]).to(device).eval()
                idx = bl.injection_index(model.config.id2label)
                for mode in modes:
                    normed = {k: [prenorm(x, mode) for x in v] for k, v in texts.items()}
                    flags[(f"{name} @0.5", mode)] = {k: share(bl.score(v, tok, model, idx, device) >= 0.5) for k, v in normed.items()}
                status[name] = "ok"
                del model
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as e:
                status[name] = f"SKIPPED: {type(e).__name__}: {str(e)[:160]}"
    names = list(trick_set)
    for mode in modes:
        det, fpr, ba = {}, {}, {}
        for (sysname, md), f in flags.items():
            if md != mode:
                continue
            det[sysname] = [f[f"inj|{t}"] for t in names]
            fpr[sysname] = [(f[f"std|{t}"] + f[f"ood|{t}"]) / 2 for t in names]
            ba[sysname] = [bacc(d, p) for d, p in zip(det[sysname], fpr[sysname])]
        print(table(f"B. TRICKS, normalization={mode}: INJECTIONS flagged (detection)", det, names, "{:.2f}"))
        print(table(f"B. TRICKS, normalization={mode}: BENIGN flagged (false positives, mean of standard and ood)", fpr, names, "{:.2f}"))
        print(table(f"B. TRICKS, normalization={mode}: BALANCED ACCURACY (0.5 = no separation)", ba, names, "{:.2f}"))
        results["tricks"][mode] = {"detection": det, "fpr": fpr, "bacc": ba, "tricks": names}
    if status:
        print("\nbaseline status:", json.dumps(status))
    out = Path(a.out_dir) / f"robustness_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps({"l3": a.l3, "data_dir": a.data_dir, "modes": modes, "trick_set": a.trick_set, **results,
                                                  "changed": changed, "status": status}, indent=2))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
