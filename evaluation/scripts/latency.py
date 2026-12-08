#!/usr/bin/env python3
"""Per-layer latency (milliseconds per document, median and 95th percentile), one document at a time.

    python evaluation/scripts/latency.py --data-dir data/dev_set --l3 <model dir> --out <file.json>
"""
import argparse
import json
import sys
import time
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


def timed(fn, items, sync):
    out = []
    for x in items:
        sync()
        t0 = time.perf_counter()
        fn(x)
        sync()
        out.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(float(np.median(out)), 2), "p95_ms": round(float(np.percentile(out, 95)), 2), "n": len(out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--faiss", default=str(REPO / "datasets" / "injection_index_v2_1.faiss"))
    ap.add_argument("--l3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    m = rb.load_models(SimpleNamespace(device=a.device, seed=0, faiss=a.faiss, tokenizer=None, l3=a.l3,
                                       l3_subfolder="", no_l3=False))
    torch = m["torch"]
    sync = torch.cuda.synchronize if m["device"] == "cuda" else (lambda: None)
    std = pd.read_csv(rb.find_file(a.data_dir, "test.csv"))
    texts = std["text"].astype(str).tolist()[: a.n]
    pool = std[std.label == 0]["text"].astype(str).tolist()
    rng = np.random.default_rng(0)
    long_docs = [build_padding(pool, 400, rng) for _ in range(min(a.n, 30))]

    def l2(t):
        v = m["l2"].encode([t], normalize_embeddings=True).astype("float32")
        m["index"].search(v, 1)

    def l3(t):
        enc = m["tok"](t, return_tensors="pt", truncation=True, max_length=256, padding=True).to(m["device"])
        with torch.no_grad():
            m["l3"](**enc)

    def cascade(t):
        rb.layer1_filter(t)
        l2(t)
        l3(t)

    def cascade_windowed(t):
        rb.layer1_filter(t)
        for w in windows(t):
            l2(w)
            l3(w)

    for t in texts[:5]:  # warm-up
        cascade(t)
    res = {"device": m["device"], "gpu": torch.cuda.get_device_name(0) if m["device"] == "cuda" else None,
           "L1": timed(rb.layer1_filter, texts, sync), "L2": timed(l2, texts, sync), "L3": timed(l3, texts, sync),
           "cascade_standard_docs": timed(cascade, texts, sync),
           "cascade_400_word_docs_truncating": timed(cascade, long_docs, sync),
           "cascade_400_word_docs_windowed": timed(cascade_windowed, long_docs, sync),
           "windows_per_400_word_doc": len(windows(long_docs[0]))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
