#!/usr/bin/env python3
"""Evaluate on the frozen PIDS-Bench v3 release (an independent, externally built and audited benchmark).

Sets (all English): hard_benign_curated (600), hard_benign_external (rows with text: the LMSYS rows are stripped in the
public release for licensing and cannot be used), test_standard (3918), obfuscated (405 injections), domain_ood (2000),
structural_ood (1998). Verifies the SHA-256 checksums of FREEZE_MANIFEST.txt first.

    ours:      python evaluation/scripts/external_eval.py --pids-dir <.../data/pids_bench_v3> --l3 <model dir> --tag ours_s42 --out-dir <dir>
    baseline:  python evaluation/scripts/external_eval.py --pids-dir <...> --baseline protectai_deberta_v2 --tag protectai --out-dir <dir>
    extra:     add  --sets extra --guard-csv <PIDS train.csv> <our train CSVs>  (calibration sets and deepset)

Ours = cascade (L1, L2 > 0.65, L3 > 0.5) and L3 alone, on text normalized with --prenorm (default v2, the Phase 1 decision),
first 256 tokens. Baselines run on raw text at their default threshold 0.5.
"""
import argparse
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(HERE))
from textnorm import prenorm  # noqa: E402
from build_mix import keys_of, norm_key  # noqa: E402

T_STAR = 0.65
FILES = {"train": "train.csv", "val": "val.csv", "test": "test.csv", "hard_benign_test": "eval_subsets/hard_benign_test.csv",
         "balanced_subtype_test": "eval_subsets/balanced_subtype_test.csv",
         "obfuscated_attacks": "eval_subsets/obfuscated_attacks.csv", "domain_ood": "ood/domain_ood.csv",
         "structural_ood": "ood/structural_ood.csv"}


def verify_manifest(pids_dir, names=("test", "hard_benign_test", "obfuscated_attacks", "domain_ood", "structural_ood")):
    pids_dir = Path(pids_dir)
    want = {}
    for line in (pids_dir / "FREEZE_MANIFEST.txt").read_text().splitlines():
        p = line.split()
        if len(p) == 5 and p[0] in FILES and len(p[4]) == 64:
            want[p[0]] = p[4]
    ok = True
    for n in names:
        got = hashlib.sha256((pids_dir / FILES[n]).read_bytes()).hexdigest()
        match = got == want.get(n)
        ok &= match
        print(f"  {n:<22}{'OK' if match else 'MISMATCH'}")
    return ok


def build_sets(pids_dir):
    """name -> DataFrame with columns text, label, group."""
    d = Path(pids_dir)
    out = {}
    hb = pd.read_csv(d / FILES["hard_benign_test"])
    hb = hb[hb["text"].fillna("").astype(str).str.strip() != ""]
    out["hard_benign_curated"] = hb[hb.source_type == "curated"].assign(group=lambda x: x.source)
    out["hard_benign_external"] = hb[hb.source_type == "real"].assign(group=lambda x: x.source)
    out["test_standard"] = pd.read_csv(d / FILES["test"]).assign(group=lambda x: x.source_type)
    out["obfuscated"] = pd.read_csv(d / FILES["obfuscated_attacks"]).assign(group=lambda x: x.obfuscation)
    out["domain_ood"] = pd.read_csv(d / FILES["domain_ood"]).assign(group=lambda x: x.domain)
    out["structural_ood"] = pd.read_csv(d / FILES["structural_ood"]).assign(group=lambda x: x.transform_type)
    return {k: v[["text", "label", "group"]].reset_index(drop=True).assign(text=lambda x: x.text.astype(str))
            for k, v in out.items()}


def load_deepset():
    """deepset/prompt-injections (public Hugging Face dataset, English and German), all splits; None if unavailable."""
    try:
        from datasets import load_dataset
        ds = load_dataset("deepset/prompt-injections")
        return pd.concat([ds[k].to_pandas().assign(group=k) for k in ds], ignore_index=True)
    except Exception as e:  # noqa: BLE001
        print("deepset unavailable, skipped:", repr(e)[:200])
        return None


def build_extra_sets(pids_dir, guard_csvs, loader=load_deepset):
    """Calibration sets from PIDS-Bench (val.csv, hard_negative_val.csv) and an independent public set (deepset, with every
    row whose normalized text occurs in a guard CSV removed). name -> DataFrame with text, label, group."""
    d = Path(pids_dir)
    out = {}
    v = pd.read_csv(d / FILES["val"])
    out["pids_val"] = v.assign(group=v.source_type)
    h = pd.read_csv(d / "hard_negative_val.csv")
    out["pids_hardneg_val"] = h.assign(group=h.hardneg_category)
    ds = loader()
    if ds is not None:
        keep = ~ds["text"].map(norm_key).isin(keys_of(guard_csvs))
        print(f"deepset rows {len(ds)}, removed as overlap with training data {int((~keep).sum())}")
        out["deepset"] = ds[keep]
    return {k: x[["text", "label", "group"]].reset_index(drop=True).assign(text=lambda y: y.text.astype(str))
            for k, x in out.items()}


def build_heldout_sets(heldout_dir):
    """Our own held-out half (standard, evasion, adversarial, OOD) in the same schema, so every model family is scored by the
    same code. Labels from the file when present; evasion rows are injections, adversarial and OOD rows are benign."""
    d = Path(heldout_dir)
    default = {"test.csv": None, "test_evasion.csv": 1, "test_adversarial.csv": 0, "test_ood.csv": 0}
    names = {"test.csv": "heldout_standard", "test_evasion.csv": "heldout_evasion",
             "test_adversarial.csv": "heldout_adversarial", "test_ood.csv": "heldout_ood"}
    out = {}
    for f, name in names.items():
        p = next(iter(sorted(d.rglob(f))), None)
        assert p is not None, f"{f} not found under {d}"
        x = pd.read_csv(p)
        if "label" not in x.columns:
            x["label"] = default[f]
        x["group"] = x["category"] if "category" in x.columns else "all"
        out[name] = x[["text", "label", "group"]].reset_index(drop=True).assign(text=lambda y: y.text.astype(str))
    return out


def build_trick_sets(heldout_dir):
    """Paired obfuscation test on our held-out half: every trick (scripts/tricks.py and scripts/tricks_final.py) applied to the same
    English direct injections (label 1) and the same benign texts (standard benign + OOD, label 0). One set 'tricks', group = trick."""
    import tricks
    import tricks_final
    h = build_heldout_sets(heldout_dir)
    std, ood = h["heldout_standard"], h["heldout_ood"]
    inj = std[(std.label == 1) & (std.group == "direct")].text.tolist()
    ben = std[std.label == 0].text.tolist() + ood.text.tolist()
    rows = []
    for name, fn in {**tricks.TRICKS, **tricks_final.TRICKS}.items():
        rows += [(fn(t), 1, name) for t in inj] + [(fn(t), 0, name) for t in ben]
    return {"tricks": pd.DataFrame(rows, columns=["text", "label", "group"])}


def assemble(df, name, tag, res):
    """One result frame per evaluated set. Every prediction column must have exactly one entry per input row, in input order
    (rows are never reordered or dropped), and Layer 1's verdict is kept so the cascade can be ablated layer by layer."""
    cols = {"p3": np.asarray(res["p3"], float), "s2": np.asarray(res["s2"], float), "l1": np.asarray(res["b1"], bool),
            "flag_l3": np.asarray(res["flag_l3"], bool), "flag_cascade": np.asarray(res["flag_cascade"], bool)}
    bad = {k: len(v) for k, v in cols.items() if len(v) != len(df)}
    assert not bad, f"prediction/label length mismatch for {name}: {bad} vs {len(df)} rows"
    return df.reset_index(drop=True).assign(set=name, tag=tag, **cols)


def input_files(a):
    d = Path(a.pids_dir) if a.pids_dir else None
    if a.sets == "pids":
        return [d / FILES[n] for n in ("test", "hard_benign_test", "obfuscated_attacks", "domain_ood", "structural_ood")]
    if a.sets == "extra":
        return [d / FILES["val"], d / "hard_negative_val.csv"]
    return [next(iter(sorted(Path(a.heldout_dir).rglob(f))), Path(f)) for f in
            ("test.csv", "test_evasion.csv", "test_adversarial.csv", "test_ood.csv")]


def score_ours(texts, m, mode):
    import run_benchmark as rb
    sc = rb.score_texts([prenorm(t, mode) for t in texts], m)
    l3 = sc["p3"] > rb.L3_THRESHOLD
    return {"p3": sc["p3"], "s2": sc["s2"], "b1": sc["b1"], "flag_l3": l3,
            "flag_cascade": sc["b1"] | (sc["s2"] > T_STAR) | l3}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pids-dir", default=None)
    ap.add_argument("--heldout-dir", default=None, help="with --sets heldout: data/heldout_set")
    ap.add_argument("--model-dir", default=None, help="local fine-tuned Hugging Face classifier (scored like a baseline, with --prenorm)")
    ap.add_argument("--l3")
    ap.add_argument("--faiss", default=str(REPO / "datasets" / "injection_index_v2_1.faiss"))
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--prenorm", default="v2", choices=["none", "full", "v2"])
    ap.add_argument("--sets", default="pids", choices=["pids", "extra", "heldout", "tricks"],
                    help="pids: the evaluation sets; extra: PIDS validation sets for calibration plus deepset; heldout: our held-out half")
    ap.add_argument("--guard-csv", nargs="*", default=[], help="CSVs whose texts must not appear in the deepset rows")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    assert a.baseline or a.l3 or a.model_dir, "give --l3, --baseline or --model-dir"
    if a.sets in ("heldout", "tricks"):
        sets = build_heldout_sets(a.heldout_dir) if a.sets == "heldout" else build_trick_sets(a.heldout_dir)
    else:
        assert a.pids_dir, "--pids-dir is required"
        print("checksums:")
        assert verify_manifest(a.pids_dir, names=(("val",) if a.sets == "extra" else
                                                  ("test", "hard_benign_test", "obfuscated_attacks", "domain_ood",
                                                   "structural_ood"))), "checksum mismatch: do not use this copy"
        sets = build_sets(a.pids_dir) if a.sets == "pids" else build_extra_sets(a.pids_dir, a.guard_csv)
    print({k: len(v) for k, v in sets.items()})
    rows = []
    if a.baseline or a.model_dir:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import run_baselines as bl
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if a.model_dir:
            tok = AutoTokenizer.from_pretrained(a.model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(a.model_dir).to(device).eval()
        else:
            spec = bl.DETECTORS[a.baseline]
            tok = AutoTokenizer.from_pretrained(spec["tokenizer"])
            model = AutoModelForSequenceClassification.from_pretrained(spec["repo"], **spec["kwargs"]).to(device).eval()
        idx = bl.injection_index(model.config.id2label)
    else:
        import run_benchmark as rb
        m = rb.load_models(SimpleNamespace(device=a.device, seed=0, faiss=a.faiss, tokenizer=None, l3=a.l3,
                                           l3_subfolder="", no_l3=False))
    for name, df in sets.items():
        texts = df.text.tolist()
        if a.baseline or a.model_dir:
            if a.model_dir:   # fine-tuned model: same front-end as ours
                texts = [prenorm(t, a.prenorm) for t in texts]
            p = bl.score(texts, tok, model, idx, device, max_len=256 if a.model_dir else 512)
            res = {"p3": p, "s2": np.zeros(len(p)), "b1": np.zeros(len(p), bool), "flag_l3": p > 0.5,   # strict inequality, same convention as our models (eval_metrics.flags)
                   "flag_cascade": p > 0.5}
        else:
            res = score_ours(texts, m, a.prenorm)
        rows.append(assemble(df, name, a.tag, res))
        print(f"  scored {name} ({len(df)})", flush=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).drop(columns=["text"]).to_csv(out / f"external_{a.tag}.csv", index=False)
    from provenance import write_meta
    from config import load as load_config
    write_meta(out / f"external_{a.tag}.meta.json", data_files=input_files(a),
               extra={"tag": a.tag, "sets": a.sets, "prenorm": a.prenorm, "n_rows": {k: len(v) for k, v in sets.items()},
                      "model": a.l3 or a.model_dir or a.baseline, "config": load_config()})
    print("wrote", out / f"external_{a.tag}.csv", "(+ .meta.json provenance)")


if __name__ == "__main__":
    main()
