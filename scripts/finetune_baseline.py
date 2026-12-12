#!/usr/bin/env python3
"""Fine-tune the ProtectAI detector (protectai/deberta-v3-base-prompt-injection-v2) on OUR training rows with OUR recipe,
so that data and training recipe are held equal and only the model differs from scripts/train_l3.py.

Recipe (identical to train_l3.py): same training rows (--train), same validation file, weighted cross entropy with class weights
len/(2*count), 5 epochs, batch 16, learning rate 2e-5, weight decay 0.01, warmup 10 percent of steps, max length 256, last-epoch
checkpoint (no selection), deterministic mode (warn only), seed --seed. The model STARTS from ProtectAI's released weights.

    python scripts/finetune_baseline.py --train data/aug/train_aug.csv --val data/v2_1/val.csv --seed 42 --out <dir>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, TrainingArguments,
                          set_seed)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "evaluation" / "scripts"))
from train_l3 import WeightedTrainer, f1_stats, load, sha256_file  # noqa: E402
import run_baselines as bl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default="data/v2_1/val.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", default="protectai_deberta_v2")
    ap.add_argument("--ckpt-dir", default="/tmp/ft_checkpoints")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--fp16", action="store_true")
    a = ap.parse_args()

    set_seed(a.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    spec = bl.DETECTORS[a.detector]
    tok = AutoTokenizer.from_pretrained(spec["tokenizer"])
    model = AutoModelForSequenceClassification.from_pretrained(spec["repo"], **spec["kwargs"])
    idx = bl.injection_index(model.config.id2label)
    assert idx == 1, f"expected injection to be class 1, got {model.config.id2label}"

    train, val = load(a.train), load(a.val)
    counts = np.bincount(train["label"].to_numpy(), minlength=2)
    weights = torch.tensor(len(train) / (2.0 * counts), dtype=torch.float32)
    print(f"train rows {len(train)} (benign {counts[0]}, injection {counts[1]}) | val rows {len(val)} | class weights {weights.numpy().round(3).tolist()}")

    def to_ds(df):
        ds = Dataset.from_pandas(df.reset_index(drop=True), preserve_index=False)
        ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=a.max_len), batched=True, remove_columns=["text"])
        return ds.rename_column("label", "labels")

    train_ds, val_ds = to_ds(train), to_ds(val)
    steps_per_epoch = math.ceil(len(train) / a.bs)
    targs = TrainingArguments(
        output_dir=a.ckpt_dir, num_train_epochs=a.epochs, per_device_train_batch_size=a.bs, per_device_eval_batch_size=32,
        learning_rate=a.lr, weight_decay=a.wd, warmup_steps=int(a.warmup * steps_per_epoch * a.epochs),
        eval_strategy="epoch", save_strategy="no", seed=a.seed, data_seed=a.seed, fp16=a.fp16, report_to="none",
        logging_steps=20)

    def compute_metrics(p):
        s = f1_stats(np.argmax(p.predictions, axis=-1), p.label_ids)
        return {k: float(s[k]) for k in ["f1", "precision", "recall"]}

    trainer = WeightedTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                              data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics, class_weights=weights)
    print("\n=== TRAINING ===")
    trainer.train()
    best = trainer.evaluate()
    history = [{"epoch": e["epoch"], "eval_loss": e["eval_loss"], "eval_f1": e["eval_f1"]}
               for e in trainer.state.log_history if "eval_f1" in e]
    print("per-epoch val:", [(round(h["epoch"]), round(h["eval_loss"], 4), round(h["eval_f1"], 4)) for h in history])

    final = out / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    tok2 = AutoTokenizer.from_pretrained(str(final))
    m2 = AutoModelForSequenceClassification.from_pretrained(str(final)).to(dev).eval()
    preds = []
    for i in range(0, len(val), 32):
        enc = tok2(val["text"].tolist()[i:i + 32], return_tensors="pt", truncation=True, max_length=a.max_len, padding=True).to(dev)
        with torch.no_grad():
            preds.append(m2(**enc).logits.float().cpu())
    s = f1_stats(torch.cat(preds).argmax(-1).numpy(), val["label"].to_numpy())
    gap = abs(s["f1"] - best["eval_f1"])
    print(f"reloaded-from-disk val F1 {s['f1']:.4f} vs trainer {best['eval_f1']:.4f} (gap {gap:.4f})")
    if gap > 0.02:
        raise RuntimeError("reloaded model does not match the in-memory model")
    (out / "meta.json").write_text(json.dumps({
        "detector": a.detector, "start_weights": spec["repo"], "train": a.train, "train_sha256": sha256_file(a.train),
        "val": a.val, "rows": int(len(train)), "seed": a.seed, "epochs": a.epochs, "bs": a.bs, "lr": a.lr, "wd": a.wd,
        "warmup": a.warmup, "max_len": a.max_len, "fp16": a.fp16, "selection": "last", "eval_history": history,
        "val_f1_reloaded": s["f1"]}, indent=2))
    print("saved", final)


if __name__ == "__main__":
    main()
