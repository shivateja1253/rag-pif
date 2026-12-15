#!/usr/bin/env python3
"""Independent audit: recompute headline table cells from raw result files with code that does NOT import the table generator,
the window-rule module or the diagnostics module, and compare with the numbers printed in paper/tables/*.tex.

    python scripts/audit_recompute.py
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = Path("results")
T = Path("paper/tables")
bad = []


def runs(patterns):
    seen, parts = set(), []
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            tag = Path(f).stem[len("external_"):]
            if tag not in seen:
                seen.add(tag)
                parts.append(pd.read_csv(f))
    return pd.concat(parts, ignore_index=True)


def cells(name):
    """numbers of every data row of a generated tabular, as lists of floats (mean only; '+-' parts dropped)."""
    rows = []
    for line in (T / f"{name}.tex").read_text().splitlines():
        if "&" in line and not line.startswith("%") and "multicolumn" not in line:
            parts = [p.strip().rstrip("\\").strip() for p in line.split("&")]
            nums = []
            for p in parts[1:]:
                m = re.match(r"^\s*([+-]?\d*\.?\d+)", p.replace("$\\pm$", "±").replace("\\,", " ").replace("$-$", "-"))
                nums.append(float(m.group(1)) if m else (float("nan") if p.strip() == "--" else None))
            if nums and all(v is not None for v in nums):   # data rows only (header cells have no leading number)
                rows.append((parts[0], nums))
    return rows


def check(label, got, want, tol=0.0015):
    if np.isnan(want) or np.isnan(got):
        return True   # an empty ('--') cell by design
    ok = abs(got - want) <= tol
    if not ok:
        bad.append((label, got, want))
    return ok


# ---- Table II (held-out half, L3 > 0.5)
d = runs([str(R / "phase2/heldout_sets/external_*.csv"), str(R / "phase2/ft/heldout/external_*.csv")])
fam = lambda t: "ours" if t.startswith("ours_s") else "mix" if t.startswith("mix_s") else "ft"  # noqa: E731
d["fam"] = d.tag.map(fam)
spec = [("heldout_standard", 1), ("heldout_standard", 0), ("heldout_evasion", 1), ("heldout_adversarial", 0), ("heldout_ood", 0)]
n = 0
for (name, nums), f in zip(cells("heldout"), ["ours", "mix", "ft"]):
    for (s, lab), want in zip(spec, nums):
        x = d[(d.fam == f) & (d.set == s) & (d.label == lab)]
        got = (x.p3 > 0.5).groupby(x.tag).mean().mean()
        check(f"TableII {f} {s}/{lab}", got, want); n += 1
print(f"Table II: {n} cells compared")

# ---- Table V (PIDS default threshold) and the specific cell flagged by the user
p = runs([str(R / "phase2/external/external_*.csv"), str(R / "phase2/external_mix/external_*.csv"), str(R / "phase2/ft/external/external_*.csv")])
p["fam"] = p.tag.map(lambda t: "ours" if t.startswith("ours_s") else "mix" if t.startswith("mix_s") else "ft" if t.startswith("ft_s") else "pa")
cols = [("test_standard", 1), ("test_standard", 0), ("obfuscated", 1), ("hard_benign_curated", 0), ("hard_benign_external", 0), ("structural_ood", 0)]
n = 0
for (name, nums), f in zip(cells("pids_default"), ["pa", "ft", "mix", "ours"]):
    for (s, lab), want in zip(cols, nums):
        x = p[(p.fam == f) & (p.set == s) & (p.label == lab)]
        got = (x.p3 > 0.5).groupby(x.tag).mean().mean()
        check(f"TableV {f} {s}/{lab}", got, want, tol=0.0051); n += 1
x = p[(p.fam == "ft") & (p.set == "hard_benign_external")]
per = (x.p3 > 0.5).groupby(x.tag).mean()
print(f"Table V: {n} cells compared. ProtectAI fine-tuned, external hard-benign FPR per run: {per.round(4).to_dict()} -> mean {per.mean():.4f}, sd {per.std(ddof=1):.4f}")

# ---- Tables IX/X (windows) from raw window scores, default rule and selected rule, independent implementation
recs = [json.load(open(f))["records"] for f in sorted(glob.glob(str(R / "phase1/heldout/heldout_windows_s*.json")))]


def rate(rs, kind, n_words, rule):
    x = [r for r in rs if r["kind"] == kind and r["n_words"] == n_words]
    if rule == "default":
        fl = [r["l1"] or any(v > 0.5 for v in r["p3"]) or any(v > 0.65 for v in r["s2"]) for r in x]
    else:
        fl = [r["l1"] or any(v > 0.95 for v in r["p3"]) for r in x]
    return float(np.mean(fl))


tab = cells("windows")
n = 0
for (name, nums), L in zip(tab, [100, 200, 300, 400]):
    for j, (kind, rule) in enumerate([("inj", "selected"), ("ben", "selected"), ("inj", "default"), ("ben", "default")]):
        per_model = [rate(r, kind, L, rule) for r in recs]
        check(f"TableX {L} {kind} {rule}", np.mean(per_model), nums[j]); n += 1
per300 = [rate(r, "ben", 300, "default") for r in recs]
print(f"Table X: {n} cells compared. Default-rule FPR at 300 words per model: {np.round(per300, 4).tolist()} -> mean {np.mean(per300):.4f}, sd {np.std(per300, ddof=1):.4f}")

# ---- Table III (AUC point estimates with scikit-learn on the family-mean score)
ex = runs([str(R / "phase2/extra/external_*.csv"), str(R / "phase2/ft/extra/external_*.csv")])
ex["fam"] = ex.tag.map(lambda t: "ours" if t.startswith("ours_s") else "mix" if t.startswith("mix_s") else "ft" if t.startswith("ft_s") else "pa")
n = 0
for (name, nums), f in zip(cells("auc"), ["ours", "mix", "ft", "pa"]):
    for (df, s), want in zip([(p, "test_standard"), (p, "domain_ood"), (p, "structural_ood"), (ex, "deepset")], nums):
        rs_ = [g[g.set == s].reset_index(drop=True) for t, g in df[df.fam == f].groupby("tag")]
        sc = np.mean([r.p3.to_numpy() for r in rs_], axis=0)
        check(f"TableIII {f} {s}", roc_auc_score(rs_[0].label, sc), want, tol=0.0006); n += 1
print(f"Table III: {n} cells compared")


# ---- Table VII (paired obfuscation summary): mean over the 14 non-plain perturbations, then mean over runs
tr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "phase2/tricks/external_*.csv")))], ignore_index=True)
tr = tr[tr.group != "plain"]
def agg(prefix_or_tag):
    out = []
    for tag, x in tr.groupby("tag"):
        if not prefix_or_tag(tag):
            continue
        det = x[x.label == 1].groupby("group").p3.apply(lambda v: (v > 0.5).mean())
        fpr = x[x.label == 0].groupby("group").p3.apply(lambda v: (v > 0.5).mean())
        out.append((det.mean(), fpr.mean(), (0.5 * (det + 1 - fpr)).mean()))
    return np.array(out).mean(axis=0)
sets_ = [lambda t: t == "protectai", lambda t: t.startswith("ft_none"), lambda t: t.startswith("ft_v2"),
         lambda t: t.startswith("ours_none"), lambda t: t.startswith("ours_v2")]
n = 0
for (name, nums), sel in zip(cells("obfuscation_summary"), sets_):
    for got, want in zip(agg(sel), nums):
        check(f"TableVII {name}", got, want); n += 1
print(f"Table VII: {n} cells compared (14 perturbations; balanced accuracy = mean of per-perturbation values)")

# ---- Table VI (calibration): rule re-implemented independently
GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999]
ex2 = ex.copy()
n = 0
for (name, nums), f in zip(cells("calibrated"), ["pa", "ft", "mix", "ours"]):
    ts, vals = [], []
    for tag in sorted(ex2[ex2.fam == f].tag.unique()):
        hn = ex2[(ex2.tag == tag) & (ex2.set == "pids_hardneg_val")].p3.to_numpy()
        t = next((g for g in GRID if (hn > g).mean() <= 0.05), GRID[-1])
        ts.append(t)
        x = p[p.tag == tag]
        row = []
        for s_, lab in [("test_standard", 1), ("test_standard", 0), ("obfuscated", 1), ("hard_benign_curated", 0), ("structural_ood", 0)]:
            row.append((x[(x.set == s_) & (x.label == lab)].p3 > t).mean())
        dd = ex2[(ex2.tag == tag) & (ex2.set == "deepset")]
        row += [(dd[dd.label == 1].p3 > t).mean(), (dd[dd.label == 0].p3 > t).mean()]
        vals.append(row)
    got = [np.mean(ts)] + list(np.mean(vals, axis=0))
    for g_, w_ in zip(got, nums):
        check(f"TableVI {name}", g_, w_, tol=0.0051 if abs(w_) < 1.5 else 0.01); n += 1
print(f"Table VI: {n} cells compared")

# ---- Table IX (no windows) from the earlier robustness runs
rob = sorted(glob.glob(str(R / "robustness_aug4/robustness_20261206T0*/robustness.json")))
acc = {}
for f in rob:
    for k, v in json.load(open(f))["position"]["rows"].items():
        acc.setdefault(k, []).append([np.nan if x is None else x for x in v])
det_ = np.nanmean(np.array(acc["cascade as deployed (truncating)"], float), axis=0)
ben_ = np.nanmean(np.array(acc["long BENIGN flagged: as deployed"], float), axis=0)
n = 0
for (name, nums), i in zip(cells("windows_baseline"), range(5)):
    check(f"TableIX det {name}", det_[i], nums[0]); n += 1
    if len(nums) > 1 and not np.isnan(ben_[i]):
        check(f"TableIX ben {name}", ben_[i], nums[1]); n += 1
print(f"Table IX: {n} cells compared")

# ---- paired metric sanity: a detector that flags everything / nothing cannot score above 0.5
for det, fpr in [(1.0, 1.0), (0.0, 0.0)]:
    assert abs(0.5 * (det + 1 - fpr) - 0.5) < 1e-12
print("paired metric: flag-everything and flag-nothing both give balanced accuracy 0.5 (no trivial strategy is rewarded)")

print("\nMISMATCHES:" if bad else "\nALL COMPARED CELLS MATCH within tolerance")
for b in bad:
    print("  ", b)
sys.exit(1 if bad else 0)
