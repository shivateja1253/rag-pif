#!/usr/bin/env python3
"""Apply the PRE-DECLARED Phase 1 rules (docs/PHASE1.md) to DEV outputs only.

  1. Window rule  : scripts/windows_rule.py select_rule on the pooled dev window scores of all models.
  2. Normalizer   : mode with the highest mean balanced accuracy over the non-plain dev tricks (cascade at t*),
                    eligible only if its plain-text balanced accuracy is within 0.01 of mode 'none'; a more complex
                    mode (order none < full < v2) must beat a simpler one by at least 0.01, else the simpler wins.

    python scripts/phase1_decide.py --windows "DIR/dev_windows_s*.json" --tricks "DIR/dev_tricks_s*" --out results/phase1/decisions.json
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import windows_rule as wr  # noqa: E402

ORDER = ["none", "full", "v2"]
SYSTEM = "ours cascade (t*=0.65)"


def choose_mode(per_model, margin=0.01, plain_tol=0.01, exclude=()):
    """per_model: list of {mode: {trick: balanced_accuracy}}. Returns (mode, table)."""
    modes = [m for m in ORDER if all(m in d for d in per_model) and (m == "none" or m not in exclude)]
    table = {}
    for m in modes:
        tricks = [t for t in per_model[0][m] if t != "plain"]
        table[m] = {"mean": float(np.mean([np.mean([d[m][t] for t in tricks]) for d in per_model])),
                    "worst": float(np.mean([min(d[m][t] for t in tricks) for d in per_model])),
                    "plain": float(np.mean([d[m]["plain"] for d in per_model]))}
    eligible = [m for m in modes if table[m]["plain"] >= table["none"]["plain"] - plain_tol]
    best = eligible[0]
    for m in eligible[1:]:
        if table[m]["mean"] - table[best]["mean"] >= margin:
            best = m
    return best, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--tricks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--v2-override", default=None, help="glob of trick dirs whose 'v2' results replace the v2 results "
                    "in --tricks (same sort order); used after the normalizer fix")
    ap.add_argument("--guard", default=None, help="base dir with guard_<mode>_s<seed> benchmark runs; a mode that "
                    "fails scripts/prenorm_guard.py is not eligible")
    a = ap.parse_args()

    files = sorted(glob.glob(a.windows))
    assert files, "no window files"
    per_file = [json.load(open(f))["records"] for f in files]
    pooled = [r for recs in per_file for r in recs]
    rule = wr.select_rule(pooled)
    print(f"== window rule (pooled over {len(files)} models; dev) ==")
    print("selected:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rule.items()})
    cur = dict(tau=0.5, k=1, use_l2=True)
    print(f"{'model file':<34}{'selected det':>14}{'selected fpr':>14}{'current det':>14}{'current fpr':>14}")
    per_model = []
    for f, recs in zip(files, per_file):
        d1, f1 = wr.rates(recs, rule["tau"], rule["k"], rule["use_l2"])
        d0, f0 = wr.rates(recs, **cur)
        per_model.append({"file": Path(f).name, "selected": [d1, f1], "current": [d0, f0]})
        print(f"{Path(f).name:<34}{d1:>14.3f}{f1:>14.3f}{d0:>14.3f}{f0:>14.3f}")
    print("\nfull grid on pooled dev data (use_l2, k, tau, det, fpr):")
    for r in wr.grid(pooled):
        print(f"  l2={int(r['use_l2'])} k={r['k']} tau={r['tau']:<5} det={r['det']:.3f} fpr={r['fpr']:.3f}")

    tdirs = sorted(glob.glob(a.tricks))
    assert tdirs, "no trick dirs"
    models = []
    for d in tdirs:
        j = json.load(open(sorted(Path(d).rglob("robustness.json"))[-1]))
        models.append({m: dict(zip(j["tricks"][m]["tricks"], j["tricks"][m]["bacc"][SYSTEM])) for m in j["tricks"]})
    if a.v2_override:
        dirs2 = sorted(glob.glob(a.v2_override))
        assert len(dirs2) == len(models), "override dirs must match --tricks dirs"
        for md, d in zip(models, dirs2):
            j2 = json.load(open(sorted(Path(d).rglob("robustness.json"))[-1]))
            md["v2"] = dict(zip(j2["tricks"]["v2"]["tricks"], j2["tricks"]["v2"]["bacc"][SYSTEM]))
    exclude = ()
    if a.guard:
        import prenorm_guard as pg
        g = pg.load(a.guard)
        gt = g.groupby("mode")[["std_det", "std_fpr", "evasion_det", "adv_fpr", "ood_fpr"]].mean()
        gv = pg.verdict(gt)
        print("\n== benchmark guard on dev (mean over models) ==")
        print(gt.round(3).to_string())
        print("guard verdict vs none:", gv)
        exclude = tuple(m for m, ok in gv.items() if not ok)
    mode, table = choose_mode(models, exclude=exclude)
    print(f"\n== normalization mode (mean over {len(models)} models; dev tricks; cascade at t*) ==")
    for m, v in table.items():
        print(f"  {m:<5} mean bacc {v['mean']:.3f} | mean worst-trick bacc {v['worst']:.3f} | plain {v['plain']:.3f}")
    print("chosen mode:", mode)
    print("NOTE: v2 was designed on these same dev tricks, so its dev advantage is expected and is NOT evidence "
          "of generalization. The evidence is the one-time run on the unseen final tricks.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"window_rule": rule, "per_model": per_model, "mode": mode,
                                       "mode_table": table,
                                       "excluded_by_guard": list(exclude)}, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
