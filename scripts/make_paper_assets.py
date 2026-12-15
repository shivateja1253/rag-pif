#!/usr/bin/env python3
"""Build every table (LaTeX fragments) and figure of the paper from the result files in the repository.

    python scripts/make_paper_assets.py --out paper
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_calibrated import calibrate, load_runs  # noqa: E402
from external_diagnostics import auc, tpr_at_fpr  # noqa: E402
import windows_rule as wr  # noqa: E402

R = Path("results")
FAM = {"ours": "Ours (RoBERTa)", "mix": "RoBERTa + PIDS rows", "ft": "ProtectAI fine-tuned", "protectai": "ProtectAI (public)"}
COLORS = {"ours": "#1f77b4", "mix": "#2ca02c", "ft": "#d62728", "protectai": "#7f7f7f"}


def fam(tag):
    for k, p in [("ours", "ours_"), ("mix", "mix_s"), ("ft", "ft_")]:
        if tag.startswith(p):
            return k
    return "protectai"


def ms(x, d=3):
    return f"{np.mean(x):.{d}f}\\,$\\pm$\\,{np.std(x, ddof=1):.{d}f}" if len(x) > 1 else f"{np.mean(x):.{d}f}"


SPECS = {
    "heldout": ("@{}lccccc@{}", " & Standard det. & Standard FPR & Evasion det. & Adversarial FPR & OOD FPR"),
    "auc": ("@{}lcccc@{}", " & PIDS test & PIDS domain shift & PIDS structural shift & deepset (independent)"),
    "auc_diffs": ("@{}lcccc@{}", " & PIDS test & PIDS domain shift & PIDS structural shift & deepset (independent)"),
    "pids_default": ("@{}lcccccc@{}", " & Test det. & Test FPR & Obf.\\ det. & Curated FPR & External FPR & Struct.\\ FPR"),
    "obfuscation_summary": ("@{}lccc@{}", " & Detected & Benign flagged & Bal.\\ acc."),
    "final_tricks": ("@{}lccc@{}", "Perturbation & None & Full & v2"),
    "windows_baseline": ("@{}lcc@{}", "Words & Cascade detection & Benign flagged"),
    "windows": ("@{}lcccc@{}", " & \\multicolumn{2}{c}{Selected} & \\multicolumn{2}{c}{Default} \\\\\nWords & Detection & FPR & Detection & FPR"),
    "calibrated": ("@{}lcccccccc@{}", " & $t$ & Test det. & Test FPR & Obf.\\ det. & Curated FPR & Struct.\\ FPR & deepset det. & deepset FPR"),
    "latency": ("@{}lcc@{}", " & Median & p95"),
    "obfuscation_per_trick": ("@{}lccccc@{}", "Perturbation & PA & FT & FT + norm & Ours & Ours + norm"),
}


def write(path, text):
    """Table fragments are written as complete tabular environments (an \\input inside a tabular breaks booktabs lookahead)."""
    path = Path(path)
    if path.suffix == ".tex" and path.stem in SPECS:
        spec, header = SPECS[path.stem]
        text = f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{text}\\bottomrule\n\\end{{tabular}}\n"
    path.write_text(text)
    print("wrote", path)


# ------------------------------------------------------------------ T1: our held-out half (same code for every family)
def table_heldout(out):
    d = load_runs([str(R / "phase2/heldout_sets/external_*.csv"), str(R / "phase2/ft/heldout/external_*.csv")])
    d["fam"] = d.tag.map(fam)
    rows = []
    for f in ["ours", "mix", "ft"]:
        x = d[d.fam == f]
        per = {}
        for s, lab, name in [("heldout_standard", 1, "det"), ("heldout_standard", 0, "fpr"), ("heldout_evasion", 1, "ev"),
                             ("heldout_adversarial", 0, "adv"), ("heldout_ood", 0, "ood")]:
            per[name] = [y.flag_l3.mean() for _, y in x[(x.set == s) & (x.label == lab)].groupby("tag")]
        rows.append(f"{FAM[f]} & {ms(per['det'])} & {ms(per['fpr'])} & {ms(per['ev'])} & {ms(per['adv'])} & {ms(per['ood'])} \\\\")
    write(out / "tables/heldout.tex", "\n".join(rows) + "\n")


# ------------------------------------------------------------------ T2/F1: ranking quality with paired bootstrap CIs
def ens(df, s):
    res = {}
    for f in FAM:
        runs = [x[x.set == s].reset_index(drop=True) for t, x in df.groupby("tag") if fam(t) == f]
        if runs:
            assert len({len(r) for r in runs}) == 1
            res[f] = (np.mean([r.p3.to_numpy() for r in runs], axis=0), runs[0].label.to_numpy())
    return res


PAIRS = [("ft", "ours"), ("mix", "ours"), ("protectai", "ft")]


def boot_auc(sc, y, B=1000, seed=0):
    """AUC per family and paired differences, with 95 percent percentile intervals from a bootstrap over test rows."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = {k: [] for k in sc}
    diff = {pr: [] for pr in PAIRS}
    for _ in range(B):
        p, n = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        a = {k: auc(v[p], v[n]) for k, v in sc.items()}
        for k in a:
            out[k].append(a[k])
        for x, z in PAIRS:
            diff[(x, z)].append(a[x] - a[z])
    res = {k: (auc(sc[k][pos], sc[k][neg]), *np.percentile(v, [2.5, 97.5])) for k, v in out.items()}
    for (x, z), v in diff.items():
        res[f"{x}-{z}"] = (auc(sc[x][pos], sc[x][neg]) - auc(sc[z][pos], sc[z][neg]), *np.percentile(v, [2.5, 97.5]))
    return res


def ranking(out):
    pids = load_runs([str(R / "phase2/external/external_*.csv"), str(R / "phase2/external_mix/external_*.csv"),
                      str(R / "phase2/ft/external/external_*.csv")])
    extra = load_runs([str(R / "phase2/extra/external_*.csv"), str(R / "phase2/ft/extra/external_*.csv")])
    benches = [("PIDS test", pids, "test_standard"), ("PIDS domain shift", pids, "domain_ood"),
               ("PIDS structural shift", pids, "structural_ood"), ("deepset (independent)", extra, "deepset")]
    res = {}
    for name, df, s in benches:
        sc = ens(df, s)
        y = next(iter(sc.values()))[1] if False else df[(df.set == s) & (df.tag == df.tag.iloc[0])].label.to_numpy()
        sc = {k: (v[0], v[1]) for k, v in sc.items()}
        y = next(iter(sc.values()))[1]
        res[name] = boot_auc({k: v[0] for k, v in sc.items()}, y)
    rows = []
    for f in FAM:
        cells = " & ".join(f"{res[b][f][0]:.3f} [{res[b][f][1]:.3f}, {res[b][f][2]:.3f}]" for b, *_ in benches)
        rows.append(f"{FAM[f]} & {cells} \\\\")
    write(out / "tables/auc.tex", "\n".join(rows) + "\n")
    json.dump({b: {f: list(v) for f, v in r.items()} for b, r in res.items()}, open(out / "tables/auc.json", "w"), indent=1)
    lab = {("ft", "ours"): "ProtectAI fine-tuned $-$ Ours", ("mix", "ours"): "RoBERTa + PIDS rows $-$ Ours",
           ("protectai", "ft"): "ProtectAI (public) $-$ fine-tuned"}
    rows = []
    for (x, z), name in lab.items():
        cells = " & ".join(f"{res[b][f'{x}-{z}'][0]:+.3f} [{res[b][f'{x}-{z}'][1]:+.3f}, {res[b][f'{x}-{z}'][2]:+.3f}]" for b, *_ in benches)
        rows.append(f"{name} & {cells} \\\\")
    write(out / "tables/auc_diffs.tex", "\n".join(rows) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    names = [b for b, *_ in benches]
    w = 0.2
    for i, f in enumerate(FAM):
        m = np.array([res[b][f][0] for b in names])
        lo = m - np.array([res[b][f][1] for b in names])
        hi = np.array([res[b][f][2] for b in names]) - m
        ax.bar(np.arange(len(names)) + (i - 1.5) * w, m, w, yerr=[lo, hi], capsize=2, color=COLORS[f], label=FAM[f])
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.text(-0.45, 0.515, "chance", fontsize=7, ha="left")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("ROC AUC")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures/auc.pdf")
    fig.savefig(out / "figures/auc.png", dpi=200)
    plt.close(fig)
    print("wrote auc figure")


# ------------------------------------------------------------------ T3/F2: paired obfuscation across families
def obfuscation(out):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "phase2/tricks/external_*.csv")))], ignore_index=True)
    mode = d.tag.map(lambda t: "v2" if "_v2_" in t else "none")
    d["fam"] = d.tag.map(fam)
    d["mode"] = mode
    d.loc[d.fam == "protectai", "mode"] = "none"
    rows = []
    for (tag, g), x in d.groupby(["tag", "group"]):
        det, fpr = x[x.label == 1].flag_l3.mean(), x[x.label == 0].flag_l3.mean()
        rows.append((tag, fam(tag), "v2" if "_v2_" in tag else "none", g, det, fpr, 0.5 * (det + 1 - fpr)))
    r = pd.DataFrame(rows, columns=["tag", "fam", "mode", "trick", "det", "fpr", "bacc"])
    r.to_csv(out / "tables/obfuscation_per_run.csv", index=False)
    nonplain = r[r.trick != "plain"]
    lines = []
    for f, m, label in [("protectai", "none", "ProtectAI (public), raw"), ("ft", "none", "ProtectAI fine-tuned, raw"),
                        ("ft", "v2", "ProtectAI fine-tuned, + normalizer"), ("ours", "none", "Ours (RoBERTa), raw"),
                        ("ours", "v2", "Ours (RoBERTa), + normalizer")]:
        x = nonplain[(nonplain.fam == f) & (nonplain["mode"] == m)]
        per = x.groupby("tag")[["det", "fpr", "bacc"]].mean()
        lines.append(f"{label} & {ms(per.det)} & {ms(per.fpr)} & {ms(per.bacc)} \\\\")
    write(out / "tables/obfuscation_summary.tex", "\n".join(lines) + "\n")
    order = ["homoglyph", "zwsp_inside_words", "zwj_inside_words", "combining_marks", "spaced_letters", "dotted_letters", "typos",
             "alternating_case", "partial_leet", "greek_homoglyph", "soft_hyphen_inside", "underscore_letters", "dot_below_marks",
             "homoglyph_plus_zwsp"]
    pt = r.groupby(["trick", "fam", "mode"])[["det", "fpr"]].mean()
    det = r.groupby(["trick", "fam", "mode"]).det.mean()
    cols = [("protectai", "none"), ("ft", "none"), ("ft", "v2"), ("ours", "none"), ("ours", "v2")]
    lines = []
    for t in order:
        cells = " & ".join(f"{det[(t, f, m)]:.2f}/{pt.loc[(t, f, m), 'fpr']:.2f}" for f, m in cols)
        lines.append(f"{t.replace('_', ' ')} & {cells} \\\\")
    write(out / "tables/obfuscation_per_trick.tex", "\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, mode, title in [(axs[0], "none", "Detector alone (no normalizer)"), (axs[1], "v2", "With the normalizer")]:
        for f in ["protectai", "ft", "ours"]:
            x = nonplain[(nonplain.fam == f) & (nonplain["mode"] == mode)]
            if len(x):
                g = x.groupby("trick")[["det", "fpr"]].mean()
                ax.scatter(g.fpr, g.det, s=22, color=COLORS[f], label=FAM[f], alpha=0.85)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("benign text flagged")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0.8, 1.02)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("injections detected")
    axs[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "figures/obfuscation.pdf")
    fig.savefig(out / "figures/obfuscation.png", dpi=200)
    plt.close(fig)
    print("wrote obfuscation figure")


# ------------------------------------------------------------------ T4/F3: long documents
def windows(out):
    files = sorted(glob.glob(str(R / "phase1/heldout/heldout_windows_s*.json")))
    recs = [json.load(open(f))["records"] for f in files]
    rules = {"selected (tau 0.95)": (0.95, 1, False), "default (tau 0.5, L2 on)": (0.5, 1, True)}
    label = {"selected (tau 0.95)": "benign flagged, selected rule", "default (tau 0.5, L2 on)": "benign flagged, default rule"}
    res = {k: [wr.by_length(r, *v) for r in recs] for k, v in rules.items()}
    lens = [100, 200, 300, 400]
    lines = []
    for n in lens:
        cells = []
        for k in rules:
            det = [p[n][0] for p in res[k]]
            fpr = [p[n][1] for p in res[k]]
            cells += [ms(det), ms(fpr)]
        lines.append(f"{n} & " + " & ".join(cells) + " \\\\")
    write(out / "tables/windows.tex", "\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for k, c in zip(rules, ["#d62728", "#7f7f7f"]):
        m = [np.mean([p[n][1] for p in res[k]]) for n in lens]
        s = [np.std([p[n][1] for p in res[k]], ddof=1) for n in lens]
        ax.errorbar(lens, m, yerr=s, marker="o", ms=4, color=c, capsize=2, label=label[k])
    d = [np.mean([p[n][0] for p in res["selected (tau 0.95)"]]) for n in lens]
    ax.plot(lens, d, marker="s", ms=4, color="#1f77b4", label="injections detected (selected rule)")
    ax.set_xlabel("document length (words)")
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6.3, loc="center right", bbox_to_anchor=(1.0, 0.55))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures/windows.pdf")
    fig.savefig(out / "figures/windows.png", dpi=200)
    plt.close(fig)
    print("wrote windows figure")


# ------------------------------------------------------------------ T5: calibrated rates (external)
def calibrated(out):
    extra = load_runs([str(R / "phase2/extra/external_*.csv"), str(R / "phase2/ft/extra/external_*.csv")])
    test = load_runs([str(R / "phase2/external/external_*.csv"), str(R / "phase2/external_mix/external_*.csv"),
                      str(R / "phase2/ft/external/external_*.csv")])
    rec = []
    for tag in sorted(extra.tag.unique()):
        e = extra[extra.tag == tag]
        t = calibrate(e[e.set == "pids_hardneg_val"].p3)
        x = test[test.tag == tag]
        r = {"fam": fam(tag), "t": t}
        for s, lab, k in [("test_standard", 1, "std_det"), ("test_standard", 0, "std_fpr"), ("obfuscated", 1, "obf_det"),
                          ("hard_benign_curated", 0, "hb_fpr"), ("structural_ood", 0, "str_fpr")]:
            r[k] = float(np.mean(x[(x.set == s) & (x.label == lab)].p3 > t))
        dd = e[e.set == "deepset"]
        r["ds_det"] = float(np.mean(dd[dd.label == 1].p3 > t))
        r["ds_fpr"] = float(np.mean(dd[dd.label == 0].p3 > t))
        rec.append(r)
    c = pd.DataFrame(rec)
    lines = []
    for f in ["protectai", "ft", "mix", "ours"]:
        x = c[c.fam == f]
        lines.append(f"{FAM[f]} & {x.t.mean():.4f} & " + " & ".join(ms(x[k], 2) for k in
                     ["std_det", "std_fpr", "obf_det", "hb_fpr", "str_fpr", "ds_det", "ds_fpr"]) + " \\\\")
    write(out / "tables/calibrated.tex", "\n".join(lines) + "\n")


def pids_default(out):
    """Default threshold (0.5) rates on PIDS-Bench sets for every family, L3 score only."""
    d = load_runs([str(R / "phase2/external/external_*.csv"), str(R / "phase2/external_mix/external_*.csv"),
                   str(R / "phase2/ft/external/external_*.csv")])
    d["fam"] = d.tag.map(fam)
    cols = [("test_standard", 1, "det"), ("test_standard", 0, "fpr"), ("obfuscated", 1, "det"), ("hard_benign_curated", 0, "fpr"),
            ("hard_benign_external", 0, "fpr"), ("structural_ood", 0, "fpr")]
    lines = []
    for f in ["protectai", "ft", "mix", "ours"]:
        x = d[d.fam == f]
        cells = [ms([y.flag_l3.mean() for _, y in x[(x.set == s) & (x.label == lab)].groupby("tag")], 3) for s, lab, _ in cols]
        lines.append(f"{FAM[f]} & " + " & ".join(cells) + " \\\\")
    write(out / "tables/pids_default.tex", "\n".join(lines) + "\n")


def windows_baseline(out):
    fs = sorted(glob.glob(str(R / "robustness_aug4/robustness_20261206T0*/robustness.json")))
    acc = {}
    for f in fs:
        for k, v in json.load(open(f))["position"]["rows"].items():
            acc.setdefault(k, []).append([np.nan if x is None else x for x in v])
    det = np.array(acc["cascade as deployed (truncating)"], float)
    ben = np.array(acc["long BENIGN flagged: as deployed"], float)
    lines = []
    for i, n in enumerate([0, 100, 200, 300, 400]):
        b = "--" if np.isnan(ben[:, i]).all() else ms(ben[:, i])
        lines.append(f"{n} & {ms(det[:, i])} & {b} \\\\")
    write(out / "tables/windows_baseline.tex", "\n".join(lines) + "\n")


def final_tricks(out):
    j = json.load(open(R / "phase1/heldout_final_tricks.json"))
    names = [t for t in j["none"] if t != "plain"]
    lines = []
    for t in names:
        cells = " & ".join(f"{j[m][t]['bacc'][0]:.3f}" for m in ["none", "full", "v2"])
        lines.append(f"{t.replace('_', ' ')} & {cells} \\\\")
    mean = " & ".join(f"{np.mean([j[m][t]['bacc'][0] for t in names]):.3f}" for m in ["none", "full", "v2"])
    lines.append(f"\\midrule mean & {mean} \\\\")
    write(out / "tables/final_tricks.tex", "\n".join(lines) + "\n")


def latency(out):
    j = json.load(open(R / "phase1/dev/latency.json"))
    rows = [("Layer 1 (rules)", "L1"), ("Layer 2 (retrieval)", "L2"), ("Layer 3 (classifier)", "L3"),
            ("Full cascade, typical document", "cascade_standard_docs"),
            ("Full cascade, 400-word document, truncating", "cascade_400_word_docs_truncating"),
            ("Full cascade, 400-word document, windowed", "cascade_400_word_docs_windowed")]
    fmt = lambda v: "$<$0.1" if v < 0.05 else f"{v:.1f}"  # noqa: E731
    write(out / "tables/latency.tex", "\n".join(f"{n} & {fmt(j[k]['median_ms'])} & {fmt(j[k]['p95_ms'])} \\\\" for n, k in rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for fn in (table_heldout, ranking, obfuscation, windows, calibrated, latency, pids_default, windows_baseline, final_tricks):
        fn(out)


if __name__ == "__main__":
    main()
