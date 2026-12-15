#!/usr/bin/env python3
"""Single, dependency-light implementation of every metric the paper reports, so that scripts do not each carry their own.

Conventions (fixed, tested): label 1 = injection (positive class), label 0 = benign. A score is the model's probability of the
positive class; a text is flagged when score > threshold (strictly greater). Standard deviations over models are SAMPLE standard
deviations (ddof = 1); a single run has standard deviation 0.0.
"""
import numpy as np


def sample_std(x):
    x = np.asarray(list(x), float)
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def mean_sd(x):
    x = np.asarray(list(x), float)
    return float(np.mean(x)), sample_std(x)


def flags(scores, threshold):
    """Strict inequality: a score exactly at the threshold is NOT flagged."""
    return np.asarray(scores, float) > threshold


def confusion(y, flag):
    y, flag = np.asarray(y).astype(bool), np.asarray(flag).astype(bool)
    return {"tp": int((y & flag).sum()), "fp": int((~y & flag).sum()), "tn": int((~y & ~flag).sum()), "fn": int((y & ~flag).sum())}


def _div(a, b):
    return float(a / b) if b else float("nan")


def classification_report(y, flag):
    c = confusion(y, flag)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    return {**c, "accuracy": _div(tp + tn, tp + fp + tn + fn), "precision": prec, "recall": rec, "tpr": rec,
            "fpr": _div(fp, fp + tn), "specificity": _div(tn, tn + fp),
            "f1": _div(2 * prec * rec, prec + rec) if prec == prec and rec == rec else float("nan")}


def auc_roc(y, score):
    """P(score of a random injection > score of a random benign text), ties counted half (Mann-Whitney U)."""
    y, s = np.asarray(y).astype(bool), np.asarray(score, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):                      # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[np.argsort(order)][: len(pos)]
    return float((r_pos.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_pr(y, score):
    """Average precision (area under the precision-recall step curve), the definition used by scikit-learn."""
    y, s = np.asarray(y).astype(bool), np.asarray(score, float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    last = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]   # one point per distinct score
    tp, fp = tp[last], fp[last]
    precision, recall = tp / (tp + fp), tp / y.sum()
    prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev) * precision))


def tpr_at_fpr(y, score, fpr=0.05):
    y, s = np.asarray(y).astype(bool), np.asarray(score, float)
    thr = np.quantile(s[~y], 1 - fpr)
    return float(np.mean(s[y] > thr))


def polarity_report(y, score):
    """Guard against an inverted score or label: AUC well below 0.5 on a set where the model works elsewhere is reported, not hidden."""
    a = auc_roc(y, score)
    return {"auc": a, "inverted": bool(a == a and a < 0.5)}


def paired_obfuscation(det_plain, det_t, fpr_t):
    """det/fpr are measured on the SAME injection set and the SAME benign set, with and without the perturbation.
    Returns detection, benign flagged, balanced accuracy 0.5(det+1-fpr) and detection retention det_t/det_plain."""
    return {"det": det_t, "fpr": fpr_t, "bacc": 0.5 * (det_t + 1 - fpr_t),
            "retention": _div(det_t, det_plain)}


def bootstrap_ci(stat, y, score, b=1000, seed=0, alpha=0.05):
    """Percentile bootstrap over test rows (resampling injections and benign texts separately). Measures test-sample uncertainty,
    not training-run variability."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y).astype(bool), np.asarray(score, float)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    vals = []
    for _ in range(b):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(stat(y[i], s[i]))
    return float(stat(y, s)), tuple(np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]).tolist())


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate), returned in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()
