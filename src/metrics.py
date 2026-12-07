"""Attack metrics: ROC curve, AUC, TPR at a fixed low FPR, and a bootstrap.

Convention: a HIGHER score means "more likely a member". `labels` is a boolean
array, True = member. Only NumPy is needed.
"""
import numpy as np

DEFAULT_FPRS = (0.01, 0.001)


def _check(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    if scores.ndim != 1 or scores.shape != labels.shape:
        raise ValueError(f"scores {scores.shape} and labels {labels.shape} must be 1-D and equal length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores contain NaN or inf")
    if labels.sum() == 0 or (~labels).sum() == 0:
        raise ValueError("need at least one member and one non-member")
    return scores, labels


def roc_curve(scores, labels):
    """Return (fpr, tpr), both starting at 0 and ending at 1.

    One point per distinct score value, so tied scores are handled correctly
    (all records with the same score are accepted or rejected together).
    """
    scores, labels = _check(scores, labels)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    tps = np.cumsum(y)
    fps = np.cumsum(~y)
    last_of_group = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tpr = np.r_[0.0, tps[last_of_group] / y.sum()]
    fpr = np.r_[0.0, fps[last_of_group] / (~y).sum()]
    return fpr, tpr


def auc_from_curve(fpr, tpr):
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def tpr_at_fpr(fpr, tpr, alpha):
    """Largest TPR among ROC points whose FPR is <= alpha (no interpolation)."""
    idx = np.searchsorted(fpr, alpha, side="right") - 1
    return float(tpr[idx])


def evaluate(scores, labels, fprs=DEFAULT_FPRS):
    """Dict with `auc` and `tpr@<fpr>` entries, e.g. 'tpr@0.01', 'tpr@0.001'."""
    fpr, tpr = roc_curve(scores, labels)
    out = {"auc": auc_from_curve(fpr, tpr)}
    for a in fprs:
        out[f"tpr@{a:g}"] = tpr_at_fpr(fpr, tpr, a)
    return out


def bootstrap_ci(scores, labels, n_boot=1000, seed=0, fprs=DEFAULT_FPRS, level=0.95):
    """Percentile bootstrap CI, resampling RECORDS with replacement.

    This captures record-level sampling noise for ONE target model only. It does
    not capture variation across targets, splits or reference subsets; report
    that separately.
    """
    scores, labels = _check(scores, labels)
    rng = np.random.default_rng(seed)
    n = len(scores)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if labels[idx].all() or (~labels[idx]).all():
            continue  # practically impossible at our sizes
        draws.append(evaluate(scores[idx], labels[idx], fprs))
    lo_q, hi_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: (float(np.percentile([d[k] for d in draws], lo_q)),
                float(np.percentile([d[k] for d in draws], hi_q)))
            for k in draws[0]}
