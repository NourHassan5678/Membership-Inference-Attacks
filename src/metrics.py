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


# ---------------------------------------------------------------------------
# Paired bootstrap
#
# One resample of the audited records is a vector of counts (how often each record
# was drawn). The SAME count matrix is used for every attack, setting and target, so
# the difference between two of them is computed on identical records in every draw.
# ---------------------------------------------------------------------------

def bootstrap_weights(n, n_boot, seed=0):
    """[1 + n_boot, n] record counts. Row 0 is all ones (the original sample)."""
    rng = np.random.default_rng(seed)
    w = np.ones((1 + n_boot, n), dtype=np.uint8)
    for b in range(1, 1 + n_boot):
        w[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return w


def weighted_metrics(scores, labels, weights, fprs=DEFAULT_FPRS, batch=50):
    """AUC and TPR at each FPR for every row of `weights`.

    Returns [len(weights), 1 + len(fprs)], columns: auc, then TPR in the order of `fprs`.
    A row of weights gives the same values as `evaluate` on the records repeated that
    many times.
    """
    scores, labels = _check(scores, labels)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last record of each tied group
    out = np.empty((len(weights), 1 + len(fprs)))
    for start in range(0, len(weights), batch):
        w = np.take(weights[start:start + batch], order, axis=1)
        total = np.cumsum(w, axis=1, dtype=np.int32)[:, last]
        tps = np.cumsum(w * y, axis=1, dtype=np.int32)[:, last]
        fps = total - tps
        zero = np.zeros((len(w), 1))
        tpr = np.hstack([zero, tps / tps[:, -1:]])
        fpr = np.hstack([zero, fps / fps[:, -1:]])
        stop = start + len(w)
        out[start:stop, 0] = np.sum(np.diff(fpr, axis=1) * (tpr[:, 1:] + tpr[:, :-1]), axis=1) / 2.0
        for j, alpha in enumerate(fprs):
            idx = (fpr <= alpha).sum(axis=1) - 1
            out[start:stop, 1 + j] = tpr[np.arange(len(w)), idx]
    return out


def percentile_interval(draws, level=0.95):
    """(lo, hi) percentile interval over the first axis of `draws`."""
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    lo, hi = np.percentile(draws, q, axis=0)
    return lo, hi