"""Loss-threshold baseline (Yeom et al.): score = negative cross-entropy loss of the true label.

Members tend to have lower loss than non-members, so a higher score (lower loss)
means "more likely a member". There is no threshold to pick here: the metrics
sweep over all thresholds.
"""
import numpy as np


def true_class_loss(logits, labels):
    """Cross-entropy of the true label, float64, numerically stable. Shape [n]."""
    z = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    z = z - z.max(axis=1, keepdims=True)
    log_sum_exp = np.log(np.exp(z).sum(axis=1))
    return log_sum_exp - z[np.arange(len(z)), labels]


def loss_score(logits, labels):
    """Membership score (higher = more likely member)."""
    return -true_class_loss(logits, labels)
