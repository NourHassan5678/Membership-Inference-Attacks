"""Offline RMIA (Zarifzadeh, Liu, Shokri, ICML 2024).

For an audited record x, a target model theta, k reference models that never
trained on x (OUT models) and a population Z of records that no model trained on:

    Ratio_x = Pr(x|theta) / Pr(x)          Pr(x) = 1/2 * ((1 + a) * Pr_OUT(x) + (1 - a))
    Ratio_z = Pr(z|theta) / Pr(z)          (same transform for z, see below)
    score(x) = fraction of z in Z with  Ratio_x / Ratio_z > gamma

Higher score = more likely member. Pr(. | theta) is the softmax probability of
the true label; Pr_OUT is its average over the reference models.

Where the paper and the official code differ, and what we do
------------------------------------------------------------
* Pr(z): the paper's Algorithm 1 (line 17) uses the plain reference mean for Pr(z),
  while page 3 says "the same computation process applies to Pr(z)" and the official
  code applies the (1 + a)/2 * mean + (1 - a)/2 transform to z as well. We follow the
  official code (`transform_z=True`); `transform_z=False` gives Algorithm 1 literally.
* Averaging over references: Algorithm 1 uses the plain mean; the official configs use
  a trimmed mean with proportiontocut=0.2 (scipy `trim_mean`). For k <= 4 the two are
  identical (nothing is cut); they differ only from k = 5 on, so among k in {1, 2, 4, 8}
  only k = 8 is affected. Default `trim=0.2` (official); `trim=0.0` is the plain mean.
* Confidence function: the paper uses SM-Taylor-Softmax with temperature 2 for CIFAR;
  its Table 6 shows plain softmax is comparable. We use plain softmax, temperature 1.
* Queries: one query per image (no augmentation), because the saved logits hold one
  query per image.
"""
import numpy as np

from src.attacks.loss import true_class_loss

TINY = 1e-300  # numerical guard against division by exactly zero


def true_class_prob(logits, labels, temperature=1.0):
    """Softmax probability of the true label, float64, numerically stable."""
    return np.exp(-true_class_loss(np.asarray(logits, dtype=np.float64) / temperature, labels))


def trimmed_mean(x, proportion=0.2):
    """Mean over axis 0 after dropping int(proportion * k) smallest and largest values.

    Same rule as scipy.stats.trim_mean. proportion=0 is the plain mean.
    """
    x = np.asarray(x, dtype=np.float64)
    k = x.shape[0]
    cut = int(proportion * k)
    if cut == 0:
        return x.mean(axis=0)
    if cut >= k - cut:
        raise ValueError("proportion too large for the number of reference models")
    return np.sort(x, axis=0)[cut:k - cut].mean(axis=0)


def population_prob(p_out, a):
    """Pr(.) = 1/2 * ((1 + a) * Pr_OUT + (1 - a))   (paper eq. 10)."""
    return 0.5 * ((1.0 + a) * p_out + (1.0 - a))


def rmia_scores(p_target_x, p_refs_x, p_target_z, p_refs_z, a, gamma=2.0, trim=0.2, transform_z=True):
    """RMIA score of every audited record.

    p_target_x: [n]    target probability of the true label on the audited records
    p_refs_x:   [k, n] the k reference models' probabilities on the same records
    p_target_z: [m]    target probability on the population records
    p_refs_z:   [k, m] reference probabilities on the population records
    Returns a float array [n] with values in {0, 1/m, ..., 1}.
    """
    p_refs_x = np.atleast_2d(p_refs_x)
    p_refs_z = np.atleast_2d(p_refs_z)
    out_x = trimmed_mean(p_refs_x, trim)
    out_z = trimmed_mean(p_refs_z, trim)

    den_x = np.maximum(population_prob(out_x, a), TINY)
    den_z = np.maximum(population_prob(out_z, a) if transform_z else out_z, TINY)
    ratio_x = np.asarray(p_target_x, dtype=np.float64) / den_x
    ratio_z = np.asarray(p_target_z, dtype=np.float64) / den_z

    # Ratio_x / Ratio_z > gamma  <=>  Ratio_z < Ratio_x / gamma   (Ratio_z >= 0).
    # Sorting Ratio_z once turns "fraction of z that pass" into a binary search per x:
    # 'left' counts the entries of sorted_z that are strictly smaller than the threshold.
    sorted_z = np.sort(ratio_z)
    return np.searchsorted(sorted_z, ratio_x / gamma, side="left") / len(sorted_z)


def tune_a(pair_inputs, a_grid, metric, gamma=2.0, trim=0.2, transform_z=True):
    """Pick `a` by simulated attacks among reference models (paper, appendix B.2.2).

    pair_inputs: iterable of dicts with keys p_target_x, p_refs_x, p_target_z, p_refs_z,
                 labels (bool membership of the pseudo-target on the audited records).
    metric: callable (scores, labels) -> float, higher is better (we use AUC).
    Uses reference models only: no real target model and no audited record of P is touched.
    Returns (best_a, {a: mean metric over the pairs}).
    """
    pair_inputs = list(pair_inputs)
    table = {}
    for a in a_grid:
        vals = [metric(rmia_scores(d["p_target_x"], d["p_refs_x"], d["p_target_z"], d["p_refs_z"],
                                   a, gamma, trim, transform_z), d["labels"]) for d in pair_inputs]
        table[float(a)] = float(np.mean(vals))
    best_a = max(table, key=table.get)
    return best_a, table
