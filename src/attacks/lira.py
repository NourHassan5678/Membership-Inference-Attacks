"""Offline LiRA (Carlini et al., IEEE S&P 2022).

For an audited record x with true label y, the signal is the logit-scaled confidence

    phi(x; theta) = log( p / (1 - p) ),   p = softmax(theta(x))[y]
                  = logit_y - logsumexp(other logits)       (numerically stable form)

Offline attack: only OUT reference models (never trained on x) are used. A Gaussian
N(mu_out(x), sigma^2) is fitted to their phi values on x, and the target's phi is compared
with it. Higher score = more likely member.

Two tests are provided
----------------------
* ``one_sided`` (default): score = z = (phi_target - mu_out) / sigma. Its ranking is that of
  the one-sided tail probability  1 - Pr[Z > phi_target],  Z ~ N(mu_out, sigma^2)  (= Phi(z)),
  which is how the offline test is described in the LiRA paper. We rank by z itself because
  Phi(z) rounds to exactly 1.0 for large z and would create artificial ties at the top of the
  ranking, which is exactly where low-FPR metrics are read.
* ``two_sided``: score = -log N(phi_target | mu_out, sigma^2), which is what the official
  code does (research/mi_lira_2021/plot.py, `generate_ours_offline`, then `roc_curve(x, -score)`).
  This rewards any large deviation from the OUT prediction, also an unusually LOW confidence,
  so it behaves differently from the one-sided test.

Other choices (all follow the official code unless stated)
-----------------------------------------------------------
* mu_out is the MEDIAN over the reference models (``center="median"``); ``"mean"`` is offered.
  For k = 1 and k = 2 the two are identical.
* ``variance="global"`` (default): one sigma for all records, np.std over every reference value
  (as the official `fix_variance=True`; it includes the spread between records). With a single
  global sigma the ranking of both tests does not depend on sigma at all, so this choice cannot
  change AUC or TPR. ``variance="per_record"``: sigma estimated per record from the k reference
  values (np.std, ddof = 0 as in the official code); needs k >= 2 and is noisy for small k.
* One query per image (no augmentations), temperature 1.
"""
import numpy as np

HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)
EPS = 1e-30  # same additive guard on sigma as the official code


def logit_scaled_confidence(logits, labels, temperature=1.0):
    """phi = log(p / (1 - p)) of the true-label softmax probability, float64, no saturation."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    labels = np.asarray(labels, dtype=np.int64)
    idx = np.arange(len(z))
    true = z[idx, labels]
    others = z.copy()
    others[idx, labels] = -np.inf
    m = others.max(axis=1)
    return true - (m + np.log(np.exp(others - m[:, None]).sum(axis=1)))


def lira_offline_scores(phi_target, phi_refs, test="one_sided", variance="global", center="median"):
    """Offline LiRA score of every audited record.

    phi_target: [n]     target model's phi on the audited records
    phi_refs:   [k, n]  the k reference models' phi on the same records (all OUT)
    """
    phi_target = np.asarray(phi_target, dtype=np.float64)
    phi_refs = np.atleast_2d(np.asarray(phi_refs, dtype=np.float64))
    k = phi_refs.shape[0]

    if center == "median":
        mu = np.median(phi_refs, axis=0)
    elif center == "mean":
        mu = phi_refs.mean(axis=0)
    else:
        raise ValueError(f"unknown center {center!r}")

    if variance == "global":
        sigma = np.std(phi_refs)
    elif variance == "per_record":
        if k < 2:
            raise ValueError("per-record variance needs at least 2 reference models")
        sigma = np.std(phi_refs, axis=0)
    else:
        raise ValueError(f"unknown variance mode {variance!r}")

    z = (phi_target - mu) / (sigma + EPS)
    if test == "one_sided":
        return z
    if test == "two_sided":
        return HALF_LOG_2PI + np.log(sigma + EPS) + 0.5 * z ** 2
    raise ValueError(f"unknown test {test!r}")
