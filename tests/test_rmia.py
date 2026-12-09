"""Synthetic-data tests for offline RMIA. No trained models or CIFAR-10 download needed.

    python -m pytest tests -q
"""
import csv
import json

import numpy as np
import pytest

from src import run_rmia
from src.attacks.loss import loss_score
from src.attacks.rmia import (population_prob, rmia_scores, true_class_prob, trimmed_mean, tune_a)
from src.logit_store import N_TOTAL, load_splits
from src.metrics import evaluate


def brute_force_scores(p_t_x, p_refs_x, p_t_z, p_refs_z, a, gamma, trim, transform_z):
    """Literal outer-product version (same structure as the official code)."""
    mx = trimmed_mean(p_refs_x, trim)
    mz = trimmed_mean(p_refs_z, trim)
    px = 0.5 * ((1 + a) * mx + (1 - a))
    pz = 0.5 * ((1 + a) * mz + (1 - a)) if transform_z else mz
    ratio_x = p_t_x / px
    ratio_z_rev = 1.0 / np.maximum(p_t_z / pz, 1e-300)
    score = np.outer(ratio_x, ratio_z_rev)
    return (score > gamma).mean(axis=1)


@pytest.mark.parametrize("a", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("trim", [0.0, 0.2])
@pytest.mark.parametrize("transform_z", [True, False])
def test_fast_scores_match_outer_product(a, trim, transform_z):
    rng = np.random.default_rng(0)
    n, m, k = 60, 80, 8
    p_t_x, p_t_z = rng.random(n), rng.random(m)
    p_r_x, p_r_z = rng.random((k, n)), rng.random((k, m))
    fast = rmia_scores(p_t_x, p_r_x, p_t_z, p_r_z, a, 2.0, trim, transform_z)
    slow = brute_force_scores(p_t_x, p_r_x, p_t_z, p_r_z, a, 2.0, trim, transform_z)
    assert np.allclose(fast, slow)


def _official_scores(target_x, ref_x, target_z, ref_z, offline_a, gamma, proptocut):
    """Lines copied from the official implementation (single-query offline branch of
    aggregate_signals in research/2024_rmia/main.py, ml_privacy_meter commit d327341)."""
    from scipy.stats import trim_mean
    mean_x = trim_mean(ref_x, proportiontocut=proptocut, axis=0)
    mean_z = trim_mean(ref_z, proportiontocut=proptocut, axis=0)
    prob_ratio_x = (target_x.ravel() / ((1+offline_a)/2 * mean_x + (1-offline_a) /2))
    prob_ratio_z_rev = 1 / (target_z.ravel() / ((1+offline_a)/2 * mean_z + (1-offline_a) /2))
    final_scores = np.outer(prob_ratio_x, prob_ratio_z_rev)
    return ((final_scores > gamma) * 1.0).mean(1)


@pytest.mark.parametrize("k", [1, 2, 4, 8])
@pytest.mark.parametrize("a", [0.0, 0.3, 0.9, 1.0])
def test_matches_official_implementation(k, a):
    pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(k * 100 + int(a * 10))

    def probs(size):  # members near 1, many tiny values, some in between
        u = rng.random(size)
        return np.where(u < 0.3, 1 - 10 ** rng.uniform(-8, -1, size),
                        np.where(u < 0.5, 10 ** rng.uniform(-12, -2, size), rng.random(size)))

    tx, tz, rx, rz = probs(1500), probs(2000), probs((k, 1500)), probs((k, 2000))
    mine = rmia_scores(tx, rx, tz, rz, a, 2.0, 0.2, transform_z=True)
    assert np.array_equal(mine, _official_scores(tx, rx, tz, rz, a, 2.0, 0.2))


def test_strict_inequality_at_gamma():
    # Ratio_x = 2, Ratio_z = 1 -> ratio of ratios equals gamma = 2 exactly: not counted ('>')
    s = rmia_scores(np.array([1.0]), np.array([[0.5]]), np.array([0.5]), np.array([[0.5]]),
                    a=1.0, gamma=2.0, trim=0.0)
    assert s[0] == 0.0
    s = rmia_scores(np.array([1.0]), np.array([[0.5]]), np.array([0.5]), np.array([[0.5]]),
                    a=1.0, gamma=1.99, trim=0.0)
    assert s[0] == 1.0


def test_scores_are_fractions_in_unit_interval():
    rng = np.random.default_rng(1)
    s = rmia_scores(rng.random(500), rng.random((4, 500)), rng.random(200), rng.random((4, 200)), 0.3)
    assert s.min() >= 0 and s.max() <= 1
    assert np.allclose(s * 200, np.round(s * 200))


def test_trimmed_mean_rules():
    x = np.arange(8, dtype=float)[:, None] * np.ones((1, 3))
    assert np.allclose(trimmed_mean(x[:4], 0.2), x[:4].mean(0))      # k=4: nothing cut
    assert np.allclose(trimmed_mean(x, 0.2), np.arange(1, 7).mean())  # k=8: one cut each side
    assert np.allclose(trimmed_mean(x, 0.0), x.mean(0))
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(2)
    y = rng.random((8, 50))
    assert np.allclose(trimmed_mean(y, 0.2), scipy_stats.trim_mean(y, 0.2, axis=0))


def test_population_prob_formula():
    p = np.array([0.0, 0.5, 1.0])
    assert np.allclose(population_prob(p, 0.3), 0.5 * (1.3 * p + 0.7))
    assert np.allclose(population_prob(p, 1.0), p)          # a=1: Pr(x) = Pr_OUT
    assert np.allclose(population_prob(p, 0.0), (p + 1) / 2)  # a=0: (Pr_OUT + 1) / 2


def test_true_class_prob_matches_softmax():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(40, 10)) * 3
    y = rng.integers(0, 10, 40)
    p = np.exp(z / 2) / np.exp(z / 2).sum(1, keepdims=True)
    assert np.allclose(true_class_prob(z, y, temperature=2.0), p[np.arange(40), y])


# ------------------------------------------------------------------ synthetic world

SETTINGS = {  # name: (base accuracy boost, membership signal, hardness scale)
    "eps8": (1.5, 1.0, 2.0),   # moderate member signal, strong per-record hardness
    "eps1": (1.0, 0.0, 2.0),   # no membership signal
}


def _logits(rng, labels, hardness, mask, base, signal, hard_scale):
    z = rng.normal(size=(N_TOTAL, 10))
    z[np.arange(N_TOTAL), labels] += base - hard_scale * hardness + signal * mask
    return z.astype(np.float32)


def _save(path, logits, mask, meta):
    np.savez(path, logits=logits, train_mask=mask, meta=np.array(json.dumps(meta)))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("rmia_world")
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 10, N_TOTAL)
    hardness = rng.normal(size=N_TOTAL)
    perm = rng.permutation(N_TOTAL)
    P, R = np.sort(perm[:20000]), np.sort(perm[20000:50000])
    np.savez(d / "splits.npz", P=P, R=R, target_members=np.stack([rng.choice(P, 10000, replace=False) for _ in range(2)]))
    np.save(d / "labels.npy", labels)
    (d / "targets").mkdir()
    (d / "references").mkdir()
    ref_subsets = [rng.choice(R, 10000, replace=False) for _ in range(8)]
    for name, (base, signal, hs) in SETTINGS.items():
        for i in range(2):
            mask = np.zeros(N_TOTAL, bool)
            mask[rng.choice(P, 10000, replace=False)] = True
            _save(d / "targets" / f"{name}_split{i}.npz", _logits(rng, labels, hardness, mask, base, signal, hs), mask, {})
        for j in range(8):
            mask = np.zeros(N_TOTAL, bool)
            mask[ref_subsets[j]] = True
            _save(d / "references" / f"{name}_ref{j}.npz", _logits(rng, labels, hardness, mask, base, signal, hs), mask, {})
    return d


def _args(world, tmp, *extra):
    return ["--out-dir", str(world), "--splits", str(world / "splits.npz"), "--labels-npy", str(world / "labels.npy"),
            "--results-dir", str(tmp), *extra]


def test_load_splits_derives_z(world):
    P, R, Z = load_splits(world / "splits.npz")
    assert (len(P), len(R), len(Z)) == (20000, 30000, 10000)
    assert len(np.intersect1d(P, Z)) == 0 and len(np.intersect1d(R, Z)) == 0


def test_rmia_beats_loss_when_records_differ_in_hardness(world):
    """Reference models capture per-record hardness; RMIA calibrates with it, the loss attack cannot."""
    labels = np.load(world / "labels.npy")
    P, R, Z = load_splits(world / "splits.npz")
    t = np.load(world / "targets" / "eps8_split0.npz")
    y = t["train_mask"][P]
    p_t = true_class_prob(t["logits"], labels)
    refs = np.stack([true_class_prob(np.load(world / "references" / f"eps8_ref{j}.npz")["logits"], labels) for j in range(4)])
    s = rmia_scores(p_t[P], refs[:, P], p_t[Z], refs[:, Z], a=0.3)
    auc_rmia = evaluate(s, y)["auc"]
    auc_loss = evaluate(loss_score(t["logits"][P], labels[P]), y)["auc"]
    assert auc_rmia > auc_loss + 0.02, (auc_rmia, auc_loss)


def test_no_signal_gives_chance(world):
    labels = np.load(world / "labels.npy")
    P, R, Z = load_splits(world / "splits.npz")
    t = np.load(world / "targets" / "eps1_split0.npz")
    p_t = true_class_prob(t["logits"], labels)
    refs = np.stack([true_class_prob(np.load(world / "references" / f"eps1_ref{j}.npz")["logits"], labels) for j in range(4)])
    s = rmia_scores(p_t[P], refs[:, P], p_t[Z], refs[:, Z], a=0.3)
    assert abs(evaluate(s, t["train_mask"][P])["auc"] - 0.5) < 0.03


def test_tune_a_returns_grid_argmax():
    rng = np.random.default_rng(5)
    labels = rng.random(300) < 0.5
    pairs = [{"p_target_x": rng.random(300), "p_refs_x": rng.random((1, 300)),
              "p_target_z": rng.random(100), "p_refs_z": rng.random((1, 100)), "labels": labels}]
    best, table = tune_a(pairs, [0.0, 0.5, 1.0], lambda s, y: evaluate(s, y)["auc"])
    assert set(table) == {0.0, 0.5, 1.0}
    assert table[best] == max(table.values())


def test_draw_subsets_paired_and_sized():
    assert len(run_rmia.draw_subsets(8, 8, 5, seed=0)) == 1
    for k in (1, 2, 4):
        subs = run_rmia.draw_subsets(8, k, 5, seed=0)
        assert len(subs) == 5 and all(len(s) == k and len(set(s)) == k for s in subs)
        assert subs == run_rmia.draw_subsets(8, k, 5, seed=0)  # deterministic
    assert len(run_rmia.draw_subsets(4, 2, 10, seed=0)) == 6   # fewer combinations than draws: all of them


def test_runner_end_to_end(world, tmp_path):
    run_rmia.main(_args(world, tmp_path, "--ks", "1", "2", "8", "--draws", "2", "--a-step", "0.5"))
    rows = list(csv.DictReader(open(tmp_path / "rmia_runs.csv")))
    assert len(rows) == 4 * 2 * (2 + 2 + 1)  # 4 targets x 2 reference settings x (k=1:2, k=2:2, k=8:1)
    summ = list(csv.DictReader(open(tmp_path / "rmia_summary.csv")))
    auc = {(r["target_setting"], r["ref_setting"], r["k"]): float(r["auc_mean"]) for r in summ}
    assert auc[("eps8", "eps8", "8")] > 0.6          # planted signal found with matched references
    assert abs(auc[("eps1", "eps1", "8")] - 0.5) < 0.03  # no planted signal -> chance
    assert (tmp_path / "rmia_tuned_a.csv").exists()


def test_runner_fixed_a_skips_tuning(world, tmp_path):
    run_rmia.main(_args(world, tmp_path, "--target-settings", "eps8", "--ref-settings", "eps8",
                        "--ks", "2", "--draws", "1", "--a", "0.3"))
    assert not (tmp_path / "rmia_tuned_a.csv").exists()
    rows = list(csv.DictReader(open(tmp_path / "rmia_runs.csv")))
    assert len(rows) == 2 and all(float(r["a"]) == 0.3 for r in rows)
