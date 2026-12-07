"""Synthetic-data tests. They need no trained models and no CIFAR-10 download.

    python -m pytest tests -q
"""
import json
import numpy as np
import pytest

from src.attacks.loss import loss_score, true_class_loss
from src.logit_store import N_TOTAL, load_audited_indices, load_model
from src.metrics import auc_from_curve, bootstrap_ci, evaluate, roc_curve, tpr_at_fpr
from src import run_loss_baseline


def brute_auc(s, y):
    pos, neg = s[y], s[~y]
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def test_auc_matches_bruteforce_with_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, size=300).astype(float)  # many ties
    y = rng.random(300) < 0.4
    fpr, tpr = roc_curve(s, y)
    assert abs(auc_from_curve(fpr, tpr) - brute_auc(s, y)) < 1e-12


def test_perfect_and_random():
    y = np.r_[np.ones(100, bool), np.zeros(100, bool)]
    assert evaluate(np.r_[np.ones(100), np.zeros(100)], y)["auc"] == 1.0
    rng = np.random.default_rng(1)
    r = evaluate(rng.normal(size=20000), rng.random(20000) < 0.5)
    assert abs(r["auc"] - 0.5) < 0.02


def test_tpr_at_fpr_simple():
    # 4 members scored 10,9,8,1 ; 4 non-members scored 7,6,5,4
    s = np.array([10, 9, 8, 1, 7, 6, 5, 4], float)
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    fpr, tpr = roc_curve(s, y)
    assert tpr_at_fpr(fpr, tpr, 0.0) == 0.75   # three members before any non-member
    assert tpr_at_fpr(fpr, tpr, 0.25) == 0.75  # first non-member (7) adds FPR 0.25, no new member
    assert tpr_at_fpr(fpr, tpr, 1.0) == 1.0


def test_rejects_nan_and_single_class():
    with pytest.raises(ValueError):
        evaluate(np.array([1.0, np.nan]), np.array([True, False]))
    with pytest.raises(ValueError):
        evaluate(np.array([1.0, 2.0]), np.array([True, True]))


def test_loss_matches_naive():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(50, 10)) * 3
    y = rng.integers(0, 10, size=50)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    assert np.allclose(true_class_loss(z, y), -np.log(p[np.arange(50), y]))
    assert np.allclose(loss_score(z, y), -true_class_loss(z, y))


def test_loss_stable_for_huge_logits():
    z = np.zeros((1, 10), np.float32)
    z[0, 3] = 500.0
    assert np.isfinite(true_class_loss(z, np.array([3]))).all()
    assert true_class_loss(z, np.array([3]))[0] >= 0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(3)
    y = rng.random(2000) < 0.5
    s = rng.normal(size=2000) + 0.5 * y
    pt = evaluate(s, y)
    ci = bootstrap_ci(s, y, n_boot=200, seed=0)
    assert ci["auc"][0] <= pt["auc"] <= ci["auc"][1]


def _write_model(path, logits, mask, meta):
    np.savez(path, logits=logits.astype(np.float32), train_mask=mask, meta=np.array(json.dumps(meta)))


@pytest.fixture
def fake_run(tmp_path):
    rng = np.random.default_rng(4)
    labels = rng.integers(0, 10, size=N_TOTAL)
    P = np.sort(rng.choice(N_TOTAL, 20000, replace=False))
    np.savez(tmp_path / "splits.npz", P=P, R=np.setdiff1d(np.arange(N_TOTAL), P)[:30000],
             target_members=np.stack([rng.choice(P, 10000, replace=False) for _ in range(3)]))
    np.save(tmp_path / "labels.npy", labels)
    (tmp_path / "targets").mkdir()
    for setting, boost, signal in [("nodp", 12.0, 8.0), ("eps1", 4.0, 0.0)]:
        for i in range(2):
            members = rng.choice(P, 10000, replace=False)
            mask = np.zeros(N_TOTAL, bool)
            mask[members] = True
            logits = rng.normal(size=(N_TOTAL, 10)) * 1.0
            logits[np.arange(N_TOTAL), labels] += boost * 0.25            # generic accuracy
            logits[np.arange(N_TOTAL)[mask], labels[mask]] += signal      # memorization of members
            _write_model(tmp_path / "targets" / f"{setting}_split{i}.npz", logits, mask, {"setting": setting})
    return tmp_path


def test_splits_autodetect_and_meta(fake_run):
    P = load_audited_indices(fake_run / "splits.npz")
    assert len(P) == 20000
    _, mask, meta = load_model(fake_run / "targets" / "nodp_split0.npz")
    assert meta == {"setting": "nodp"} and mask.sum() == 10000


def test_end_to_end(fake_run, capsys):
    run_loss_baseline.main(["--out-dir", str(fake_run), "--splits", str(fake_run / "splits.npz"),
                            "--labels-npy", str(fake_run / "labels.npy"),
                            "--results-dir", str(fake_run / "results"), "--n-boot", "20"])
    import csv
    rows = list(csv.DictReader(open(fake_run / "results" / "loss_baseline.csv")))
    by = {}
    for r in rows:
        by.setdefault(r["setting"], []).append(float(r["auc"]))
    assert len(rows) == 4
    assert min(by["nodp"]) > 0.9          # strong planted signal is found
    assert all(abs(a - 0.5) < 0.03 for a in by["eps1"])  # no planted signal -> chance


def test_misaligned_labels_are_caught(fake_run):
    bad = np.random.default_rng(9).integers(0, 10, size=N_TOTAL)
    np.save(fake_run / "bad_labels.npy", bad)
    with pytest.raises(RuntimeError):
        run_loss_baseline.main(["--out-dir", str(fake_run), "--splits", str(fake_run / "splits.npz"),
                                "--labels-npy", str(fake_run / "bad_labels.npy"),
                                "--results-dir", str(fake_run / "results"), "--n-boot", "5"])
