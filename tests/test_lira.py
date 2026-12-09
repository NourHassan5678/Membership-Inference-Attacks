"""Synthetic-data tests for offline LiRA. No trained models or CIFAR-10 download needed.

    python -m pytest tests -q
"""
import csv
import json

import numpy as np
import pytest

from src import run_lira, run_rmia
from src.attacks.lira import lira_offline_scores, logit_scaled_confidence
from src.attacks.loss import loss_score
from src.logit_store import N_TOTAL, load_audited_indices
from src.metrics import evaluate


# ------------------------------------------------------------------ the signal

def test_phi_matches_naive_log_odds():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 10)) * 3
    y = rng.integers(0, 10, 200)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    p = p[np.arange(200), y]
    assert np.allclose(logit_scaled_confidence(z, y), np.log(p / (1 - p)))


def test_phi_matches_official_probability_pipeline():
    """Official score.py: log(y_true + 1e-45) - log(y_wrong + 1e-45) on float64 softmax outputs."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(300, 10)) * 4
    y = rng.integers(0, 10, 300)
    zz = z - z.max(axis=1, keepdims=True)
    pr = np.exp(zz) / np.exp(zz).sum(axis=1, keepdims=True)
    y_true = pr[np.arange(300), y]
    pr[np.arange(300), y] = 0
    y_wrong = pr.sum(axis=1)
    official = np.log(y_true + 1e-45) - np.log(y_wrong + 1e-45)
    assert np.allclose(logit_scaled_confidence(z, y), official, rtol=1e-9, atol=1e-9)


def test_phi_does_not_saturate_for_confident_predictions():
    z = np.zeros((1, 10))
    z[0, 3] = 60.0                       # softmax probability of class 3 rounds to exactly 1.0
    phi = logit_scaled_confidence(z, np.array([3]))
    assert np.isfinite(phi).all() and abs(phi[0] - (60.0 - np.log(9))) < 1e-9


# ------------------------------------------------------------------ the test statistic

def _official_offline(phi_target, phi_refs, fix_variance):
    """Lines copied from the official implementation (generate_ours_offline in
    research/mi_lira_2021/plot.py, tensorflow/privacy commit 8a12cc8), single query.
    The official sweep() ranks by -score."""
    import scipy.stats
    dat_out = np.asarray(phi_refs).T[:, :, None]     # [examples, OUT models, augmentations]
    mean_out = np.median(dat_out, 1)
    std_out = np.std(dat_out) if fix_variance else np.std(dat_out, 1)
    sc = np.asarray(phi_target)[:, None]
    score = scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)
    return -score.mean(1)


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_two_sided_global_matches_official(k):
    pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(10 + k)
    phi_t, phi_r = rng.normal(2, 4, 3000), rng.normal(1, 4, (k, 3000))
    assert np.allclose(lira_offline_scores(phi_t, phi_r, "two_sided", "global", "median"),
                       _official_offline(phi_t, phi_r, fix_variance=True))


@pytest.mark.parametrize("k", [2, 4, 8])
def test_two_sided_per_record_matches_official(k):
    pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(20 + k)
    phi_t, phi_r = rng.normal(2, 4, 3000), rng.normal(1, 4, (k, 3000))
    assert np.allclose(lira_offline_scores(phi_t, phi_r, "two_sided", "per_record", "median"),
                       _official_offline(phi_t, phi_r, fix_variance=False))


def test_one_sided_is_z_score_and_ranks_by_deviation_from_reference_median():
    rng = np.random.default_rng(3)
    phi_t, phi_r = rng.normal(0, 3, 500), rng.normal(0, 3, (4, 500))
    s = lira_offline_scores(phi_t, phi_r, "one_sided", "global", "median")
    d = phi_t - np.median(phi_r, axis=0)
    assert np.allclose(s, d / (np.std(phi_r) + 1e-30))
    # global sigma cannot change the ranking: same order as the plain difference
    assert np.array_equal(np.argsort(s, kind="stable"), np.argsort(d, kind="stable"))
    # two-sided with a global sigma ranks by |difference|
    s2 = lira_offline_scores(phi_t, phi_r, "two_sided", "global", "median")
    assert np.array_equal(np.argsort(s2, kind="stable"), np.argsort(np.abs(d), kind="stable"))


def test_one_sided_keeps_ranking_where_the_tail_probability_saturates():
    """Phi(z) is exactly 1.0 for z > ~8.3; z itself keeps the order (this is why we rank by z)."""
    scipy_stats = pytest.importorskip("scipy.stats")
    phi_r = np.zeros((1, 4))
    phi_r[0, :] = [0.0, 1.0, -1.0, 0.5]          # std ~ 0.7
    phi_t = np.array([30.0, 40.0, 50.0, 60.0])
    s = lira_offline_scores(phi_t, phi_r, "one_sided", "global")
    assert len(np.unique(scipy_stats.norm.cdf(s))) == 1  # saturated: all ties
    assert len(np.unique(s)) == 4 and np.all(np.diff(s[np.argsort(phi_t - np.median(phi_r, 0))]) > 0)


def test_center_median_equals_mean_for_k_1_and_2():
    rng = np.random.default_rng(4)
    for k in (1, 2):
        phi_t, phi_r = rng.normal(size=300), rng.normal(size=(k, 300))
        assert np.allclose(lira_offline_scores(phi_t, phi_r, center="median"),
                           lira_offline_scores(phi_t, phi_r, center="mean"))


def test_bad_options_raise():
    x = np.zeros(5)
    with pytest.raises(ValueError):
        lira_offline_scores(x, np.zeros((1, 5)), variance="per_record")   # needs k >= 2
    with pytest.raises(ValueError):
        lira_offline_scores(x, np.zeros((2, 5)), test="three_sided")
    with pytest.raises(ValueError):
        lira_offline_scores(x, np.zeros((2, 5)), variance="local")
    with pytest.raises(ValueError):
        lira_offline_scores(x, np.zeros((2, 5)), center="mode")


# ------------------------------------------------------------------ synthetic world + runner

SETTINGS = {  # name: (base accuracy boost, membership signal, hardness scale)
    "eps8": (1.5, 1.0, 2.0),   # moderate member signal, strong per-record hardness
    "eps1": (1.0, 0.0, 2.0),   # no membership signal
}


def _logits(rng, labels, hardness, mask, base, signal, hard_scale):
    z = rng.normal(size=(N_TOTAL, 10))
    z[np.arange(N_TOTAL), labels] += base - hard_scale * hardness + signal * mask
    return z.astype(np.float32)


def _save(path, logits, mask):
    np.savez(path, logits=logits, train_mask=mask, meta=np.array(json.dumps({})))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("lira_world")
    rng = np.random.default_rng(11)
    labels = rng.integers(0, 10, N_TOTAL)
    hardness = rng.normal(size=N_TOTAL)
    perm = rng.permutation(N_TOTAL)
    P, R = np.sort(perm[:20000]), np.sort(perm[20000:50000])
    np.savez(d / "splits.npz", P=P, R=R)
    np.save(d / "labels.npy", labels)
    (d / "targets").mkdir()
    (d / "references").mkdir()
    ref_subsets = [rng.choice(R, 10000, replace=False) for _ in range(8)]
    for name, (base, signal, hs) in SETTINGS.items():
        for i in range(2):
            mask = np.zeros(N_TOTAL, bool)
            mask[rng.choice(P, 10000, replace=False)] = True
            _save(d / "targets" / f"{name}_split{i}.npz", _logits(rng, labels, hardness, mask, base, signal, hs), mask)
        for j in range(8):
            mask = np.zeros(N_TOTAL, bool)
            mask[ref_subsets[j]] = True
            _save(d / "references" / f"{name}_ref{j}.npz", _logits(rng, labels, hardness, mask, base, signal, hs), mask)
    return d


def _args(world, tmp, *extra):
    return ["--out-dir", str(world), "--splits", str(world / "splits.npz"), "--labels-npy", str(world / "labels.npy"),
            "--results-dir", str(tmp), *extra]


def _phi(world, kind, name, P, labels, n=None):
    f = np.load(world / kind / name)
    return logit_scaled_confidence(f["logits"][P], labels[P]), f["train_mask"]


def test_lira_beats_loss_when_records_differ_in_hardness(world):
    labels = np.load(world / "labels.npy")
    P = load_audited_indices(world / "splits.npz")
    phi_t, mask = _phi(world, "targets", "eps8_split0.npz", P, labels)
    refs = np.stack([_phi(world, "references", f"eps8_ref{j}.npz", P, labels)[0] for j in range(4)])
    y = mask[P]
    auc_lira = evaluate(lira_offline_scores(phi_t, refs), y)["auc"]
    t = np.load(world / "targets" / "eps8_split0.npz")
    auc_loss = evaluate(loss_score(t["logits"][P], labels[P]), y)["auc"]
    assert auc_lira > auc_loss + 0.02, (auc_lira, auc_loss)


def test_no_signal_gives_chance(world):
    labels = np.load(world / "labels.npy")
    P = load_audited_indices(world / "splits.npz")
    phi_t, mask = _phi(world, "targets", "eps1_split0.npz", P, labels)
    refs = np.stack([_phi(world, "references", f"eps1_ref{j}.npz", P, labels)[0] for j in range(4)])
    assert abs(evaluate(lira_offline_scores(phi_t, refs), mask[P])["auc"] - 0.5) < 0.03


def test_runner_end_to_end(world, tmp_path):
    run_lira.main(_args(world, tmp_path, "--ks", "1", "2", "8", "--draws", "2"))
    rows = list(csv.DictReader(open(tmp_path / "lira_runs.csv")))
    assert len(rows) == 4 * 2 * (2 + 2 + 1)
    summ = list(csv.DictReader(open(tmp_path / "lira_summary.csv")))
    auc = {(r["target_setting"], r["ref_setting"], r["k"]): float(r["auc_mean"]) for r in summ}
    assert auc[("eps8", "eps8", "8")] > 0.6
    assert abs(auc[("eps1", "eps1", "8")] - 0.5) < 0.03


def test_runner_per_record_skips_k1(world, tmp_path, capsys):
    run_lira.main(_args(world, tmp_path, "--target-settings", "eps8", "--ref-settings", "eps8",
                        "--ks", "1", "2", "4", "--draws", "1", "--variance", "per_record", "--test", "two_sided"))
    rows = list(csv.DictReader(open(tmp_path / "lira_runs.csv")))
    assert {int(r["k"]) for r in rows} == {2, 4}
    assert all(r["variance"] == "per_record" and r["test"] == "two_sided" for r in rows)
    assert "skipping k = 1" in capsys.readouterr().out


def test_lira_and_rmia_use_the_same_reference_subsets(world, tmp_path):
    common = ["--ks", "1", "2", "4", "8", "--draws", "3", "--target-settings", "eps8", "--ref-settings", "eps8"]
    run_lira.main(_args(world, tmp_path, *common, "--tag", "l"))
    run_rmia.main(_args(world, tmp_path, *common, "--tag", "r", "--a", "0.3"))
    key = lambda f: sorted({(r["split"], r["k"], r["draw"], r["subset"]) for r in csv.DictReader(open(tmp_path / f))})
    assert key("l_runs.csv") == key("r_runs.csv")
