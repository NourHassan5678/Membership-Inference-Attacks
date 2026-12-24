"""Tests for the paired bootstrap. Synthetic data only."""
import csv

import numpy as np

from src import run_compare, run_lira, run_rmia
from src.metrics import bootstrap_weights, evaluate, weighted_metrics
from test_rmia import _args, world  # noqa: F401  (world is a fixture)


def test_weighted_metrics_equals_evaluate_on_repeated_records():
    rng = np.random.default_rng(0)
    y = rng.random(3000) < 0.5
    s = np.round(rng.normal(size=3000) + 0.4 * y, 1)  # rounded: many ties
    w = bootstrap_weights(3000, 20, seed=3)
    got = weighted_metrics(s, y, w, batch=7)
    for row, counts in zip(got, w):
        m = evaluate(np.repeat(s, counts), np.repeat(y, counts))
        assert np.allclose(row, [m["auc"], m["tpr@0.01"], m["tpr@0.001"]])


def test_weights_are_resamples_and_row_zero_is_the_original():
    w = bootstrap_weights(500, 10, seed=1)
    assert np.all(w[0] == 1) and np.all(w.sum(axis=1) == 500)
    assert np.array_equal(w, bootstrap_weights(500, 10, seed=1))


def test_runner_matches_attack_runners(world, tmp_path):  # noqa: F811
    grid = ["--ks", "1", "8", "--draws", "2"]
    run_rmia.main(_args(world, tmp_path, *grid, "--a-step", "0.5"))
    run_rmia.main(_args(world, tmp_path, *grid, "--a", "0.3", "--tag", "rmia_a0.3"))
    run_lira.main(_args(world, tmp_path, *grid))
    run_compare.main(_args(world, tmp_path, *grid, "--n-boot", "30", "--check-dir", str(tmp_path),
                           "--check-tol", "1e-9", "--tuned-a-csv", str(tmp_path / "rmia_tuned_a.csv")))

    rows = list(csv.DictReader(open(tmp_path / "compare_differences.csv")))
    assert all(float(r["ci_lo"]) <= float(r["ci_hi"]) for r in rows)

    # a point difference equals the difference of the runner's summary means
    summ = {(r["target_setting"], r["ref_setting"], r["k"]): float(r["auc_mean"])
            for r in csv.DictReader(open(tmp_path / "lira_summary.csv"))}
    r = next(r for r in rows if (r["family"], r["attack"], r["target_setting"], r["ref_setting"], r["k"], r["metric"])
             == ("mismatch_penalty", "lira", "eps8", "eps1", "8", "auc"))
    assert np.isclose(float(r["diff"]), summ[("eps8", "eps8", "8")] - summ[("eps8", "eps1", "8")])
