"""Paired bootstrap of differences between settings and attacks.

    python -m src.run_compare --out-dir /path/to/outputs --results-dir /path/to/new_results

CPU only. Per-record scores are recomputed from the saved logits (the attack runners
store metrics only), with the same reference subsets and seed as run_rmia / run_lira.
Before anything is written, every recomputed metric is compared with the committed
CSVs in --check-dir; a mismatch stops the run.

Procedure: draw record counts for the 20,000 audited records once per bootstrap
iteration and use them for every attack, setting and target split. For each cell
(attack, target setting, reference setting, k) and each split, average the metric over
the reference-subset draws. A difference is computed between two cells split by split,
then averaged over the splits, inside every iteration.

What the intervals cover: sampling of the audited records, for these trained models.
They do NOT cover training randomness, a different choice of targets, or (for RMIA)
the population set Z and the choice of `a`.

Comparisons (column `family`); a positive `diff` means the first term is larger:
  mismatch_penalty  matched refs - refs of setting `ref_setting`, at k
  penalty_change    penalty at k - penalty at the smallest k (positive = matched refs
                    gained more from extra references; negative = mismatched did)
  more_refs         largest k - smallest k, same references
  rmia_minus_lira   RMIA - LiRA, same target, references and k
  minus_loss        attack - loss-threshold baseline, same target
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.attacks.lira import lira_offline_scores, logit_scaled_confidence
from src.attacks.loss import loss_score
from src.attacks.rmia import rmia_scores, true_class_prob
from src.logit_store import (SETTING_ORDER, check_alignment, list_reference_files,
                             list_target_files, load_labels, load_model, load_splits)
from src.metrics import bootstrap_weights, percentile_interval, weighted_metrics
from src.run_rmia import draw_subsets

METRICS = ["auc", "tpr_1pct", "tpr_0.1pct"]


def read_tuned_a(path):
    with open(path, newline="") as f:
        return {r["ref_setting"]: float(r["a"]) for r in csv.DictReader(f) if r["chosen"] == "True"}


def read_reference_csv(path):
    """{(target, split, ref, k, draw): row} from a committed *_runs.csv, or None."""
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return {(r["target_setting"], int(r["split"]), r["ref_setting"], int(r["k"]), int(r["draw"])): r
                for r in csv.DictReader(f)}


def read_loss_csv(path):
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return {(r["setting"], int(r["split"])): r for r in csv.DictReader(f)}


def compute_cells(args):
    """{(attack, target, ref, k): array [n_splits, 1 + n_boot, 3]} plus the check report."""
    labels = load_labels(args.data_dir, args.labels_npy)
    P, R, Z = load_splits(args.splits, args.p_key, args.r_key)
    y_all = labels[P]

    targets = list_target_files(args.out_dir, args.target_settings)
    if not targets:
        raise SystemExit(f"No target files under {Path(args.out_dir) / 'targets'}")
    ref_settings = args.ref_settings or [s for s in SETTING_ORDER if list_reference_files(args.out_dir, s)]
    tuned = read_tuned_a(args.tuned_a_csv)
    missing = [rs for rs in ref_settings if rs not in tuned]
    if missing:
        raise SystemExit(f"{args.tuned_a_csv} has no chosen `a` for {missing}")

    refs = {}  # rs -> (prob on P, prob on Z, phi on P), each [n_refs, n]
    for rs in ref_settings:
        files = list_reference_files(args.out_dir, rs)
        if sorted(files) != list(range(args.n_refs)):
            raise SystemExit(f"{rs}: found reference indices {sorted(files)}, expected 0..{args.n_refs - 1}")
        pP, pZ, phi = [], [], []
        for j in range(args.n_refs):
            logits, mask, _ = load_model(files[j])
            check_alignment(rs, logits, labels, mask)
            p = true_class_prob(logits, labels)
            pP.append(p[P])
            pZ.append(p[Z])
            phi.append(logit_scaled_confidence(logits[P], y_all))
        refs[rs] = (np.stack(pP), np.stack(pZ), np.stack(phi))

    check_dir = Path(args.check_dir)
    expected = {"lira": read_reference_csv(check_dir / "lira_runs.csv"),
                "rmia_tuned": read_reference_csv(check_dir / "rmia_runs.csv"),
                "rmia_fixed": (read_reference_csv(check_dir / f"rmia_a{args.fixed_a:g}_runs.csv"))}
    expected_loss = read_loss_csv(check_dir / "loss_baseline.csv")
    checked, worst = 0, 0.0

    def check(values, row, where):
        nonlocal checked, worst
        diff = max(abs(values[i] - float(row[m])) for i, m in enumerate(METRICS))
        checked += 1
        worst = max(worst, diff)
        if diff > args.check_tol:
            raise SystemExit(f"Recomputed metrics differ from {check_dir} by {diff:.5f} at {where}. "
                             "Are these the same model files and settings as the committed results?")

    weights = bootstrap_weights(len(P), args.n_boot, args.boot_seed)
    subsets = {k: draw_subsets(args.n_refs, k, args.draws, args.seed) for k in args.ks}
    cells = {}
    t0 = time.time()

    for i, (ts, split, path) in enumerate(targets):
        logits, mask, _ = load_model(path)
        check_alignment(ts, logits, labels, mask)
        y = mask[P]
        p = true_class_prob(logits, labels)
        phi_t = logit_scaled_confidence(logits[P], y_all)

        v = weighted_metrics(loss_score(logits[P], y_all), y, weights)
        if expected_loss and (ts, split) in expected_loss:
            check(v[0], expected_loss[(ts, split)], ("loss", ts, split))
        cells.setdefault(("loss", ts, "", 0), []).append(v)

        for rs in ref_settings:
            pP, pZ, phi = refs[rs]
            for k in args.ks:
                total = {m: 0.0 for m in ("lira", "rmia_fixed", "rmia_tuned")}
                for d, sub in enumerate(subsets[k]):
                    idx = list(sub)
                    # the three RMIA/LiRA variants of this run
                    scores = {
                        "lira": lira_offline_scores(phi_t, phi[idx]),
                        "rmia_fixed": rmia_scores(p[P], pP[idx], p[Z], pZ[idx], args.fixed_a),
                        "rmia_tuned": rmia_scores(p[P], pP[idx], p[Z], pZ[idx], tuned[rs]),
                    }
                    done = {}
                    for name, s in scores.items():
                        # tuned and fixed coincide when the tuned value equals the fixed one
                        if name == "rmia_tuned" and tuned[rs] == args.fixed_a:
                            v = done["rmia_fixed"]
                        else:
                            v = weighted_metrics(s, y, weights)
                        done[name] = v
                        key = (ts, split, rs, k, d)
                        if expected[name] and key in expected[name]:
                            row = expected[name][key]
                            if row["subset"] != "-".join(map(str, sub)):
                                raise SystemExit(f"Reference subsets differ from the committed runs at {name} {key}")
                            check(v[0], row, (name,) + key)
                        total[name] = total[name] + v
                for name, value in total.items():
                    cells.setdefault((name, ts, rs, k), []).append(value / len(subsets[k]))
        print(f"  target {i + 1}/{len(targets)} ({ts}, split {split}) done  [{time.time() - t0:.0f}s]", flush=True)

    if checked:
        print(f"check: {checked} runs compared with {check_dir}, largest difference {worst:.2e}")
    else:
        print(f"WARNING: nothing to compare with in {check_dir}; the recomputation was NOT verified")
    return {key: np.stack(v) for key, v in cells.items()}, ref_settings


def comparisons(cells, ref_settings, ks):
    """Yield (family, attack, target, ref, k, difference array [n_splits, 1 + n_boot, 3])."""
    attacks = ["lira", "rmia_fixed", "rmia_tuned"]
    targets = sorted({key[1] for key in cells}, key=SETTING_ORDER.index)
    lo_k, hi_k = min(ks), max(ks)
    for attack in attacks:
        for ts in targets:
            for rs in ref_settings:
                if rs != ts and ts in ref_settings:
                    penalty = {k: cells[(attack, ts, ts, k)] - cells[(attack, ts, rs, k)] for k in ks}
                    for k in ks:
                        yield "mismatch_penalty", attack, ts, rs, k, penalty[k]
                    for k in ks:
                        if k != lo_k:
                            yield "penalty_change", attack, ts, rs, k, penalty[k] - penalty[lo_k]
                if hi_k != lo_k:
                    yield "more_refs", attack, ts, rs, hi_k, cells[(attack, ts, rs, hi_k)] - cells[(attack, ts, rs, lo_k)]
                for k in ks:
                    yield "minus_loss", attack, ts, rs, k, cells[(attack, ts, rs, k)] - cells[("loss", ts, "", 0)]
    for attack in ["rmia_fixed", "rmia_tuned"]:
        for ts in targets:
            for rs in ref_settings:
                for k in ks:
                    yield "rmia_minus_lira", attack, ts, rs, k, cells[(attack, ts, rs, k)] - cells[("lira", ts, rs, k)]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs", help="folder that contains targets/ and references/")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--splits", default="configs/splits.npz")
    ap.add_argument("--p-key", default=None)
    ap.add_argument("--r-key", default=None)
    ap.add_argument("--labels-npy", default=None)
    ap.add_argument("--results-dir", default="results", help="where the new tables are written")
    ap.add_argument("--check-dir", default="results", help="committed CSVs to verify the recomputation against")
    ap.add_argument("--check-tol", type=float, default=5e-4)
    ap.add_argument("--tuned-a-csv", default="results/rmia_tuned_a.csv")
    ap.add_argument("--fixed-a", type=float, default=0.3, help="0.3 is the default in the official code")
    ap.add_argument("--target-settings", nargs="*", default=None)
    ap.add_argument("--ref-settings", nargs="*", default=None)
    ap.add_argument("--ks", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--n-refs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="reference-subset seed; keep equal to the attack runs")
    ap.add_argument("--boot-seed", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--tag", default="compare")
    args = ap.parse_args(argv)
    t0 = time.time()

    cells, ref_settings = compute_cells(args)

    cell_rows = []
    for (attack, ts, rs, k), v in cells.items():
        mean = v.mean(axis=0)  # over splits: [1 + n_boot, 3]
        lo, hi = percentile_interval(mean[1:])
        for i, metric in enumerate(METRICS):
            cell_rows.append({"attack": attack, "target_setting": ts, "ref_setting": rs, "k": k,
                              "metric": metric, "value": mean[0, i], "ci_lo": lo[i], "ci_hi": hi[i]})

    rows = []
    for family, attack, ts, rs, k, v in comparisons(cells, ref_settings, sorted(args.ks)):
        mean = v.mean(axis=0)
        lo, hi = percentile_interval(mean[1:])
        for i, metric in enumerate(METRICS):
            verdict = "above_0" if lo[i] > 0 else "below_0" if hi[i] < 0 else "includes_0"
            per_split = v[:, 0, i]
            rows.append({"family": family, "attack": attack, "target_setting": ts, "ref_setting": rs, "k": k,
                         "metric": metric, "diff": mean[0, i], "ci_lo": lo[i], "ci_hi": hi[i], "interval": verdict,
                         "splits_positive": int((per_split > 0).sum()), "n_splits": len(per_split),
                         "split_min": per_split.min(), "split_max": per_split.max()})

    res = Path(args.results_dir)
    res.mkdir(parents=True, exist_ok=True)
    write_csv(res / f"{args.tag}_cells.csv", cell_rows)
    write_csv(res / f"{args.tag}_differences.csv", rows)

    print(f"\nNumber of 95% intervals above 0 / below 0 / including 0 ({args.n_boot} resamples)")
    for family in dict.fromkeys(r["family"] for r in rows):
        for attack in dict.fromkeys(r["attack"] for r in rows if r["family"] == family):
            for metric in METRICS[:2]:
                sel = [r["interval"] for r in rows
                       if (r["family"], r["attack"], r["metric"]) == (family, attack, metric)]
                print(f"  {family:<17} {attack:<11} {metric:<9} "
                      f"{sel.count('above_0'):>3} / {sel.count('below_0'):>3} / {sel.count('includes_0'):>3}")
    print(f"\nwrote {args.tag}_cells.csv and {args.tag}_differences.csv in {res}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()