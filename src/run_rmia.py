"""Run offline RMIA on the saved logits.

Positive control first (matched non-DP references against non-DP targets):

    python -m src.run_rmia --out-dir /path/to/outputs --target-settings nodp --ref-settings nodp

Full grid (all target settings x all reference settings x k in {1,2,4,8}):

    python -m src.run_rmia --out-dir /path/to/outputs

CPU only; the whole grid takes seconds to minutes. For every (target, reference setting, k)
several random size-k subsets of the reference pool are drawn. The subsets are drawn once
per k and reused for every reference setting and every target, so comparisons across
settings are paired (the same reference indices, trained on the same data subsets).

Parameter `a` is tuned per reference setting by simulated attacks among the references
(paper, appendix B.2.2) unless --a is given. gamma defaults to 2 as in the paper.
"""
import argparse
import csv
import itertools
import time
from math import comb
from pathlib import Path

import numpy as np

from src.attacks.rmia import rmia_scores, true_class_prob, tune_a
from src.logit_store import (SETTING_ORDER, check_alignment, list_reference_files,
                             list_target_files, load_labels, load_model, load_splits)
from src.metrics import evaluate


def load_probs(path, setting, labels, temperature):
    """True-class probability on all 60,000 records, plus the model's train mask."""
    logits, mask, _ = load_model(path)
    check_alignment(setting, logits, labels, mask)
    return true_class_prob(logits, labels, temperature), mask


def draw_subsets(n_refs, k, n_draws, seed):
    """Deterministic list of index tuples: all combinations if few, else n_draws random ones."""
    if comb(n_refs, k) <= n_draws:
        return list(itertools.combinations(range(n_refs), k))
    rng = np.random.default_rng([seed, k])
    seen = set()
    while len(seen) < n_draws:
        seen.add(tuple(sorted(int(i) for i in rng.choice(n_refs, size=k, replace=False))))
    return sorted(seen)


def tuning_pairs(probs, masks, R, Z):
    """Simulated attacks among references of one setting.

    Pseudo-target = reference j, attacker reference = k != j. Audited records = R minus
    reference k's training subset (so k is an OUT model for all of them); membership =
    whether j trained on the record. Z is the population. No target model and no record
    of P is used.
    """
    pairs = []
    for j in sorted(probs):
        for k in sorted(probs):
            if j == k:
                continue
            A = R[~masks[k][R]]
            pairs.append({
                "p_target_x": probs[j][A], "p_refs_x": probs[k][A][None, :],
                "p_target_z": probs[j][Z], "p_refs_z": probs[k][Z][None, :],
                "labels": masks[j][A],
            })
    return pairs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs", help="folder that contains targets/ and references/")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--splits", default="configs/splits.npz")
    ap.add_argument("--p-key", default=None)
    ap.add_argument("--r-key", default=None)
    ap.add_argument("--labels-npy", default=None, help="optional .npy of the 60,000 labels (skips torchvision)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--target-settings", nargs="*", default=None)
    ap.add_argument("--ref-settings", nargs="*", default=None)
    ap.add_argument("--ks", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--draws", type=int, default=5, help="random reference subsets per k (all combinations if fewer exist)")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--a", type=float, default=None, help="fix a instead of tuning it")
    ap.add_argument("--a-step", type=float, default=0.1)
    ap.add_argument("--trim", type=float, default=0.2, help="trimmed-mean proportion over references (0 = plain mean)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--no-transform-z", action="store_true", help="plain reference mean for Pr(z), as in Algorithm 1")
    ap.add_argument("--n-refs", type=int, default=8, help="reference models per setting")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="rmia", help="prefix of the output files")
    args = ap.parse_args(argv)
    t0 = time.time()
    transform_z = not args.no_transform_z

    labels = load_labels(args.data_dir, args.labels_npy)
    P, R, Z = load_splits(args.splits, args.p_key, args.r_key)

    targets = list_target_files(args.out_dir, args.target_settings)
    if not targets:
        raise SystemExit(f"No target files under {Path(args.out_dir) / 'targets'}")
    ref_settings = args.ref_settings or [s for s in SETTING_ORDER if list_reference_files(args.out_dir, s)]
    if not ref_settings:
        raise SystemExit(f"No reference files under {Path(args.out_dir) / 'references'}")

    # Cache true-class probabilities of every reference model.
    ref_probs, ref_masks = {}, {}
    for rs in ref_settings:
        files = list_reference_files(args.out_dir, rs)
        if sorted(files) != list(range(args.n_refs)):
            raise SystemExit(f"{rs}: found reference indices {sorted(files)}, expected 0..{args.n_refs - 1}")
        ref_probs[rs], ref_masks[rs] = {}, {}
        for j, path in files.items():
            ref_probs[rs][j], ref_masks[rs][j] = load_probs(path, rs, labels, args.temperature)
    refP = {rs: np.stack([ref_probs[rs][j][P] for j in range(args.n_refs)]) for rs in ref_settings}
    refZ = {rs: np.stack([ref_probs[rs][j][Z] for j in range(args.n_refs)]) for rs in ref_settings}
    print(f"{len(targets)} targets, reference settings {ref_settings}, ks {args.ks}, "
          f"gamma {args.gamma}, trim {args.trim}, temperature {args.temperature}, transform_z {transform_z}")

    # Parameter a, per reference setting.
    a_grid = np.round(np.arange(0.0, 1.0 + 1e-9, args.a_step), 6)
    a_by_rs, tuned_rows = {}, []
    for rs in ref_settings:
        if args.a is not None:
            a_by_rs[rs] = args.a
            continue
        pairs = tuning_pairs(ref_probs[rs], ref_masks[rs], R, Z)
        best, table = tune_a(pairs, a_grid, lambda s, y: evaluate(s, y)["auc"],
                             args.gamma, args.trim, transform_z)
        a_by_rs[rs] = best
        tuned_rows += [{"ref_setting": rs, "a": a, "mean_auc": v, "chosen": a == best} for a, v in table.items()]
        print(f"tuned a for {rs} references ({len(pairs)} simulated attacks): best a = {best:g}   "
              + "  ".join(f"{a:g}:{v:.4f}" for a, v in table.items()))

    subsets = {k: draw_subsets(args.n_refs, k, args.draws, args.seed) for k in args.ks}

    rows = []
    for ts, split, path in targets:
        p_target, mask = load_probs(path, ts, labels, args.temperature)
        y = mask[P]
        pt_x, pt_z = p_target[P], p_target[Z]
        for rs in ref_settings:
            for k in args.ks:
                for d, sub in enumerate(subsets[k]):
                    idx = list(sub)
                    s = rmia_scores(pt_x, refP[rs][idx], pt_z, refZ[rs][idx],
                                    a_by_rs[rs], args.gamma, args.trim, transform_z)
                    m = evaluate(s, y)
                    rows.append({"target_setting": ts, "split": split, "ref_setting": rs, "k": k, "draw": d,
                                 "subset": "-".join(map(str, sub)), "a": a_by_rs[rs],
                                 "auc": m["auc"], "tpr_1pct": m["tpr@0.01"], "tpr_0.1pct": m["tpr@0.001"]})

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = res_dir / f"{args.tag}_runs.csv"
    with open(runs_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if tuned_rows:
        with open(res_dir / f"{args.tag}_tuned_a.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tuned_rows[0].keys()))
            w.writeheader()
            w.writerows(tuned_rows)

    # Summary: mean and std over all runs (targets x subset draws) of each cell.
    rank = {s: i for i, s in enumerate(SETTING_ORDER)}
    cells = sorted({(r["target_setting"], r["ref_setting"], r["k"]) for r in rows},
                   key=lambda c: (rank.get(c[0], 99), rank.get(c[1], 99), c[2]))
    summary = []
    print(f"\n{'target':<7} {'refs':<7} {'k':>2} {'runs':>4}  {'AUC mean (std)':<18} {'TPR@1% mean (std)':<20} {'TPR@0.1% mean (std)':<20}")
    for ts, rs, k in cells:
        sub = [r for r in rows if (r["target_setting"], r["ref_setting"], r["k"]) == (ts, rs, k)]
        stat = lambda key: (float(np.mean([r[key] for r in sub])),
                            float(np.std([r[key] for r in sub], ddof=1)) if len(sub) > 1 else float("nan"))
        auc, t1, t01 = stat("auc"), stat("tpr_1pct"), stat("tpr_0.1pct")
        summary.append({"target_setting": ts, "ref_setting": rs, "k": k, "runs": len(sub), "a": a_by_rs[rs],
                        "auc_mean": auc[0], "auc_std": auc[1], "tpr_1pct_mean": t1[0], "tpr_1pct_std": t1[1],
                        "tpr_0.1pct_mean": t01[0], "tpr_0.1pct_std": t01[1]})
        print(f"{ts:<7} {rs:<7} {k:>2} {len(sub):>4}  {auc[0]:.4f} ({auc[1]:.4f})   "
              f"{t1[0]:.4f} ({t1[1]:.4f})     {t01[0]:.4f} ({t01[1]:.4f})")
    with open(res_dir / f"{args.tag}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote {runs_csv} ({len(rows)} runs) and {args.tag}_summary.csv in {res_dir}  [{time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
