"""Run offline LiRA on the saved logits.

Positive control first (matched non-DP references against non-DP targets):

    python -m src.run_lira --out-dir /path/to/outputs --target-settings nodp --ref-settings nodp --tag lira_nodp

Full grid (all target settings x all reference settings x k in {1,2,4,8}):

    python -m src.run_lira --out-dir /path/to/outputs

Same grid, same reference subsets and same metrics as src/run_rmia.py (the subsets are drawn
by the same function with the same seed, so LiRA and RMIA see exactly the same reference
models and the comparison is paired). LiRA has no parameter to tune.

Default test is the one-sided test of the LiRA paper; --test two_sided gives the score the
official code computes (see src/attacks/lira.py for the difference).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.attacks.lira import lira_offline_scores, logit_scaled_confidence
from src.logit_store import (SETTING_ORDER, check_alignment, list_reference_files, list_target_files,
                             load_audited_indices, load_labels, load_model)
from src.metrics import evaluate
from src.run_rmia import draw_subsets


def load_phi(path, setting, labels, P, temperature):
    """phi on the audited records P, plus the model's train mask."""
    logits, mask, _ = load_model(path)
    check_alignment(setting, logits, labels, mask)
    return logit_scaled_confidence(logits[P], labels[P], temperature), mask


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs", help="folder that contains targets/ and references/")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--splits", default="configs/splits.npz")
    ap.add_argument("--p-key", default=None)
    ap.add_argument("--labels-npy", default=None, help="optional .npy of the 60,000 labels (skips torchvision)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--target-settings", nargs="*", default=None)
    ap.add_argument("--ref-settings", nargs="*", default=None)
    ap.add_argument("--ks", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--draws", type=int, default=5, help="random reference subsets per k (all combinations if fewer exist)")
    ap.add_argument("--test", choices=["one_sided", "two_sided"], default="one_sided")
    ap.add_argument("--variance", choices=["global", "per_record"], default="global")
    ap.add_argument("--center", choices=["median", "mean"], default="median")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--n-refs", type=int, default=8, help="reference models per setting")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="lira", help="prefix of the output files")
    args = ap.parse_args(argv)
    t0 = time.time()

    labels = load_labels(args.data_dir, args.labels_npy)
    P = load_audited_indices(args.splits, args.p_key)

    targets = list_target_files(args.out_dir, args.target_settings)
    if not targets:
        raise SystemExit(f"No target files under {Path(args.out_dir) / 'targets'}")
    ref_settings = args.ref_settings or [s for s in SETTING_ORDER if list_reference_files(args.out_dir, s)]
    if not ref_settings:
        raise SystemExit(f"No reference files under {Path(args.out_dir) / 'references'}")

    ref_phi = {}
    for rs in ref_settings:
        files = list_reference_files(args.out_dir, rs)
        if sorted(files) != list(range(args.n_refs)):
            raise SystemExit(f"{rs}: found reference indices {sorted(files)}, expected 0..{args.n_refs - 1}")
        ref_phi[rs] = np.stack([load_phi(files[j], rs, labels, P, args.temperature)[0] for j in range(args.n_refs)])

    ks = [k for k in args.ks if not (args.variance == "per_record" and k < 2)]
    if ks != args.ks:
        print("per-record variance needs k >= 2: skipping k = 1")
    subsets = {k: draw_subsets(args.n_refs, k, args.draws, args.seed) for k in ks}  # same as run_rmia
    print(f"{len(targets)} targets, reference settings {ref_settings}, ks {ks}, "
          f"test {args.test}, variance {args.variance}, center {args.center}")

    rows = []
    for ts, split, path in targets:
        phi_t, mask = load_phi(path, ts, labels, P, args.temperature)
        y = mask[P]
        for rs in ref_settings:
            for k in ks:
                for d, sub in enumerate(subsets[k]):
                    s = lira_offline_scores(phi_t, ref_phi[rs][list(sub)], args.test, args.variance, args.center)
                    m = evaluate(s, y)
                    rows.append({"target_setting": ts, "split": split, "ref_setting": rs, "k": k, "draw": d,
                                 "subset": "-".join(map(str, sub)), "test": args.test, "variance": args.variance,
                                 "center": args.center, "auc": m["auc"], "tpr_1pct": m["tpr@0.01"],
                                 "tpr_0.1pct": m["tpr@0.001"]})

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = res_dir / f"{args.tag}_runs.csv"
    with open(runs_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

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
        summary.append({"target_setting": ts, "ref_setting": rs, "k": k, "runs": len(sub), "test": args.test,
                        "variance": args.variance, "center": args.center,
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
