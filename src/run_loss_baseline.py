"""Run the loss-threshold baseline on every saved target model.

    python -m src.run_loss_baseline --out-dir /path/to/outputs --plot

Needs only the saved logit files (CPU, seconds). Writes <results-dir>/loss_baseline.csv
and, with --plot, <results-dir>/loss_baseline_roc.png.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.attacks.loss import loss_score
from src.logit_store import (N_MEMBERS, N_P, check_alignment, list_target_files,
                             load_audited_indices, load_labels, load_model)
from src.metrics import bootstrap_ci, evaluate, roc_curve


def evaluate_target(path, setting, labels, P, n_boot, seed):
    logits, mask, meta = load_model(path)
    acc_members, acc_all = check_alignment(setting, logits, labels, mask)

    # Audited records = P. Member label = did THIS target train on the record.
    y = mask[P]
    if mask.sum() != N_MEMBERS or y.sum() != N_MEMBERS or len(y) != N_P:
        raise RuntimeError(f"{path}: expected {N_MEMBERS} members, all inside P; "
                           f"got {mask.sum()} total, {y.sum()} inside P")

    scores = loss_score(logits[P], labels[P])
    res = evaluate(scores, y)
    ci = bootstrap_ci(scores, y, n_boot=n_boot, seed=seed)
    fpr, tpr = roc_curve(scores, y)
    return {"auc": res["auc"], "tpr@0.01": res["tpr@0.01"], "tpr@0.001": res["tpr@0.001"],
            "ci": ci, "fpr": fpr, "tpr": tpr, "acc_members_all60k": acc_members}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs", help="folder that contains targets/ and references/")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--splits", default="configs/splits.npz")
    ap.add_argument("--p-key", default=None, help="key of P inside splits.npz (only if auto-detection fails)")
    ap.add_argument("--labels-npy", default=None, help="optional .npy of the 60,000 labels (skips torchvision)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--settings", nargs="*", default=None, help="e.g. nodp eps8 (default: all found)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args(argv)

    labels = load_labels(args.data_dir, args.labels_npy)
    P = load_audited_indices(args.splits, args.p_key)
    files = list_target_files(args.out_dir, args.settings)
    if not files:
        raise SystemExit(f"No target files found under {Path(args.out_dir) / 'targets'}")
    print(f"{len(files)} target files, {len(P)} audited records, {args.n_boot} bootstrap draws\n")

    rows, curves = [], []
    for setting, split, path in files:
        r = evaluate_target(path, setting, labels, P, args.n_boot, args.seed)
        rows.append({
            "setting": setting, "split": split,
            "auc": r["auc"], "auc_lo": r["ci"]["auc"][0], "auc_hi": r["ci"]["auc"][1],
            "tpr_1pct": r["tpr@0.01"], "tpr_1pct_lo": r["ci"]["tpr@0.01"][0], "tpr_1pct_hi": r["ci"]["tpr@0.01"][1],
            "tpr_0.1pct": r["tpr@0.001"], "tpr_0.1pct_lo": r["ci"]["tpr@0.001"][0], "tpr_0.1pct_hi": r["ci"]["tpr@0.001"][1],
        })
        curves.append((setting, split, r["fpr"], r["tpr"]))

    print(f"{'setting':<7} {'split':>5} {'AUC [95% CI]':<24} {'TPR@1%FPR [95% CI]':<26} {'TPR@0.1%FPR [95% CI]':<26}")
    for r in rows:
        print(f"{r['setting']:<7} {r['split']:>5} "
              f"{r['auc']:.3f} [{r['auc_lo']:.3f}, {r['auc_hi']:.3f}]   "
              f"{r['tpr_1pct']:.4f} [{r['tpr_1pct_lo']:.4f}, {r['tpr_1pct_hi']:.4f}]   "
              f"{r['tpr_0.1pct']:.4f} [{r['tpr_0.1pct_lo']:.4f}, {r['tpr_0.1pct_hi']:.4f}]")

    print("\nPer setting, min - max over target splits:")
    for s in dict.fromkeys(r["setting"] for r in rows):
        sub = [r for r in rows if r["setting"] == s]
        rng = lambda k: f"{min(x[k] for x in sub):.4f} - {max(x[k] for x in sub):.4f}"
        print(f"{s:<7} n={len(sub)}  AUC {rng('auc')}   TPR@1% {rng('tpr_1pct')}   TPR@0.1% {rng('tpr_0.1pct')}")

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = res_dir / "loss_baseline.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {csv_path}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = dict(zip(["nodp", "eps8", "eps4", "eps2", "eps1"], plt.rcParams["axes.prop_cycle"].by_key()["color"]))
        fig, ax = plt.subplots(figsize=(5.5, 5))
        seen = set()
        for setting, split, fpr, tpr in curves:
            ax.plot(fpr, tpr, color=colors.get(setting), alpha=0.8, lw=1.2,
                    label=setting if setting not in seen else None)
            seen.add(setting)
        ax.plot([1e-4, 1], [1e-4, 1], "k--", lw=0.8, label="chance")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(1e-4, 1); ax.set_ylim(1e-4, 1)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title("Loss-threshold attack (one curve per target)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        png = res_dir / "loss_baseline_roc.png"
        fig.savefig(png, dpi=150)
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
