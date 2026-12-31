# Membership Inference Attacks under Few Reference Models and DP-Training Mismatch

A course project for *Preserving Privacy and Security for Data Analysis and ML*. It studies how well **membership inference attacks** work when the attacker has very little compute and does not know how the victim model was trained with **differential privacy (DP-SGD)**.

> **Status (2026-12-28):** all training is done: 70 of 70 models (40 references, 6 non-DP sanity targets, 24 DP targets) are trained and saved; the model files are on Google Drive (section 6.1). The loss-threshold baseline, offline RMIA, offline LiRA and the paired bootstrap of differences have been run on all 30 targets (6 per setting; section 7). Two side checks, the two-sided LiRA score and RMIA without trimming, have only been run on the first 3 target splits and are labelled so. Log-scale ROC figures and the write-up are still to do.

---

## Contents

1. [Background](#1-background)
2. [Research question](#2-research-question)
3. [Experimental design](#3-experimental-design)
4. [How the pipeline works](#4-how-the-pipeline-works)
5. [Repository layout](#5-repository-layout)
6. [Setup and usage](#6-setup-and-usage)
7. [Progress so far](#7-progress-so-far)
8. [What is left to do](#8-what-is-left-to-do)
9. [Limitations and what we do not claim](#9-limitations-and-what-we-do-not-claim)
10. [References](#10-references)

---

## 1. Background

### Membership inference

A **membership inference attack (MIA)** asks one question about a trained model: *was this particular record part of the training set?* If an attacker can answer reliably, the model leaks information about the people or items it was trained on. MIAs are the standard empirical way to measure that leakage.

The attacker's output is a **score** for each record (higher means "more likely a member"). Quality is measured by how well scores separate members from non-members. Two things matter in particular:

- **ROC-AUC**: the overall separation.
- **TPR at a low false-positive rate** (here 1% and 0.1% FPR): how many members the attacker identifies while almost never accusing a non-member. This is the metric that matters for privacy, because an attack that is confident on a few records is dangerous even if its average accuracy is close to a coin flip.

### Reference models: LiRA and RMIA

The strongest attacks, **LiRA** (Carlini et al., 2022) and **RMIA** (Zarifzadeh et al., 2024), do not look at the target model's output in isolation. Some records are naturally easy and some are hard, so a confident prediction does not by itself mean "member". Instead these attacks compare the target's output on a record against what **reference models** (also called shadow models) produce on the same record. The attacker trains reference models on their own data, imitating the target.

Reference models are the expensive part. LiRA originally uses hundreds of them. **RMIA** was designed to work with very few, which makes it realistic for an attacker with limited compute.

In the **offline** variant used in this project, every reference model is guaranteed *not* to have trained on the record being tested (an "OUT" model). That keeps the attacks well-defined even with a single reference model.

### Differential privacy and DP-SGD

**Differential privacy** is a formal guarantee that limits how much any single record can influence a model. **DP-SGD** achieves it by clipping each example's gradient and adding Gaussian noise during training. The strength of the guarantee is the privacy budget **epsilon** (smaller means stronger privacy, with delta fixed at 1e-5 here). Smaller epsilon means more noise, which usually lowers accuracy and also lowers what an attack can extract.

### The gap this project targets

In practice an attacker rarely knows the exact settings the victim used. If the victim trained with DP at some epsilon, the attacker's reference models may have been trained with different DP settings, or with no DP at all. That is a **DP-training mismatch**: the reference models' outputs no longer look like the target's.

Papers study limited reference budgets and unknown training settings separately. We did not find a systematic experiment that **crosses a small number of reference models with DP mismatch**. That is the contribution here.

## 2. Research question

> How do limited computational resources and DP-training mismatch affect membership inference performance, and can a few additional reference models reduce the effect of mismatch?

Two factors, studied alone and combined:

1. **Limited compute**: the attacker trains only k reference models, with k in {1, 2, 4, 8}.
2. **DP-training mismatch**: reference models trained with a different epsilon than the target (or without DP).

## 3. Experimental design

### 3.1 Data

CIFAR-10 (50k train + 10k test = 60k images) is pooled and split **once**, with a fixed seed, into three disjoint sets. The split indices are stored in `configs/splits.npz` and committed, so every run uses identical data.

| Set | Size | Role |
|-----|------|------|
| **P**, target pool | 20,000 | Each target model trains on a random half of P (10,000 members). All 20,000 records of P are the audited records, labeled member or non-member for each target. |
| **R**, attacker data | 30,000 | Each reference model trains on a random 10,000-image subset of R. |
| **Z**, population | 10,000 | Never trained on. Used by RMIA as its comparison population and for reporting test accuracy. |

References never see P, so every reference is an OUT model for every audited record.

Images are normalized per channel (mean and standard deviation computed from the data itself, no labels used). No data augmentation.

### 3.2 Model

A small CNN (`src/model.py`): six 3x3 convolution blocks (convolution, **GroupNorm**, ReLU) in three stages separated by max-pooling, followed by a two-layer classifier. GroupNorm replaces BatchNorm because Opacus (the DP library) does not support BatchNorm. Channel widths are 32, 64 and 128.

### 3.3 Training

Every model in the project, targets and references, DP and non-DP, uses **the same architecture and the same hyperparameters**. The only thing that differs is the DP noise multiplier (set from the target epsilon). This is deliberate: any difference between a matched and a mismatched attack can then be attributed to the DP mismatch and nothing else.

| Setting | Value |
|---------|-------|
| Optimizer | SGD, learning rate 0.05, momentum 0.9, weight decay 0 |
| Batch size / epochs | 512 / 50 |
| DP | Opacus `PrivacyEngine`, RDP accountant, delta 1e-5, clip norm 1.0, Poisson subsampling (Opacus default) |
| Settings | no DP, and epsilon in {1, 2, 4, 8} |

These values were chosen from small sweeps of single runs and then frozen for the whole grid (`configs/train_config.json`).

### 3.4 Training grid

| Group | Settings | Models per setting | Total | Status |
|-------|----------|--------------------|-------|--------|
| Targets | epsilon 1, 2, 4, 8 | 6 | 24 | **done** |
| Targets (non-DP sanity check) | no DP | 6 | 6 | **done** |
| References | epsilon 1, 2, 4, 8 and no DP | 8 | 40 | **done** |

**Paired splits.** Target *i* at every epsilon (and no DP) trains on the same member/non-member split *i*. Reference *j* at every setting trains on the same subset *j* of R. A matched and a mismatched reference therefore differ only in their DP setting, not in their data. The consequence is that results at different epsilons are *paired*, and comparisons are made by bootstrapping paired differences.

**Number of target splits.** The grid started with 3 target splits. Splits 3 - 5 were added after the 3-split results had been seen; the attack code and its settings were not changed, and the member sets of splits 0 - 2 are identical to before. Each split is a random half of the same pool P, so the splits overlap and are not independent datasets.

The non-DP targets are a **positive control**: the attacks must clearly work on them, otherwise the attack code is broken.

### 3.5 Attacks

All attacks run on the saved logits, on CPU, with the same targets and the same audited records.

- **Loss threshold (baseline):** score = negative cross-entropy loss of the true label. Implemented in `src/attacks/loss.py`.
- **Offline LiRA:** logit-scaled confidence of the true label; a Gaussian is fitted to the reference (OUT) outputs per record. With very few references the per-record variance cannot be estimated, so a single global variance is used. The score is a one-sided tail probability. Implemented in `src/attacks/lira.py`: the score is the z-score of the target's confidence against the reference median, which ranks records exactly like the one-sided tail probability (the z-score is used because the probability rounds to 1.0 for large z and would create ties at the top of the ranking). With one global variance the ranking does not depend on the variance, so there is nothing to tune. The two-sided score that the official code computes (the negative log-density, which also treats an unusually low confidence as evidence of membership) is available as `--test two_sided` and is reported separately; our transcription of the official function matches it exactly (`tests/test_lira.py`). One query per image, as for RMIA.
- **Offline RMIA:** compares the target's probability on a record against an estimate of that record's population probability from the references, and then against a population of other samples (from Z). The membership score is the fraction of population samples that the record "beats" by a margin. Implemented in `src/attacks/rmia.py` with gamma = 2 (the paper's value), plain softmax at temperature 1 as the confidence function, and one query per image (no augmentations). The parameter *a* is tuned per reference setting by simulated attacks among the references themselves (paper, appendix B.2.2), so no target model and no record of P is used for tuning. Our RMIA is written from scratch. Where the paper's Algorithm 1 and the official code differ we follow the official code: the same *a* transform is applied to the population records, and the reference probabilities are averaged with a 20% trimmed mean (among the k values used here this differs from the plain mean only at k = 8). On random inputs our scores match a verbatim copy of the official scoring lines exactly (`tests/test_rmia.py`); the official repository was not run end to end on our models.
- **KL-LiRA, IMIA, BaVarIA:** optional, only if time permits.

For each combination of target setting, reference setting, k in {1, 2, 4, 8} and attack, several random size-k subsets of the reference pool are drawn, all audited records are scored, and metrics are aggregated over targets and subset draws.

### 3.6 Metrics

ROC-AUC and TPR at 1% FPR (primary), TPR at 0.1% FPR (secondary, noisy because only about 10 false positives define the threshold), log-scale ROC curves, attack runtime and training GPU-hours. Uncertainty is meant to come from bootstrapping over records and from variation across targets and reference subsets. `src/metrics.py` implements the bootstrap over records for one model and the paired bootstrap of differences described in section 3.4 (run with `src/run_compare.py`, section 6.8). `src/run_rmia.py` reports the mean and standard deviation over runs (targets x reference-subset draws) of each cell; that is the spread across runs, not a confidence interval.

## 4. How the pipeline works

```
Data splits  ->  Train models (GPU, Colab)  ->  Logit store  ->  Attack + score (CPU)
 fixed seed       Opacus, resumable jobs        one file/model     loss / LiRA / RMIA, metrics
```

**Train each model once, save its outputs, run every attack from files.** Attacks become cheap and repeatable, and training and attacking only need to agree on a file format.

Each trained model is saved as one `.npz` file:

| Field | Content |
|-------|---------|
| `logits` | model outputs on all 60,000 images, shape `[60000, 10]`, float32 |
| `train_mask` | boolean array, which images this model trained on |
| `meta` | JSON: role, setting, index, target and achieved epsilon, noise multiplier, clip norm, delta, accountant, epochs, batch size, seed, architecture and optimizer settings, test accuracy on Z, accuracy on its own training members, accuracy on non-members of P, training seconds, GPU name |

Files are named `outputs/targets/<setting>_split<i>.npz` and `outputs/references/<setting>_ref<j>.npz`, with setting one of `nodp`, `eps1`, `eps2`, `eps4`, `eps8`.

Training jobs are **resumable**: a job whose output file already exists is skipped, and files are written atomically (temporary file, then rename), so a Colab disconnect costs at most the model that was running.

## 5. Repository layout

```
requirements.txt        Python packages
configs/
  splits.npz            fixed P / R / Z split and 6 target member sets
  ref_subsets.npz       the 8 reference training subsets of R
  train_config.json     the frozen training configuration
src/
  data.py               CIFAR-10 loading, split creation and checks
  model.py              the GroupNorm CNN
  train.py              Opacus / non-DP training and logit export
  logit_store.py        loads saved logit files, CIFAR-10 labels, the P / R / Z index sets and reference file lists; label-alignment check
  metrics.py            ROC, AUC, TPR at a fixed FPR, bootstrap over records
  run_loss_baseline.py  runs the loss-threshold baseline on all saved targets
  run_rmia.py           runs offline RMIA over target settings x reference settings x k x subset draws
  run_lira.py           runs offline LiRA on the same grid and the same reference subsets as RMIA
  run_compare.py        paired bootstrap of differences between settings, values of k and attacks
  attacks/
    loss.py             loss-threshold baseline (done)
    rmia.py             offline RMIA (done)
    lira.py             offline LiRA (done)
tests/
  test_loss_pipeline.py synthetic-data tests for the metrics, the loss attack and the baseline runner (no models needed)
  test_rmia.py          synthetic-data tests for RMIA, including a comparison with the official scoring lines
  test_lira.py          synthetic-data tests for LiRA, including a comparison with the official offline scoring function
  test_compare.py       tests for the paired bootstrap and its runner
  test_data.py          checks that extending the target splits keeps the existing ones
notebooks/
  train_dp_targets.ipynb   Colab runner for the 24 DP targets (resumable, with preflight and output checks)
  train_nodp_targets.ipynb Colab runner for the 6 non-DP sanity targets
  train_references.ipynb   Colab runner for the 40 reference models
  loss_threshold.ipynb     runs the loss-threshold baseline on the saved targets
  rmia.ipynb               runs offline RMIA over the full grid
  lira.ipynb               runs offline LiRA over the full grid
  compare.ipynb            runs the paired bootstrap
  attacks_6splits.ipynb    runs every attack and the bootstrap on 6 target splits
  diag_lira_tail.ipynb     diagnostic for LiRA with DP references on the non-DP targets
  rmia_all_k.ipynb         RMIA on the non-DP targets for every k from 1 to 8
outputs/                saved logit files (kept on shared Drive, not committed)
results/                tables written by the runners: loss_baseline.csv, rmia_runs.csv, rmia_summary.csv, rmia_tuned_a.csv, the fixed-a reruns rmia_a0_*.csv and rmia_a0.3_*.csv, and lira_runs.csv, lira_summary.csv, lira_two_sided_runs.csv, lira_two_sided_summary.csv, the no-trimming check rmia_a0.3_trim0_*.csv, the all-subsets checks rmia_allk_*.csv, rmia_allk_trim0_*.csv and rmia_grid_allk_*.csv, and compare/ with compare_differences.csv and compare_cells.csv
```

## 6. Setup and usage

Dependencies: Python 3, PyTorch, torchvision, Opacus, NumPy. A GPU is needed for practical training times (the logs in section 7 are from a Colab Tesla T4).

```bash
pip install -r requirements.txt
```

CIFAR-10 is downloaded automatically into `data/` the first time a model is trained.

Create (or verify) the fixed splits. This also asserts that P, R and Z are disjoint and that every reference subset lies inside R:

```bash
python -m src.data
```

### 6.1 Use the trained models (no training needed)

The trained models (70 in the full grid) are on Google Drive: [mia models (targets/ and references/)](https://drive.google.com/drive/folders/1xZEk-EqwhXghpCvIPSNEhsAS1Jm3VPdL?usp=sharing).

- `references/` holds the 40 reference models, named `<setting>_ref<j>.npz` (for example `eps8_ref0.npz`).
- `targets/` holds the target models (30 in the full grid), named `<setting>_split<i>.npz` (for example `eps4_split5.npz`).
- Each `.npz` contains `logits`, `train_mask` and `meta` (see section 4 for the exact contents).

To use them, download the two folders into `outputs/` in the repository root (the default output location), or into whichever folder you pass as `--out-dir` / `OUT_DIR`. On Colab you can instead add the shared folder to your own Drive and point `OUT_DIR` at it. Training then skips every model that is already present.

### 6.2 Run on Colab with the notebooks (recommended)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/train_dp_targets.ipynb)

Ten notebooks are in `notebooks/`. Each one does the same job as the command-line step listed next to it, so you can use either.

| Notebook | What it does | Command-line equivalent | Hardware | Open |
|----------|--------------|-------------------------|----------|------|
| `train_dp_targets.ipynb` | trains the 24 DP targets (epsilon 1, 2, 4, 8 x 6 splits) | 6.4, last step | GPU (T4) | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/train_dp_targets.ipynb) |
| `train_nodp_targets.ipynb` | trains the 6 non-DP sanity targets | `--role target --setting nodp --all` (6.4) | GPU (T4) | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/train_nodp_targets.ipynb) |
| `train_references.ipynb` | trains the 40 reference models (8 each for no DP and epsilon 1, 2, 4, 8) | `--role reference --setting all --all` (6.4) | GPU (T4) | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/train_references.ipynb) |
| `loss_threshold.ipynb` | runs the loss-threshold baseline on the saved targets | 6.5 | saved targets only | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/loss_threshold.ipynb) |
| `rmia.ipynb` | runs offline RMIA | 6.6 | saved targets and references | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/rmia.ipynb) |
| `lira.ipynb` | runs offline LiRA | 6.7 | saved targets and references | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/lira.ipynb) |
| `compare.ipynb` | runs the paired bootstrap | 6.8 | saved targets and references, CPU | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/compare.ipynb) |
| `attacks_6splits.ipynb` | runs every attack and the bootstrap on all 6 target splits | 6.5 - 6.8 | saved targets and references, CPU | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/attacks_6splits.ipynb) |
| `diag_lira_tail.ipynb` | diagnoses LiRA with DP references on the non-DP targets | - | saved non-DP targets and all references, CPU | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/diag_lira_tail.ipynb) |
| `rmia_all_k.ipynb` | runs RMIA on the non-DP targets for every k from 1 to 8, with all reference subsets | - | saved non-DP targets and references, CPU | [Colab](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/rmia_all_k.ipynb) |

Suggested order: the three training notebooks (or download the finished models, 6.1), then `loss_threshold`, `rmia` and `lira`. The attack and comparison notebooks only read the saved `.npz` files, so they need no training and no GPU.

`train_dp_targets.ipynb` in detail: select a T4 GPU runtime and run all cells. It installs Opacus, mounts Google Drive, clones this repo, checks which models already exist, trains the missing ones, and finally checks the 24 output files against `configs/train_config.json` and `configs/splits.npz`.

- Set `OUT_DIR` in the configuration cell to the Drive folder where model files should be stored. Use the same folder for every notebook, so that the attack notebooks find the targets and references the training notebooks wrote (or the folders from 6.1).
- Training is resumable: existing files are skipped, so after a disconnect re-run the notebook from the top.
- The full log of each run is saved to `OUT_DIR/logs/`.

### 6.3 Train from the command line

Run from the repository root:

```bash
# one model
python -m src.train --role reference --setting eps8 --idx 0

# all 8 references for one setting
python -m src.train --role reference --setting nodp --all

# every setting, every index, for one role
python -m src.train --role reference --setting all --all
python -m src.train --role target --setting all --all
```

`--setting` is one of `nodp`, `eps1`, `eps2`, `eps4`, `eps8`, `all`. Use `--out-dir` to point at a shared folder (for example on Google Drive) and `--force` to overwrite an existing output. Reference indices run 0-7 and target split indices 0-5. In a Colab cell, put `!` in front of a single command, or use a `%%bash` cell for several.

### 6.4 Reproduce the full training grid (70 models)

The same grid can be trained with the three training notebooks of 6.2 (`train_references.ipynb`, `train_nodp_targets.ipynb`, `train_dp_targets.ipynb`).

```bash
OUT=/path/to/outputs     # on Colab, a folder on Drive, e.g. /content/drive/MyDrive/mia_outputs

# 40 references: 8 each for nodp, eps1, eps2, eps4, eps8
python -m src.train --role reference --setting all --all --out-dir $OUT

# 6 non-DP sanity targets
python -m src.train --role target --setting nodp --all --out-dir $OUT

# 24 DP targets: 6 splits for each epsilon (or run notebooks/train_dp_targets.ipynb)
for s in eps1 eps2 eps4 eps8; do
  python -m src.train --role target --setting $s --all --out-dir $OUT
done
```

Notes for anyone re-training:

- The training configuration is read from `configs/train_config.json` and must not be changed between models; every model in the grid uses the same one.
- Seeds follow from `seed_base` in the config: target split *i* uses `seed_base + i` and reference *j* uses `seed_base + 100 + j`.
- The training times recorded in the logs add up to about 2.3 hours on a T4 for all 70 models, not counting setup and data loading.
- Whether re-training reproduces the saved logits bit for bit (across runs, GPUs or library versions) has not been checked.

### 6.5 Run the loss-threshold baseline

Needs only the saved target files (CPU, no GPU). Notebook version: `notebooks/loss_threshold.ipynb` (6.2).

```bash
python -m src.run_loss_baseline --out-dir outputs --plot
```

- `--out-dir` is the folder that contains `targets/` (default `outputs`). `--results-dir` sets where `loss_baseline.csv` and, with `--plot`, `loss_baseline_roc.png` are written (default `results`).
- The CIFAR-10 labels are read through torchvision (downloaded into `data/` on first use). To skip the download, pass `--labels-npy` with a saved `.npy` of the 60,000 labels. The label order is assumed to be the 50,000 train images followed by the 10,000 test images; the script stops with an error if labels and logits do not match (for example if a non-DP target is not about 100% accurate on its own members).
- The audited records (P) are found automatically as the one array of 20,000 indices in `configs/splits.npz`. If that fails, the error lists the keys in the file and `--p-key` sets the right one.
- `--settings nodp eps8 ...` restricts the run, and `--n-boot` sets the number of bootstrap draws (default 1,000).
- Synthetic-data tests for the metrics, the loss attack and this runner are in `tests/` and need no models: `python -m pytest tests -q`.

### 6.6 Run offline RMIA

Needs only the saved target and reference files (CPU, no GPU). Notebook version: `notebooks/rmia.ipynb` (6.2). The full grid on 6 target splits took 59 s on Colab.

```bash
# full grid: 5 target settings x 5 reference settings x k in {1, 2, 4, 8}
python -m src.run_rmia --out-dir outputs --results-dir results

# positive control only: non-DP references against the non-DP targets
python -m src.run_rmia --out-dir outputs --results-dir results --target-settings nodp --ref-settings nodp --tag rmia_nodp

# sensitivity check: one fixed a for every reference setting
python -m src.run_rmia --out-dir outputs --results-dir results --a 0.3 --tag rmia_a0.3

# trimming check: the same run with the plain mean over references
python -m src.run_rmia --out-dir outputs --results-dir results --a 0.3 --trim 0 --tag rmia_a0.3_trim0
```

- `--draws` (default 5) random size-k subsets of the 8 references are drawn for each k (all combinations if fewer exist; k = 8 has one). The subsets are drawn once per k and reused for every reference setting and every target, so comparisons across settings are paired.
- The parameter `a` is tuned per reference setting by simulated attacks among its references and printed as a table; `--a 0.3` fixes it instead. Other options: `--gamma` (default 2), `--trim` (default 0.2, the official value; 0 is the plain mean), `--temperature`, `--no-transform-z` (plain reference mean for the population records, as in the paper's Algorithm 1), `--ks`, `--labels-npy`, `--p-key`, `--r-key`.
- Output files, prefixed by `--tag` (default `rmia`): `<tag>_runs.csv` (one row per run), `<tag>_summary.csv` (mean and standard deviation over runs for each target setting, reference setting and k) and `<tag>_tuned_a.csv`.
- Tests for the attack and the runner are in `tests/test_rmia.py` (`python -m pytest tests -q`).

### 6.7 Run offline LiRA

Needs only the saved target and reference files (CPU, no GPU). Notebook version: `notebooks/lira.ipynb` (6.2). The one-sided run on 6 target splits took 15 s on Colab (the two-sided run took 8 s on 3 splits).

```bash
# full grid, one-sided test (default)
python -m src.run_lira --out-dir outputs --results-dir results

# the score the official code computes (two-sided)
python -m src.run_lira --out-dir outputs --results-dir results --test two_sided --tag lira_two_sided

# positive control only: non-DP references against the non-DP targets
python -m src.run_lira --out-dir outputs --results-dir results --target-settings nodp --ref-settings nodp --tag lira_nodp
```

- The grid, the reference subsets (same function and seed) and the metrics are those of `src/run_rmia.py`, so LiRA and RMIA see exactly the same reference models and the comparison is paired.
- LiRA has no parameter to tune. Options: `--variance global|per_record` (per-record variance needs k >= 2, so k = 1 is skipped), `--center median|mean` (median as in the official code; identical to the mean for k <= 2), `--temperature`, `--ks`, `--draws`, `--labels-npy`, `--p-key`.
- Output files, prefixed by `--tag` (default `lira`): `<tag>_runs.csv` and `<tag>_summary.csv`, with the same columns as for RMIA plus the test, variance and center used.
- Tests are in `tests/test_lira.py` (`python -m pytest tests -q`).

### 6.8 Paired bootstrap of differences

Needs the saved target and reference files and the committed CSVs in `results/` (CPU, no GPU). Notebook version: `notebooks/compare.ipynb`. On 6 target splits it took about 55 minutes on Colab CPU.

```bash
python -m src.run_compare --out-dir outputs --results-dir results/compare
```

- Each of 1,000 resamples of the 20,000 audited records is shared by every attack, reference setting, k and target, so differences are paired.
- Before writing, the runner checks that its recomputed metrics match `lira_runs.csv`, `rmia_runs.csv`, `rmia_a0.3_runs.csv` and `loss_baseline.csv`.
- RMIA appears twice: `rmia_fixed` (a = 0.3, the default in the official code) and `rmia_tuned` (the tuned *a* of each reference setting). The choice of a = 0.3 as the main mismatch comparison was made after the point estimates were seen.
- Output: `compare_differences.csv` (one row per comparison and metric) and `compare_cells.csv` (each setting with its interval).
- The intervals cover sampling of the audited records for these trained models. They do not cover training randomness or the choice of targets, and there are many of them, so some will exclude zero by chance.

## 7. Progress so far

**Done**

- Fixed data splits and reference subsets generated, validated and committed.
- GroupNorm CNN and the shared training configuration chosen and frozen.
- Training and export pipeline (`src/train.py`) working for both non-DP and Opacus DP training, with achieved epsilon checked against the target.
- **All 70 models trained and saved:** 40 references (8 each at epsilon 1, 2, 4, 8 and no DP), 6 non-DP sanity targets, and 24 DP targets (epsilon 1, 2, 4, 8 x 6 splits).
- `src/metrics.py`, `src/logit_store.py`, the loss-threshold attack (`src/attacks/loss.py`) and its runner (`src/run_loss_baseline.py`) are written, with synthetic-data tests in `tests/`.
- The loss-threshold baseline was run on all 30 targets (6 non-DP, 24 DP); the built-in label-order check passed. Results are below.
- Offline RMIA (`src/attacks/rmia.py`, `src/run_rmia.py`, `tests/test_rmia.py`) is written and was run on all 30 targets against all 5 reference settings for k in {1, 2, 4, 8} (2,400 runs). Results are below.
- Offline LiRA (`src/attacks/lira.py`, `src/run_lira.py`, `tests/test_lira.py`) is written and was run on all 30 targets against all 5 reference settings for k in {1, 2, 4, 8} with the one-sided test (2,400 runs), and on the 15 targets of splits 0 - 2 with the official code's two-sided score (1,200 runs). Results are below.
- All 30 target files were checked after training: metadata and training configuration match `configs/train_config.json`, `train_mask` equals the member set in `configs/splits.npz`, logits have shape [60000, 10] and are finite, and each DP model's achieved epsilon is at or just below the target.
- The paired bootstrap of differences (`src/run_compare.py`) was run with 1,000 resamples on all three attacks and the loss baseline; results are at the end of this section and in `results/compare/`.

**Training results.** Summary of the training logs of all 70 runs, as recorded in each model's metadata. Ranges are min - max over the runs in the row. The gap column is accuracy on the model's own training members minus accuracy on the records of P it never trained on, in percentage points.

Targets:

| Setting | Runs | Achieved epsilon | Noise multiplier | Test accuracy (Z) | Accuracy on own members | Accuracy on P non-members | Gap (points) | Time per model (T4) |
|---------|------|------------------|------------------|-------------------|-------------------------|---------------------------|--------------|---------------------|
| No DP | 6 | n/a | n/a | 0.663 - 0.688 | 1.000 | 0.660 - 0.697 | 30.3 - 34.0 | 57 - 64 s |
| eps 8 | 6 | 7.992 | 1.252 | 0.521 - 0.536 | 0.554 - 0.577 | 0.517 - 0.539 | 2.9 - 4.7 | 131 - 136 s |
| eps 4 | 6 | 3.993 | 2.012 | 0.465 - 0.489 | 0.493 - 0.517 | 0.466 - 0.489 | 2.1 - 4.7 | 130 - 136 s |
| eps 2 | 6 | 1.994 | 3.535 | 0.391 - 0.400 | 0.405 - 0.420 | 0.388 - 0.399 | 1.1 - 2.7 | 130 - 136 s |
| eps 1 | 6 | 0.995 | 6.523 | 0.266 - 0.282 | 0.274 - 0.291 | 0.268 - 0.280 | -0.1 - 1.1 | 130 - 134 s |

References:

| Setting | Runs | Achieved epsilon | Noise multiplier | Test accuracy (Z) | Accuracy on own members | Accuracy on P non-members | Gap (points) | Time per model (T4) |
|---------|------|------------------|------------------|-------------------|-------------------------|---------------------------|--------------|---------------------|
| No DP | 8 | n/a | n/a | 0.666 - 0.700 | 1.000 | 0.666 - 0.696 | 30.4 - 33.4 | 63 - 64 s |
| eps 8 | 8 | 7.992 | 1.252 | 0.524 - 0.549 | 0.555 - 0.585 | 0.519 - 0.550 | 3.1 - 4.3 | 136 - 137 s |
| eps 4 | 8 | 3.993 | 2.012 | 0.475 - 0.499 | 0.500 - 0.532 | 0.474 - 0.497 | 2.5 - 3.7 | 135 - 136 s |
| eps 2 | 8 | 1.994 | 3.535 | 0.389 - 0.416 | 0.406 - 0.428 | 0.384 - 0.415 | 0.8 - 2.3 | 135 - 136 s |
| eps 1 | 8 | 0.995 | 6.523 | 0.254 - 0.289 | 0.264 - 0.304 | 0.258 - 0.283 | 0.0 - 2.1 | 131 - 135 s |

What this shows, and what it does not:

- The accounting works: the achieved epsilon lands within about 1% below the requested value in every DP run, and the noise multiplier is the same for every model at a given epsilon.
- Non-DP models memorize their training data completely (100% accuracy on their own members in all 14 non-DP runs, final training loss of order 0.001 or lower in the logs checked) while reaching about 66 - 70% on unseen data. This large gap is why a strong membership signal is expected on the non-DP targets.
- As epsilon decreases, accuracy drops sharply and the member / non-member gap shrinks, from about 3 - 5 points at epsilon 8 to about one point or less in most models at epsilon 1. The DP targets fall in the same range as the references at each epsilon, with some spread between splits and seeds.
- **The gap is only a proxy.** With 10,000 members and 10,000 non-members per target, a rough binomial estimate puts the sampling noise on the gap at about 0.6 - 0.7 points, so at epsilon 1 (and for some epsilon 2 models) it cannot be told apart from zero. Whether the attacks succeed, and how mismatch changes that, is the actual experiment (below).

**Loss-threshold baseline results.** The baseline was run on all 30 targets (6 per setting). Scores are computed on the 20,000 audited records of P; a record's member label is whether that target trained on it. Ranges are min - max over the 6 target splits of each setting. Per-target values with 95% bootstrap confidence intervals (resampling records, 1,000 draws) are in `loss_baseline.csv`. A random scorer gets TPR equal to the FPR (0.01 and 0.001 here).

| Setting | AUC | TPR at 1% FPR | TPR at 0.1% FPR |
|---------|-----|---------------|-----------------|
| No DP | 0.7321 - 0.7677 | 0.0096 - 0.0130 | 0.0001 - 0.0015 |
| eps 8 | 0.5196 - 0.5304 | 0.0096 - 0.0142 | 0.0006 - 0.0016 |
| eps 4 | 0.5141 - 0.5282 | 0.0082 - 0.0127 | 0.0007 - 0.0020 |
| eps 2 | 0.5114 - 0.5197 | 0.0087 - 0.0139 | 0.0012 - 0.0021 |
| eps 1 | 0.5025 - 0.5101 | 0.0067 - 0.0130 | 0.0002 - 0.0028 |

What this shows, and what it does not:

- On the non-DP targets the loss baseline separates members from non-members on average: AUC 0.73 - 0.77, with the lower end of every per-target 95% interval above 0.72.
- It does not do so at the low-FPR end: TPR at 1% FPR is 0.0096 - 0.0130 and TPR at 0.1% FPR is 0.0001 - 0.0015, about what a random scorer would give. So for the primary metric TPR at 1% FPR, the non-DP positive control is not met by this baseline.
- Diagnostic on one non-DP target (split 0): among the audited records with the lowest loss, the fraction that are members is 0.540 (lowest 1%), 0.541 (5%), 0.560 (10%), 0.608 (25%) and 0.674 (50%), against 0.5 over all records. Even the lowest-loss records are only slightly more likely to be members than not. A plausible reason is that many non-members also get very low loss, but this was not tested directly, and the diagnostic was run on this one target only.
- On the DP targets the AUC decreases with epsilon, from 0.5196 - 0.5304 at epsilon 8 to 0.5025 - 0.5101 at epsilon 1. At epsilon 1 the per-target 95% interval includes 0.5 for 5 of the 6 targets (the sixth has a lower end of 0.501); at epsilon 2, 4 and 8 it is above 0.5 for every target.
- On the DP targets, TPR at 1% FPR (0.0067 - 0.0142) stays close to the 0.01 of a random scorer, with no consistent trend with epsilon. A rough estimate of the sampling noise at this threshold is about 0.001 - 0.0015.
- This is the only one of the three attacks that uses no reference models. These results say nothing about LiRA or RMIA, and a near-chance result is not evidence of privacy (section 9).

**Offline RMIA results.** Each cell is the mean over runs of 6 targets x up to 5 random reference subsets of size k (k = 8 has one subset, so 6 runs); the number in brackets is the standard deviation over those runs. It mixes variation across targets and across reference subsets and is not a confidence interval. gamma = 2. The parameter *a* was tuned per reference setting: 0 for no DP, 0.9 for epsilon 8, 0.9 for epsilon 4, 0.8 for epsilon 2 and 0.4 for epsilon 1 (it depends on the references only, so adding targets does not change it). The full grid (all 100 target x reference x k cells and the 2,400 individual runs) is in `rmia_summary.csv` and `rmia_runs.csv`. A random scorer gets TPR 0.01 at 1% FPR and 0.001 at 0.1% FPR.

Matched references (reference setting = target setting), AUC:

| Setting | k = 1 | k = 2 | k = 4 | k = 8 |
|---------|-------|-------|-------|-------|
| No DP | 0.7936 (0.0078) | 0.7967 (0.0078) | 0.7986 (0.0077) | 0.8051 (0.0084) |
| eps 8 | 0.5365 (0.0035) | 0.5394 (0.0038) | 0.5411 (0.0038) | 0.5425 (0.0040) |
| eps 4 | 0.5280 (0.0045) | 0.5294 (0.0043) | 0.5308 (0.0044) | 0.5321 (0.0044) |
| eps 2 | 0.5186 (0.0034) | 0.5197 (0.0029) | 0.5195 (0.0028) | 0.5205 (0.0031) |
| eps 1 | 0.5063 (0.0032) | 0.5064 (0.0030) | 0.5065 (0.0032) | 0.5066 (0.0034) |

Matched references, TPR at 1% FPR:

| Setting | k = 1 | k = 2 | k = 4 | k = 8 |
|---------|-------|-------|-------|-------|
| No DP | 0.1440 (0.0100) | 0.1344 (0.0065) | 0.1308 (0.0052) | 0.1512 (0.0059) |
| eps 8 | 0.0136 (0.0017) | 0.0132 (0.0017) | 0.0143 (0.0013) | 0.0143 (0.0019) |
| eps 4 | 0.0124 (0.0018) | 0.0133 (0.0018) | 0.0141 (0.0026) | 0.0146 (0.0030) |
| eps 2 | 0.0116 (0.0018) | 0.0118 (0.0018) | 0.0122 (0.0013) | 0.0125 (0.0023) |
| eps 1 | 0.0105 (0.0013) | 0.0103 (0.0015) | 0.0110 (0.0015) | 0.0109 (0.0023) |

Non-DP targets, by reference setting (AUC / TPR at 1% FPR):

| Reference setting | k = 1 | k = 4 |
|-------------------|-------|-------|
| No DP (matched) | 0.7936 / 0.1440 | 0.7986 / 0.1308 |
| eps 8 | 0.7168 / 0.0683 | 0.7290 / 0.0758 |
| eps 4 | 0.7090 / 0.0623 | 0.7244 / 0.0686 |
| eps 2 | 0.7117 / 0.0538 | 0.7279 / 0.0571 |
| eps 1 | 0.7281 / 0.0418 | 0.7454 / 0.0481 |

DP targets by reference setting, AUC at k = 4 (rows: target setting, columns: reference setting):

| Target | No DP refs | eps 8 refs | eps 4 refs | eps 2 refs | eps 1 refs |
|--------|-----------|-----------|-----------|-----------|-----------|
| eps 8 | 0.5290 | 0.5411 | 0.5390 | 0.5341 | 0.5277 |
| eps 4 | 0.5239 | 0.5310 | 0.5308 | 0.5285 | 0.5233 |
| eps 2 | 0.5160 | 0.5200 | 0.5205 | 0.5195 | 0.5162 |
| eps 1 | 0.5063 | 0.5071 | 0.5070 | 0.5072 | 0.5065 |

Tuning of *a* (mean AUC of the simulated attacks among the references, over the grid a = 0, 0.1, ..., 1): for non-DP references the AUC falls steadily from 0.7891 at a = 0 to 0.6930 at a = 1, so the best value is at the edge of the grid; for DP references the curves are almost flat (epsilon 8: 0.5321 - 0.5366, epsilon 4: 0.5262 - 0.5290, epsilon 2: 0.5154 - 0.5174, epsilon 1: 0.5061 - 0.5084), so the chosen *a* is close to arbitrary there.

**Sensitivity to *a*.** The grid was rerun with one fixed *a* for every reference setting (`--a 0` and `--a 0.3`, files `rmia_a0_*.csv` and `rmia_a0.3_*.csv`); "tuned" is the grid above. The tables show k = 1 and k = 4; all k are in the CSV files. Non-DP targets, by reference setting, AUC:

| Reference setting | tuned, k = 1 | a = 0, k = 1 | a = 0.3, k = 1 | tuned, k = 4 | a = 0, k = 4 | a = 0.3, k = 4 |
|-------------------|------|------|------|------|------|------|
| No DP (matched) | 0.7936 | 0.7936 | 0.7841 | 0.7986 | 0.7986 | 0.7882 |
| eps 8 | 0.7168 | 0.7639 | 0.7517 | 0.7290 | 0.7723 | 0.7603 |
| eps 4 | 0.7090 | 0.7580 | 0.7456 | 0.7244 | 0.7688 | 0.7565 |
| eps 2 | 0.7117 | 0.7519 | 0.7393 | 0.7279 | 0.7658 | 0.7533 |
| eps 1 | 0.7281 | 0.7452 | 0.7326 | 0.7454 | 0.7622 | 0.7498 |

Non-DP targets, TPR at 1% FPR:

| Reference setting | tuned, k = 1 | a = 0, k = 1 | a = 0.3, k = 1 | tuned, k = 4 | a = 0, k = 4 | a = 0.3, k = 4 |
|-------------------|------|------|------|------|------|------|
| No DP (matched) | 0.1440 | 0.1440 | 0.1378 | 0.1308 | 0.1308 | 0.1210 |
| eps 8 | 0.0683 | 0.0880 | 0.0849 | 0.0758 | 0.1058 | 0.0992 |
| eps 4 | 0.0623 | 0.0756 | 0.0746 | 0.0686 | 0.0952 | 0.0897 |
| eps 2 | 0.0538 | 0.0561 | 0.0583 | 0.0571 | 0.0704 | 0.0674 |
| eps 1 | 0.0418 | 0.0392 | 0.0419 | 0.0481 | 0.0491 | 0.0493 |

DP targets, AUC at k = 4, matched references against non-DP references (the tuned *a* for non-DP references is 0, so their tuned and a = 0 columns are equal):

| Target | matched, tuned | matched, a = 0 | matched, a = 0.3 | non-DP refs, tuned (= a = 0) | non-DP refs, a = 0.3 |
|--------|------|------|------|------|------|
| eps 8 | 0.5411 | 0.5329 | 0.5348 | 0.5290 | 0.5298 |
| eps 4 | 0.5308 | 0.5254 | 0.5266 | 0.5239 | 0.5245 |
| eps 2 | 0.5195 | 0.5165 | 0.5174 | 0.5160 | 0.5165 |
| eps 1 | 0.5065 | 0.5061 | 0.5064 | 0.5063 | 0.5065 |

Ties at the 1% FPR threshold: on one non-DP target (split 0, matched references, a = 0) only 1 - 3 non-members share the score at the threshold for k = 1, 2, 4 and 8, and counting them changes TPR by at most 0.0006 (the metric equals the strict-threshold value). Although the scores take few distinct values (about 2,800 - 3,300 among 20,000 records), ties do not matter at this operating point.

What this shows, and what it does not:

- **The positive control is met.** On the non-DP targets with matched references RMIA reaches AUC 0.79 - 0.81 and TPR at 1% FPR 0.131 - 0.151, against 0.73 - 0.77 and 0.0096 - 0.0130 for the loss baseline on the same targets. TPR at 0.1% FPR is 0.025 at k = 1 and 0.068 at k = 8 (loss baseline: 0.0001 - 0.0015). The attack code therefore finds a strong signal where one exists.
- **Effect of k.** AUC rises slightly with k for matched references (no DP: 0.7936 at k = 1, 0.8051 at k = 8; epsilon 8: 0.5365 to 0.5425; epsilon 4: 0.5280 to 0.5321) and changes very little at epsilon 2 and 1 (the paired bootstrap below finds a rise of about 0.002 at epsilon 2 and none at epsilon 1). For the non-DP targets TPR at 1% FPR is not monotone in k (0.144, 0.134, 0.131, 0.151 at k = 1, 2, 4, 8 on the subsets of this grid); see the all-k check below.
- **DP targets, matched references.** AUC is above 0.5 at every epsilon (0.5365 - 0.5425 at epsilon 8, 0.5280 - 0.5321 at epsilon 4, 0.5186 - 0.5205 at epsilon 2, 0.5063 - 0.5066 at epsilon 1). TPR at 1% FPR (0.0103 - 0.0146) and at 0.1% FPR (0.0008 - 0.0017) are only slightly above the random-scorer values. The paired bootstrap below shows that the TPR at 1% FPR is nevertheless above 0.01 at epsilon 2, 4 and 8.
- **Compared with the loss baseline** (matched references, k = 1, against the mean of the 6 per-target loss AUCs, about 0.747 for no DP and about 0.525, 0.521, 0.515 and 0.506 for epsilon 8, 4, 2 and 1): RMIA is higher by about 0.047 for no DP, 0.012 at epsilon 8, 0.007 at epsilon 4, 0.004 at epsilon 2 and 0.001 at epsilon 1. In the paired bootstrap the AUC difference is above zero for all five settings, but at epsilon 1 only just, so it is treated as inconclusive there.
- **Reference mismatch, non-DP targets.** With the tuned *a*, any DP reference setting lowers the AUC (k = 1: from 0.7936 to 0.7090 - 0.7281) and TPR at 1% FPR (from 0.144 to 0.042 - 0.068). Under the tuned *a* the AUC is not monotone in the reference epsilon (epsilon 1 references 0.7281, above epsilon 4 and 2 at 0.7090 and 0.7117), but with a fixed *a* it is at k = 1 and 4: for a = 0 it falls with the reference epsilon (k = 1: 0.7639, 0.7580, 0.7519, 0.7452 for epsilon 8, 4, 2, 1), and likewise for a = 0.3. So the non-monotone pattern comes from the per-setting *a*. The mismatch penalty is also smaller with a fixed *a* (k = 1, a = 0: AUC 0.7452 - 0.7639 against 0.7936 for matched references). TPR at 1% FPR still falls with mismatch and with the reference epsilon (a = 0, k = 1: 0.0880, 0.0756, 0.0561, 0.0392 for epsilon 8, 4, 2, 1). The *a* tuned on DP references (0.9, 0.9, 0.8, 0.4) transfers poorly to non-DP targets: a = 0 gives a higher AUC than the tuned value for every DP reference setting at k = 1 and 4. Tuning on the attacker's own references is part of the attack as run here, so the tuned results show what such an attacker obtains, and the fixed-*a* results show the effect of the references alone.
- **Reference mismatch, DP targets.** The differences between reference settings are small. At epsilon 8 the matched references are best at k = 4 (0.5411, against 0.5277 - 0.5390 for the others). At epsilon 4 and 2 the epsilon 8 references (0.5310 and 0.5200) are as good as the matched ones (0.5308 and 0.5195), within the spread across runs (standard deviations 0.002 - 0.006 in these rows), while the non-DP and epsilon 1 references are lower by about 0.003 - 0.008. At epsilon 1 all five reference settings give 0.5063 - 0.5072. These differences depend on *a*: with a fixed *a* the advantage of matched over non-DP references at k = 4 is at most 0.005 (epsilon 8: 0.004 for a = 0 and 0.005 for a = 0.3; epsilon 4: 0.002 for both; epsilon 2 and 1: 0.001 or less), against 0.012, 0.007, 0.004 and none with the tuned *a*. A large part of the matched-reference advantage in the tuned grid therefore comes from the larger tuned *a*. Part remains with a fixed *a*: at a = 0.3 and k = 4 the matched references still beat the epsilon 1 references on the epsilon 8 and 4 targets (by 0.007 and 0.004), with intervals above zero.
- RMIA's TPR at low FPR is only slightly above chance on the DP targets. LiRA is reported separately below, and a weak attack result is not evidence of privacy (section 9).

**RMIA TPR across all k** (`notebooks/rmia_all_k.ipynb`). Non-DP targets, matched references, a = 0, 6 splits, every subset of the 8 references for k = 1 to 8 (255 subsets). The 96 committed runs among them are reproduced exactly. Values are TPR at 1% FPR, averaged over subsets and splits.

| k | subsets | trimmed mean [95% interval] | plain mean | main grid (5 drawn subsets, 1 at k = 8) |
|---|---|---|---|---|
| 1 | 8 | 0.1411 [0.1362, 0.1452] | 0.1411 | 0.1440 |
| 2 | 28 | 0.1354 [0.1310, 0.1398] | 0.1354 | 0.1344 |
| 3 | 56 | 0.1315 [0.1269, 0.1362] | 0.1315 | - |
| 4 | 70 | 0.1318 [0.1269, 0.1369] | 0.1318 | 0.1308 |
| 5 | 56 | 0.1523 [0.1466, 0.1579] | 0.1416 | - |
| 6 | 28 | 0.1508 [0.1451, 0.1565] | 0.1475 | - |
| 7 | 8 | 0.1502 [0.1442, 0.1561] | 0.1496 | - |
| 8 | 1 | 0.1512 [0.1444, 0.1573] | 0.1502 | 0.1512 |

- **The dip holds for these references, but is smaller than in the main grid.** k = 4 minus k = 1 is -0.0092 [-0.0129, -0.0051] (main grid: -0.013), and it is negative on 5 of the 6 splits. A single reference gives 0.133 - 0.149 depending on which one is used, a wider range than the dip.
- **The rise is mostly one step at k = 5** (k = 5 minus k = 4: +0.0205 [+0.0181, +0.0226]), which is where the 20% trimmed mean starts to remove references. About half of the step comes from trimming: with the plain mean it is +0.0098, and the curve then keeps rising to 0.1502 at k = 8. The plain-mean values have no intervals.
- **Overall,** k = 8 minus k = 4 is +0.0194 [+0.0161, +0.0220] (higher on all 6 splits) and k = 8 minus k = 1 is +0.0102 [+0.0048, +0.0155].
- **Ties and the comparison with Z are not the cause.** Ranking records by `p_target / Pr(x)` directly differs from the RMIA score by at most 0.0003 at every k.
- **The mechanism is not known.** The intervals resample audited records only, and all subsets come from the same 8 references.

At k = 1 the 5 references drawn for the main grid give 0.1440, against 0.1411 for all 8. The bootstrap intervals elsewhere in this section do not include this source of variation, so small differences that involve k = 1 should be read with caution.

**The grid with all subsets.** The full tuned-*a* RMIA grid was rerun with every subset at k = 1, 2, 4, 8 (`results/rmia_grid_allk_*.csv`). Across all 100 cells, mean AUC differs from the main tables by at most 0.0011 and mean TPR at 1% FPR by at most 0.0029 (the largest TPR difference is non-DP, matched, k = 1), and the point estimates support the same conclusions. On the non-DP targets the TPR mismatch penalty changes from k = 1 to k = 8 by -0.0016 to +0.0035 (main grid: -0.0035 to +0.0010), so there is still no clear change. The bootstrap intervals were not recomputed, and the a = 0.3 runs have not been repeated with all subsets.

**Offline LiRA results.** Same layout as for RMIA: each cell is the mean over runs of 6 targets x up to 5 random reference subsets of size k (k = 8: one subset, 6 runs), the number in brackets is the standard deviation over those runs, and it is not a confidence interval. LiRA and RMIA used the same reference subsets. Unless stated, the test is the one-sided one (the default); the official code's two-sided score is called "two-sided" below. LiRA has no parameter to tune. The full grids are in `lira_summary.csv` (2,400 runs in `lira_runs.csv`) and `lira_two_sided_summary.csv` (splits 0 - 2 only, 1,200 runs).

Matched references (reference setting = target setting), one-sided, AUC:

| Setting | k = 1 | k = 2 | k = 4 | k = 8 |
|---------|-------|-------|-------|-------|
| No DP | 0.7423 (0.0136) | 0.7698 (0.0134) | 0.7825 (0.0141) | 0.7933 (0.0149) |
| eps 8 | 0.5389 (0.0042) | 0.5447 (0.0042) | 0.5480 (0.0047) | 0.5510 (0.0052) |
| eps 4 | 0.5285 (0.0050) | 0.5330 (0.0051) | 0.5350 (0.0052) | 0.5374 (0.0059) |
| eps 2 | 0.5175 (0.0041) | 0.5211 (0.0035) | 0.5215 (0.0040) | 0.5238 (0.0036) |
| eps 1 | 0.5061 (0.0040) | 0.5073 (0.0032) | 0.5078 (0.0038) | 0.5082 (0.0040) |

Matched references, one-sided, TPR at 1% FPR:

| Setting | k = 1 | k = 2 | k = 4 | k = 8 |
|---------|-------|-------|-------|-------|
| No DP | 0.0911 (0.0103) | 0.1172 (0.0144) | 0.1343 (0.0156) | 0.1508 (0.0171) |
| eps 8 | 0.0143 (0.0019) | 0.0144 (0.0016) | 0.0148 (0.0011) | 0.0152 (0.0009) |
| eps 4 | 0.0131 (0.0013) | 0.0139 (0.0013) | 0.0147 (0.0018) | 0.0144 (0.0013) |
| eps 2 | 0.0118 (0.0019) | 0.0119 (0.0017) | 0.0120 (0.0019) | 0.0120 (0.0018) |
| eps 1 | 0.0107 (0.0020) | 0.0104 (0.0019) | 0.0110 (0.0022) | 0.0108 (0.0018) |

Non-DP targets, matched references, RMIA (tuned *a*, which is 0 for non-DP references) against LiRA (one-sided):

| k | AUC RMIA | AUC LiRA | TPR 1% RMIA | TPR 1% LiRA | TPR 0.1% RMIA | TPR 0.1% LiRA |
|---|----------|----------|-------------|-------------|---------------|---------------|
| 1 | 0.7936 | 0.7423 | 0.1440 | 0.0911 | 0.0247 | 0.0231 |
| 2 | 0.7967 | 0.7698 | 0.1344 | 0.1172 | 0.0502 | 0.0317 |
| 4 | 0.7986 | 0.7825 | 0.1308 | 0.1343 | 0.0592 | 0.0385 |
| 8 | 0.8051 | 0.7933 | 0.1512 | 0.1508 | 0.0680 | 0.0472 |

Non-DP targets, by reference setting, one-sided (AUC / TPR at 1% FPR):

| Reference setting | k = 1 | k = 4 |
|-------------------|-------|-------|
| No DP (matched) | 0.7423 / 0.0911 | 0.7825 / 0.1343 |
| eps 8 | 0.7840 / 0.0187 | 0.7947 / 0.0187 |
| eps 4 | 0.7774 / 0.0166 | 0.7886 / 0.0160 |
| eps 2 | 0.7680 / 0.0130 | 0.7756 / 0.0127 |
| eps 1 | 0.7556 / 0.0114 | 0.7592 / 0.0114 |

DP targets by reference setting, one-sided, AUC at k = 4 (rows: target setting, columns: reference setting):

| Target | No DP refs | eps 8 refs | eps 4 refs | eps 2 refs | eps 1 refs |
|--------|-----------|-----------|-----------|-----------|-----------|
| eps 8 | 0.5195 | 0.5480 | 0.5462 | 0.5384 | 0.5295 |
| eps 4 | 0.5153 | 0.5341 | 0.5350 | 0.5326 | 0.5252 |
| eps 2 | 0.5091 | 0.5168 | 0.5183 | 0.5215 | 0.5188 |
| eps 1 | 0.5042 | 0.5049 | 0.5050 | 0.5061 | 0.5078 |

What this shows, and what it does not:

- **The positive control is met.** On the non-DP targets with matched references the one-sided test reaches AUC 0.7423 (k = 1) to 0.7933 (k = 8), TPR at 1% FPR 0.0911 to 0.1508 and TPR at 0.1% FPR 0.0231 to 0.0472, against 0.0096 - 0.0130 and 0.0001 - 0.0015 for the loss baseline. All three rise steadily with k, unlike RMIA's TPR at 1% FPR.
- **LiRA against RMIA, non-DP targets, matched references (RMIA with tuned *a*, which is 0 here).** RMIA has the higher AUC at every k (by 0.051, 0.027, 0.016 and 0.012 at k = 1, 2, 4, 8), and all four intervals are above zero. At 1% FPR, RMIA is higher at k = 1 and 2; at k = 4 and 8 the two cannot be told apart. With a = 0.3 the AUC advantage of RMIA holds at k = 1, 2 and 4 but not at k = 8, and LiRA has the higher TPR at k = 4 and 8.
- **The official code's two-sided score is much weaker (splits 0 - 2 only).** On the non-DP targets with matched references its AUC is 0.6133 - 0.6657 and its TPR at 1% FPR 0.0596 - 0.0881 (k = 1 to 8), below the one-sided test and, for the AUC, below the loss baseline. On DP targets with matched references it is at chance (AUC 0.4992 - 0.5036) and with non-DP references it is below 0.5 (0.4833 - 0.4962 across epsilon 8 to 1), which is consistent with a score that treats a lower-than-expected confidence as evidence of membership. The RMIA paper also notes that offline LiRA run with the authors' code is much weaker than reported in the LiRA paper.
- **Non-DP targets with DP references (one-sided).** At k = 1 every DP reference setting gives a higher AUC than the matched references (0.7556 - 0.7840 against 0.7423), and the AUC falls with the reference epsilon (0.7840, 0.7774, 0.7680, 0.7556 for epsilon 8, 4, 2, 1). The advantage shrinks as k grows: at k = 4 only the epsilon 8 and 4 references stay above the matched ones (0.7947 and 0.7886 against 0.7825), and at k = 8 neither is clearly above (epsilon 8: cannot be told apart; epsilon 4: below). TPR at 1% FPR collapses at every k (k = 1: 0.0187, 0.0166, 0.0130, 0.0114 against 0.0911 matched), towards the 0.011 of the loss baseline. For the primary metric, TPR at 1% FPR, DP references therefore hurt LiRA badly, while the AUC says the opposite at small k. The diagnostic below explains part of this disagreement, not all of it.
- **DP targets, matched references (one-sided).** AUC is above 0.5 at every epsilon and rises with k (epsilon 8: 0.5389 to 0.5510; epsilon 4: 0.5285 to 0.5374; epsilon 2: 0.5175 to 0.5238; epsilon 1: 0.5061 to 0.5082). TPR at 1% FPR (0.0104 - 0.0152) and at 0.1% FPR (0.0010 - 0.0018) are only slightly above the random-scorer values (see the paired bootstrap below).
- **DP targets, reference mismatch (one-sided).** At k = 4 the matched references have the highest mean AUC for every DP target setting (table above), and the AUC falls as the references get farther from the target (epsilon 8 targets: 0.5480, 0.5462, 0.5384, 0.5295, 0.5195 for epsilon 8, 4, 2, 1 and non-DP references). At epsilon 4 the lead over epsilon 8 references cannot be told apart from zero, and at epsilon 1 no lead can. With non-DP references LiRA's mean AUC (epsilon 8: 0.5167 - 0.5205; epsilon 4: 0.5134 - 0.5160; epsilon 2: 0.5082 - 0.5094) is slightly below the loss baseline (about 0.525, 0.521 and 0.515), by 0.004 - 0.008; several of these intervals only just exclude zero. It is also below RMIA with the same references at epsilon 8, 4 and 2 at every k (by about 0.007 - 0.011).
- **LiRA against RMIA, DP targets, matched references (RMIA with tuned *a*).** At epsilon 8 LiRA has the higher AUC (by 0.002 at k = 1, only just above zero, and 0.008 at k = 8). At epsilon 4 it is higher from k = 2 (0.005 at k = 8). At epsilon 2 it is higher only at k = 8 (0.003), and at epsilon 1 the two cannot be told apart. TPR at 1% FPR differs by about 0.001 at most.
- A weak result at low FPR is not evidence of privacy (section 9).

**Why AUC and TPR at 1% FPR disagree with DP references** (diagnostic, `notebooks/diag_lira_tail.ipynb`). With a global variance, one-sided LiRA ranks records by `phi_target - c * mu_ref` with c = 1, where `phi` is the logit-scaled confidence and `mu_ref` the median over the references. The diagnostic reproduces the committed LiRA runs exactly on the non-DP targets. All numbers below are for those targets, 6 splits, and are point estimates without intervals.

- **Scale.** DP references spread much less than the target. The interquartile range of `phi` is 11.69 for target non-members, 11.64 for non-DP references, 5.27 for epsilon 8 and 2.33 for epsilon 1.
- **Top of the ranking (k = 8).** Of the records above the 1% FPR threshold, the share that is also in the same-sized top set by target confidence alone is 0.07 with non-DP references, 0.44 with epsilon 8 and 0.81 with epsilon 1. With epsilon 1 references TPR at 1% FPR is 0.0113, against 0.0110 for target confidence alone (c = 0).
- **Larger weight on the references (k = 8).** Over the tested values of c, TPR at 1% FPR rises to at most 0.071 with epsilon 8 references (c = 3) and 0.032 with epsilon 1 (c = 8), still far below 0.151 for matched references. For every DP setting the AUC peaks at a smaller c than the TPR does. Choosing c uses membership labels, so this is not an attack.
- **Rescaling without labels (k = 8).** Mapping the quantiles of `mu_ref` on Z onto the quantiles of the target's `phi` on Z is something an attacker with query access could do:

| References | TPR at 1% FPR, raw | rescaled | AUC, raw | rescaled |
|---|---|---|---|---|
| No DP (matched) | 0.1508 | 0.1570 | 0.7933 | 0.7679 |
| eps 8 | 0.0177 | 0.0788 | 0.7957 | 0.7364 |
| eps 4 | 0.0151 | 0.0666 | 0.7900 | 0.7307 |
| eps 2 | 0.0126 | 0.0471 | 0.7773 | 0.7222 |
| eps 1 | 0.0113 | 0.0304 | 0.7602 | 0.7023 |

  TPR rises on all 6 splits for every DP setting. The AUC advantage of DP references disappears: after rescaling they are below matched references and below target confidence alone (0.747).
- **Ordering of records (k = 8).** The rank correlation between `mu_ref` and the target's `phi` on non-members falls from 0.770 (non-DP references) to 0.635, 0.606, 0.542 and 0.408 (epsilon 8, 4, 2, 1).

**Reading.** The mismatch in scale accounts for part of the low TPR: with c = 1, DP references barely correct the records the target is most confident about. It is not the whole explanation, since rescaled DP references still reach at most 0.079 against 0.151 for matched ones. The lower rank correlations suggest that DP references also order records differently, but this diagnostic does not show how much of the remaining gap that causes.

**Paired bootstrap results.** 1,000 resamples of the 20,000 audited records, shared by every attack, setting and target split (section 6.8). The full tables are in `results/compare/`. "Above zero" means the whole 95% interval is above zero. The runner reproduced the committed per-run metrics before writing. An interval that only just clears zero should be treated as inconclusive, and with thousands of intervals some exclude zero by chance.

*Low FPR on the DP targets, matched references.* TPR at 1% FPR of a random scorer is 0.01.

| Target | TPR at 1% FPR (all attacks, all k) | Intervals entirely above 0.01 |
|---|---|---|
| eps 8 | 0.0132 - 0.0153 | 12 of 12 |
| eps 4 | 0.0124 - 0.0147 | 12 of 12 |
| eps 2 | 0.0116 - 0.0132 | 12 of 12 |
| eps 1 | 0.0102 - 0.0110 | 3 of 12 |

The 12 cells are LiRA, RMIA (a = 0.3) and RMIA (tuned) at k = 1, 2, 4, 8. The signal at epsilon 2 - 8 is real but small. Matched LiRA also beats the loss baseline in TPR at 1% FPR at epsilon 8 and 4 (by about 0.002 - 0.004), but not at epsilon 2 or 1.

*Do more references reduce the mismatch penalty?* The penalty is the metric with matched references minus the metric with mismatched references. The table gives its change from k = 1 to k = 8. A positive value means the matched references gained more from the extra references; a negative value means the mismatched ones gained more.

| Attack | Non-DP targets, TPR at 1% FPR | Non-DP targets, AUC | DP targets |
|---|---|---|---|
| LiRA | +0.060 to +0.061 (all 4 above zero) | +0.038 to +0.046 (all 4 above zero) | TPR: no detectable change (16 of 16). AUC: up in 13 of 16, down in none |
| RMIA, a = 0.3 | -0.018 to -0.010 (all 4 below zero) | -0.014 to +0.002 (1 above zero, 2 below, 1 includes it) | TPR: no detectable change (16 of 16). AUC: changes of 0.002 or less |

- For LiRA the answer is no. For RMIA it is partly, on the non-DP targets: with a = 0.3 the TPR penalty shrinks but stays between 0.037 and 0.086 at k = 8. With the tuned *a* no change in the penalty can be detected.
- On the non-DP targets LiRA's AUC penalty at k = 1 is negative (mismatched references do better), so its positive change means that this early advantage disappears or reverses.
- More references often help a mismatched attacker too. The statement above is about the gap between matched and mismatched references.
- a = 0.3 was chosen as the main RMIA comparison after the point estimates had been seen, so the RMIA result above depends on that choice. With the tuned *a* the TPR penalty on the non-DP targets changes by -0.0035 to +0.0010 from k = 1 to k = 8, and all four intervals include zero.

**Trimming check.** This check was run on splits 0 - 2 only. RMIA's 20% trimmed mean removes a reference only at k = 8, so it could have explained why TPR at 1% FPR recovers there. It does not. Non-DP targets of splits 0 - 2, matched references, a = 0.3:

| | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| Trimmed mean (0.2) | 0.1387 | 0.1250 | 0.1180 | 0.1345 |
| Plain mean | 0.1387 | 0.1250 | 0.1180 | 0.1334 |

At k = 8 on the non-DP targets, the choice of mean moves the mismatch penalty by at most 0.006 in AUC and 0.003 in TPR at 1% FPR, and the TPR penalty still shrinks from k = 1 without trimming. These are point estimates from splits 0 - 2 of `rmia_a0.3_runs.csv` and from `rmia_a0.3_trim0_runs.csv`.

**From 3 to 6 target splits.** The runs of splits 0 - 2 were reproduced exactly (largest difference 0) before the new tables replaced the 3-split ones. On the new splits 3 - 5 the main patterns appear again: both reference attacks clearly work on the non-DP targets, DP references sharply lower TPR at 1% FPR there, AUC on the DP targets stays close to 0.5 and falls as epsilon gets smaller, and extra references widen LiRA's TPR penalty. Some finer statements did change with 6 splits:

- With the tuned *a*, RMIA's TPR penalty on the non-DP targets no longer shows a change with k (it shrank on splits 0 - 2 and grew on splits 3 - 5).
- With the tuned *a*, LiRA no longer has a higher TPR at 1% FPR than RMIA at k = 4 on the non-DP targets.
- On the DP targets with non-DP references, LiRA is now slightly below the loss baseline at epsilon 8, 4 and 2, and below RMIA at every k at those settings.

## 8. What is left to do

1. **Open questions** (section 7): (a) RMIA's TPR at 1% FPR on the non-DP targets falls from k = 1 to k = 4 and rises at k = 5. Ties are ruled out and trimming explains only part of the step at k = 5; the mechanism is not known. (b) For LiRA with DP references on the non-DP targets, scale mismatch explains only part of the low TPR at 1% FPR; the rest is not explained.
2. **Figures:** log-scale ROC curves, and the mismatch penalty against k with its intervals.
3. **Write-up:** findings, limitations, related work.
4. **Side checks on all 6 splits:** rerun the two-sided LiRA score and the no-trimming RMIA check, which still cover splits 0 - 2 only (commands in 6.6 and 6.7).
5. **Subset sampling:** rerun the a = 0.3 RMIA grid with all reference subsets. The statement that the penalty shrinks with more references rests on it.

Under consideration: LiRA with per-record variance, and extra epsilon levels such as 16 and 32. New epsilon levels would change the original grid and need instructor approval.

Optional stretch: KL-LiRA, then IMIA and BaVarIA if resources permit.

## 9. Limitations and what we do not claim

- **Low attack performance does not prove privacy.** A near-chance attack result says the attacks tested here did not succeed, not that the model is safe.
- At strong privacy (small epsilon) the attacks may be close to chance for every setting. This will be reported as a finding, with the non-DP targets as a positive control, rather than as a failure.
- TPR at 0.1% FPR depends on very few false positives and is noisy; AUC and TPR at 1% FPR are the primary metrics.
- The paired bootstrap intervals cover only which records were audited, for the models that were trained. They do not cover training randomness or the choice of targets, and there are only 6 targets per setting, drawn as overlapping random halves of the same pool. The intervals in `loss_baseline.csv` likewise resample the records of one target.
- Many comparisons are reported without a correction for multiple testing.
- RMIA's parameter *a* is tuned per reference setting, and the choice matters: for DP references the tuning curve is almost flat so the chosen value is close to arbitrary, and the values tuned on DP references transfer poorly to non-DP targets. Comparisons between reference settings are therefore reported with the tuned *a* and with a fixed *a* (section 7); the fixed-*a* tables show k = 1 and 4 only.
- LiRA results depend on which test is meant: the one-sided test is the design chosen here, and the two-sided score of the official code behaves very differently (section 7). With one global variance the ranking does not depend on the variance; per-record variance (`--variance per_record`) was not run. One query per image is used for both RMIA and LiRA.
- The standard deviations in the RMIA tables are the spread across runs (6 targets x subset draws, only 6 runs at k = 8), not confidence intervals, and all runs share the same 6 targets per setting.
- RMIA scores are multiples of 1/10,000 (the size of Z), so ties can affect TPR at low FPR. Our RMIA uses one query per image, plain softmax and the official trimmed mean, so its numbers are not comparable with the tables of the RMIA paper.
- Models are small CNNs trained from scratch on 10,000 images with one fixed configuration for all epsilons, so low-epsilon accuracy is poor by design. Results apply to this setting and should not be extrapolated to other models, datasets or hyperparameters.
- The training hyperparameters were selected from single runs of one reference model.

## 10. References

1. Carlini et al. *Membership Inference Attacks From First Principles* (LiRA). IEEE S&P 2022.
2. Zarifzadeh et al. *Low-Cost High-Power Membership Inference Attacks* (RMIA). ICML 2024.
3. Nasr et al. *Tight Auditing of Differentially Private Machine Learning*. USENIX Security 2023.
4. Annamalai et al. *To Shuffle or not to Shuffle: Auditing DP-SGD with Shuffling*. NDSS 2026.
5. *Hyperparameters in Score-Based Membership Inference Attacks* (KL-LiRA). IEEE SaTML 2025.
6. *Imitative Membership Inference Attack* (IMIA). USENIX Security 2026.
7. *Exponential-Family Membership Inference: From LiRA and RMIA to BaVarIA*. arXiv 2026.

Papers 1 to 4 provide the core positioning; 1 and 2 are the attacks implemented here (offline LiRA and offline RMIA), 3 and 4 give context on empirical leakage versus formal DP guarantees and on sampling choices in DP-SGD, and 5 to 7 are related work or optional extensions.