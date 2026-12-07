# Membership Inference Attacks under Few Reference Models and DP-Training Mismatch

A course project for *Preserving Privacy and Security for Data Analysis and ML*. It studies how well **membership inference attacks** work when the attacker has very little compute and does not know how the victim model was trained with **differential privacy (DP-SGD)**.

> **Status (2026-12-07):** all training is done: 55 of 55 models (40 references, 3 non-DP sanity targets, 12 DP targets) are trained and saved; the model files are on Google Drive (section 6.1). The metrics module and the loss-threshold baseline are written and have been run on all 15 targets (section 7). **LiRA and RMIA are not written yet, so there are no LiRA or RMIA results.** The attack grid runner (`src/run_grid.py`) is not written yet either.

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
| Targets | epsilon 1, 2, 4, 8 | 3 | 12 | **done** |
| Targets (non-DP sanity check) | no DP | 3 | 3 | **done** |
| References | epsilon 1, 2, 4, 8 and no DP | 8 | 40 | **done** |

**Paired splits.** Target *i* at every epsilon (and no DP) trains on the same member/non-member split *i*. Reference *j* at every setting trains on the same subset *j* of R. A matched and a mismatched reference therefore differ only in their DP setting, not in their data. The consequence is that results at different epsilons are *paired*, and comparisons are made by bootstrapping paired differences.

The non-DP targets are a **positive control**: the attacks must clearly work on them, otherwise the attack code is broken.

### 3.5 Attacks

All attacks run on the saved logits, on CPU, with the same targets and the same audited records.

- **Loss threshold (baseline):** score = negative cross-entropy loss of the true label. Implemented in `src/attacks/loss.py`.
- **Offline LiRA:** logit-scaled confidence of the true label; a Gaussian is fitted to the reference (OUT) outputs per record. With very few references the per-record variance cannot be estimated, so a single global variance is used. The score is a one-sided tail probability.
- **Offline RMIA:** compares the target's probability on a record against an estimate of that record's population probability from the references, and then against a population of other samples (from Z). The membership score is the fraction of population samples that the record "beats" by a margin. Its parameters (*a* and *gamma*) will be taken from the paper and the official code and tuned on a held-out setting, not on the evaluation targets. Our RMIA is written from scratch and will be cross-checked against the official implementation.
- **KL-LiRA, IMIA, BaVarIA:** optional, only if time permits.

For each combination of target setting, reference setting, k in {1, 2, 4, 8} and attack, several random size-k subsets of the reference pool are drawn, all audited records are scored, and metrics are aggregated over targets and subset draws.

### 3.6 Metrics

ROC-AUC and TPR at 1% FPR (primary), TPR at 0.1% FPR (secondary, noisy because only about 10 false positives define the threshold), log-scale ROC curves, attack runtime and training GPU-hours. Uncertainty is meant to come from bootstrapping over records and from variation across targets and reference subsets. So far `src/metrics.py` implements only the bootstrap over records; the paired bootstrap of differences described in section 3.4 is not implemented yet.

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
configs/
  splits.npz            fixed P / R / Z split and the 3 target member sets
  ref_subsets.npz       the 8 reference training subsets of R
  train_config.json     the frozen training configuration
src/
  data.py               CIFAR-10 loading, split creation and checks
  model.py              the GroupNorm CNN
  train.py              Opacus / non-DP training and logit export
  logit_store.py        loads saved logit files, CIFAR-10 labels and the audited indices (P); label-alignment check
  metrics.py            ROC, AUC, TPR at a fixed FPR, bootstrap over records
  run_loss_baseline.py  runs the loss-threshold baseline on all saved targets
  attacks/
    loss.py             loss-threshold baseline (done); LiRA and RMIA still to come
tests/
  test_loss_pipeline.py synthetic-data tests for the metrics, the loss attack and the baseline runner (no models needed)
notebooks/
  train_dp_targets.ipynb  Colab runner for the 12 DP targets (resumable, with preflight and output checks)
outputs/                saved logit files (kept on shared Drive, not committed)
results/                tables and figures (empty in the repo so far; the loss-baseline CSV and figure are currently in the Drive outputs folder, not committed)
```

Still to be added: the paired bootstrap in `src/metrics.py`, the LiRA and RMIA implementations in `src/attacks/`, and `src/run_grid.py` (the attack grid over saved logits).

## 6. Setup and usage

Dependencies: Python 3, PyTorch, torchvision, Opacus, NumPy. A GPU is needed for practical training times (the logs in section 7 are from a Colab Tesla T4).

```bash
pip install torch torchvision opacus numpy
```

CIFAR-10 is downloaded automatically into `data/` the first time a model is trained.

Create (or verify) the fixed splits. This also asserts that P, R and Z are disjoint and that every reference subset lies inside R:

```bash
python -m src.data
```

### 6.1 Use the trained models (no training needed)

All 55 trained models are on Google Drive: [mia models (targets/ and references/)](https://drive.google.com/drive/folders/1xZEk-EqwhXghpCvIPSNEhsAS1Jm3VPdL?usp=sharing).

- `references/` holds the 40 reference models, named `<setting>_ref<j>.npz` (for example `eps8_ref0.npz`).
- `targets/` holds the 15 target models, named `<setting>_split<i>.npz` (for example `eps4_split2.npz`).
- Each `.npz` contains `logits`, `train_mask` and `meta` (see section 4 for the exact contents).

To use them, download the two folders into `outputs/` in the repository root (the default output location), or into whichever folder you pass as `--out-dir` / `OUT_DIR`. On Colab you can instead add the shared folder to your own Drive and point `OUT_DIR` at it. Training then skips every model that is already present.

### 6.2 Train on Colab (recommended)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NourHassan5678/Membership-Inference-Attacks/blob/main/notebooks/train_dp_targets.ipynb)

`notebooks/train_dp_targets.ipynb` trains the 12 DP target models. Select a T4 GPU runtime and run all cells. It installs Opacus, mounts Google Drive, clones this repo, checks which models already exist, trains the missing ones, and finally checks the 12 output files against `configs/train_config.json` and `configs/splits.npz`.

- Set `OUT_DIR` in the configuration cell to the Drive folder where model files should be stored.
- It is resumable: existing files are skipped, so after a disconnect re-run the notebook from the top.
- The full log of each run is saved to `OUT_DIR/logs/`.

This notebook covers the DP targets only. The references and the non-DP targets are trained with the commands in 6.4.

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

`--setting` is one of `nodp`, `eps1`, `eps2`, `eps4`, `eps8`, `all`. Use `--out-dir` to point at a shared folder (for example on Google Drive) and `--force` to overwrite an existing output. Reference indices run 0-7 and target split indices 0-2. In a Colab cell, put `!` in front of a single command, or use a `%%bash` cell for several.

### 6.4 Reproduce the full training grid (55 models)

```bash
OUT=/path/to/outputs     # on Colab, a folder on Drive, e.g. /content/drive/MyDrive/mia_outputs

# 40 references: 8 each for nodp, eps1, eps2, eps4, eps8
python -m src.train --role reference --setting all --all --out-dir $OUT

# 3 non-DP sanity targets
python -m src.train --role target --setting nodp --all --out-dir $OUT

# 12 DP targets: 3 splits for each epsilon (or run notebooks/train_dp_targets.ipynb)
for s in eps1 eps2 eps4 eps8; do
  python -m src.train --role target --setting $s --all --out-dir $OUT
done
```

Notes for anyone re-training:

- The training configuration is read from `configs/train_config.json` and must not be changed between models; every model in the grid uses the same one.
- Seeds follow from `seed_base` in the config: target split *i* uses `seed_base + i` and reference *j* uses `seed_base + 100 + j`.
- The training times recorded in the logs add up to under two hours on a T4 for all 55 models, not counting setup and data loading.
- Whether re-training reproduces the saved logits bit for bit (across runs, GPUs or library versions) has not been checked.

### 6.5 Run the loss-threshold baseline

Needs only the saved target files (CPU, no GPU):

```bash
python -m src.run_loss_baseline --out-dir outputs --plot
```

- `--out-dir` is the folder that contains `targets/` (default `outputs`). `--results-dir` sets where `loss_baseline.csv` and, with `--plot`, `loss_baseline_roc.png` are written (default `results`).
- The CIFAR-10 labels are read through torchvision (downloaded into `data/` on first use). To skip the download, pass `--labels-npy` with a saved `.npy` of the 60,000 labels. The label order is assumed to be the 50,000 train images followed by the 10,000 test images; the script stops with an error if labels and logits do not match (for example if a non-DP target is not about 100% accurate on its own members).
- The audited records (P) are found automatically as the one array of 20,000 indices in `configs/splits.npz`. If that fails, the error lists the keys in the file and `--p-key` sets the right one.
- `--settings nodp eps8 ...` restricts the run, and `--n-boot` sets the number of bootstrap draws (default 1,000).
- Synthetic-data tests for the metrics, the loss attack and this runner are in `tests/` and need no models: `python -m pytest tests -q`.

## 7. Progress so far

**Done**

- Fixed data splits and reference subsets generated, validated and committed.
- GroupNorm CNN and the shared training configuration chosen and frozen.
- Training and export pipeline (`src/train.py`) working for both non-DP and Opacus DP training, with achieved epsilon checked against the target.
- **All 55 models trained and saved:** 40 references (8 each at epsilon 1, 2, 4, 8 and no DP), 3 non-DP sanity targets, and 12 DP targets (epsilon 1, 2, 4, 8 x 3 splits).
- `src/metrics.py`, `src/logit_store.py`, the loss-threshold attack (`src/attacks/loss.py`) and its runner (`src/run_loss_baseline.py`) are written, with synthetic-data tests in `tests/`.
- The loss-threshold baseline was run on all 15 targets (3 non-DP, 12 DP); the built-in label-order check passed. Results are below.
- The 12 DP target files were checked after training: metadata and training configuration match `configs/train_config.json`, `train_mask` equals the member set in `configs/splits.npz`, logits have shape [60000, 10] and are finite, and the achieved epsilon is at or just below the target (within 0.5%).

**Training results.** Summary of the training logs of all 55 runs, as recorded in each model's metadata. Ranges are min - max over the runs in the row. The gap column is accuracy on the model's own training members minus accuracy on the records of P it never trained on, in percentage points.

Targets:

| Setting | Runs | Achieved epsilon | Noise multiplier | Test accuracy (Z) | Accuracy on own members | Accuracy on P non-members | Gap (points) | Time per model (T4) |
|---------|------|------------------|------------------|-------------------|-------------------------|---------------------------|--------------|---------------------|
| No DP | 3 | n/a | n/a | 0.663 - 0.688 | 1.000 | 0.664 - 0.697 | 30.3 - 33.6 | 57 - 64 s |
| eps 8 | 3 | 7.992 | 1.252 | 0.521 - 0.536 | 0.554 - 0.572 | 0.525 - 0.534 | 2.9 - 4.4 | 134 - 136 s |
| eps 4 | 3 | 3.993 | 2.012 | 0.465 - 0.487 | 0.493 - 0.513 | 0.471 - 0.484 | 2.2 - 3.8 | 133 - 136 s |
| eps 2 | 3 | 1.994 | 3.535 | 0.391 - 0.396 | 0.405 - 0.420 | 0.388 - 0.399 | 1.1 - 2.7 | 133 - 136 s |
| eps 1 | 3 | 0.995 | 6.523 | 0.266 - 0.282 | 0.274 - 0.285 | 0.268 - 0.280 | 0.5 - 0.9 | 134 s |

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
- Non-DP models memorize their training data completely (100% accuracy on their own members in all 11 non-DP runs, final training loss of order 0.001 or lower in the logs checked) while reaching about 66 - 70% on unseen data. This large gap is why a strong membership signal is expected on the non-DP targets.
- As epsilon decreases, accuracy drops sharply and the member / non-member gap shrinks, from about 3 - 4 points at epsilon 8 to about one point or less at epsilon 1. The DP targets fall in the same range as the references at each epsilon, with some spread between splits and seeds.
- **The gap is only a proxy.** With 10,000 members and 10,000 non-members per target, a rough binomial estimate puts the sampling noise on the gap at about 0.6 - 0.7 points, so at epsilon 1 (and for some epsilon 2 models) it cannot be told apart from zero. Whether the attacks succeed, and how mismatch changes that, is the actual experiment; only the loss-threshold baseline has been run so far (below).

**Loss-threshold baseline results.** The baseline was run on all 15 targets (3 per setting). Scores are computed on the 20,000 audited records of P; a record's member label is whether that target trained on it. Ranges are min - max over the 3 target splits of each setting. Per-target values with 95% bootstrap confidence intervals (resampling records, 1,000 draws) are in `loss_baseline.csv`. A random scorer gets TPR equal to the FPR (0.01 and 0.001 here).

| Setting | AUC | TPR at 1% FPR | TPR at 0.1% FPR |
|---------|-----|---------------|-----------------|
| No DP | 0.7321 - 0.7648 | 0.0105 - 0.0130 | 0.0002 - 0.0014 |
| eps 8 | 0.5196 - 0.5304 | 0.0104 - 0.0128 | 0.0008 - 0.0015 |
| eps 4 | 0.5167 - 0.5267 | 0.0108 - 0.0121 | 0.0008 - 0.0020 |
| eps 2 | 0.5114 - 0.5197 | 0.0109 - 0.0139 | 0.0014 - 0.0021 |
| eps 1 | 0.5025 - 0.5077 | 0.0067 - 0.0130 | 0.0002 - 0.0028 |

What this shows, and what it does not:

- On the non-DP targets the loss baseline separates members from non-members on average: AUC 0.73 - 0.77, with the lower end of every per-target 95% interval above 0.72.
- It does not do so at the low-FPR end: TPR at 1% FPR is 0.0105 - 0.0130 and TPR at 0.1% FPR is 0.0002 - 0.0014, about what a random scorer would give. So for the primary metric TPR at 1% FPR, the non-DP positive control is not yet met by this baseline.
- Diagnostic on one non-DP target (split 0): among the audited records with the lowest loss, the fraction that are members is 0.540 (lowest 1%), 0.541 (5%), 0.560 (10%), 0.608 (25%) and 0.674 (50%), against 0.5 over all records. Even the lowest-loss records are only slightly more likely to be members than not. A plausible reason is that many non-members also get very low loss, but this was not tested directly, and the diagnostic was run on this one target only.
- On the DP targets the AUC decreases with epsilon, from 0.5196 - 0.5304 at epsilon 8 to 0.5025 - 0.5077 at epsilon 1. At epsilon 1 the lower end of the per-target 95% interval is 0.495 - 0.500 for all three targets, so it cannot be told apart from 0.5; at epsilon 2, 4 and 8 it is above 0.5 for every target.
- On the DP targets, TPR at 1% FPR (0.0067 - 0.0139) stays close to the 0.01 of a random scorer, with no consistent trend with epsilon. A rough estimate of the sampling noise at this threshold is about 0.001 - 0.0015.
- This is the weakest of the three attacks. These results say nothing about LiRA or RMIA, and a near-chance result is not evidence of privacy (section 9).

## 8. What is left to do

1. **Write offline LiRA and offline RMIA** (`src/attacks/`). The loss baseline and the basic `src/metrics.py` are done; the paired bootstrap of differences still has to be added to `src/metrics.py`.
2. **Non-DP end-to-end check:** the attacks must clearly work on the non-DP targets. The loss baseline separates members there by AUC but not at 1% FPR (section 7), so the check for LiRA and RMIA is whether they do better at low FPR; that is not known yet. Cross-check our RMIA against the official repository and compare RMIA with LiRA at k = 1 and 2.
3. **Write `src/run_grid.py` and run the full attack grid**, and generate tables and log-scale ROC figures with uncertainty.
4. **Write-up:** findings, limitations, related work.

Under consideration, depending on the first LiRA and RMIA results on the DP targets (the loss baseline is close to chance there, section 7): more targets per epsilon (the split and subset generation can be extended without invalidating existing files), and extra epsilon levels such as 16 and 32 if epsilon 8 shows no detectable signal. The latter would change the original epsilon grid and needs instructor approval.

Optional stretch: KL-LiRA, then IMIA and BaVarIA if resources permit.

## 9. Limitations and what we do not claim

- **Low attack performance does not prove privacy.** A near-chance attack result says the attacks tested here did not succeed, not that the model is safe.
- At strong privacy (small epsilon) the attacks may be close to chance for every setting. This will be reported as a finding, with the non-DP targets as a positive control, rather than as a failure.
- TPR at 0.1% FPR depends on very few false positives and is noisy; AUC and TPR at 1% FPR are the primary metrics.
- The confidence intervals reported so far come from resampling the records of a single target model. They do not capture variation across targets, splits or reference subsets, and there are only 3 targets per setting.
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

Papers 1 to 4 provide the core positioning; 1 and 2 are the attacks to be implemented (LiRA and RMIA are not written yet), 3 and 4 give context on empirical leakage versus formal DP guarantees and on sampling choices in DP-SGD, and 5 to 7 are related work or optional extensions.
