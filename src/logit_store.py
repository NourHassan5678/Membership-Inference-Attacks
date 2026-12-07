"""Read the saved logit files, the CIFAR-10 labels and the audited record indices.

Layout (README section 4):
    <out_dir>/targets/<setting>_split<i>.npz
    <out_dir>/references/<setting>_ref<j>.npz
each with `logits` [60000, 10], `train_mask` [60000] bool, and `meta` (JSON).
"""
import json
from pathlib import Path

import numpy as np

N_TOTAL = 60_000
N_P = 20_000          # audited records (target pool P)
N_MEMBERS = 10_000    # members per target
N_CLASSES = 10
SETTING_ORDER = ["nodp", "eps8", "eps4", "eps2", "eps1"]


def _parse_meta(raw):
    obj = raw
    if isinstance(obj, np.ndarray):
        obj = obj.item() if obj.size == 1 else obj.tolist()
    if isinstance(obj, (bytes, bytearray)):
        obj = obj.decode("utf-8")
    if isinstance(obj, str):
        obj = json.loads(obj)
    return obj


def load_model(path):
    """Return (logits float32 [60000,10], train_mask bool [60000], meta dict)."""
    with np.load(path, allow_pickle=True) as d:
        logits = np.asarray(d["logits"])
        train_mask = np.asarray(d["train_mask"]).astype(bool)
        meta = _parse_meta(d["meta"]) if "meta" in d.files else {}
    if logits.shape != (N_TOTAL, N_CLASSES):
        raise ValueError(f"{path}: logits shape {logits.shape}, expected {(N_TOTAL, N_CLASSES)}")
    if train_mask.shape != (N_TOTAL,):
        raise ValueError(f"{path}: train_mask shape {train_mask.shape}, expected {(N_TOTAL,)}")
    if not np.all(np.isfinite(logits)):
        raise ValueError(f"{path}: logits contain NaN or inf")
    return logits, train_mask, meta


def load_labels(data_dir="data", labels_npy=None):
    """CIFAR-10 labels for the 60,000 pooled images.

    ASSUMPTION: the pooled order is the 50k torchvision train images followed by
    the 10k test images. `check_alignment` below verifies this against a model.
    """
    if labels_npy is not None:
        labels = np.load(labels_npy)
    else:
        from torchvision.datasets import CIFAR10
        tr = CIFAR10(str(data_dir), train=True, download=True)
        te = CIFAR10(str(data_dir), train=False, download=True)
        labels = np.concatenate([np.array(tr.targets), np.array(te.targets)])
    labels = np.asarray(labels).astype(np.int64)
    if labels.shape != (N_TOTAL,):
        raise ValueError(f"labels shape {labels.shape}, expected {(N_TOTAL,)}")
    return labels


def load_audited_indices(splits_path="configs/splits.npz", key=None):
    """Indices (into the 60,000 pooled images) of the target pool P.

    If `key` is not given, looks for the single array in splits.npz that holds
    exactly 20,000 indices (or a 60,000-long boolean mask with 20,000 True).
    """
    with np.load(splits_path, allow_pickle=True) as sp:
        if key is not None:
            arr = np.asarray(sp[key])
            idx = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(np.int64)
        else:
            found = []
            for k in sp.files:
                a = np.asarray(sp[k])
                if a.ndim != 1:
                    continue
                if a.dtype == bool and a.shape == (N_TOTAL,) and a.sum() == N_P:
                    found.append((k, np.flatnonzero(a)))
                elif np.issubdtype(a.dtype, np.integer) and a.size == N_P:
                    found.append((k, a.astype(np.int64)))
            if len(found) != 1:
                listing = {k: (np.asarray(sp[k]).shape, str(np.asarray(sp[k]).dtype)) for k in sp.files}
                raise KeyError(
                    f"Could not identify P in {splits_path} (matches: {[k for k, _ in found]}). "
                    f"Keys: {listing}. Re-run with --p-key <name>.")
            key, idx = found[0]
    idx = np.sort(idx)
    if idx.size != N_P or len(np.unique(idx)) != N_P or idx.min() < 0 or idx.max() >= N_TOTAL:
        raise ValueError(f"P from key '{key}' is not 20,000 unique indices in [0, 60000)")
    return idx


def check_alignment(setting, logits, labels, train_mask):
    """Catch label-order mistakes before they silently ruin every result.

    Non-DP models reach 100% accuracy on their own members (README section 7), so
    a label misalignment shows up immediately as ~10% accuracy there.
    Returns (accuracy on own members, accuracy over all 60,000 images).
    """
    pred = logits.argmax(axis=1)
    acc_members = float((pred[train_mask] == labels[train_mask]).mean())
    acc_all = float((pred == labels).mean())
    if acc_all < 0.15:
        raise RuntimeError(f"[{setting}] accuracy over all images is {acc_all:.3f}, close to chance (0.10): "
                           "the labels are probably not in the same order as the logits.")
    if setting == "nodp" and acc_members < 0.99:
        raise RuntimeError(f"[{setting}] non-DP model has only {acc_members:.3f} accuracy on its own members "
                           "(expected ~1.0): label order or train_mask is wrong.")
    return acc_members, acc_all


def list_target_files(out_dir, settings=None):
    """Sorted [(setting, split_idx, path)] for targets/<setting>_split<i>.npz."""
    items = []
    for p in Path(out_dir, "targets").glob("*_split*.npz"):
        setting, split = p.stem.rsplit("_split", 1)
        if settings is None or setting in settings:
            items.append((setting, int(split), p))
    rank = {s: i for i, s in enumerate(SETTING_ORDER)}
    items.sort(key=lambda t: (rank.get(t[0], 99), t[1]))
    return items
