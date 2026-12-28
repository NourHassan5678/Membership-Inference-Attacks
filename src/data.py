"""CIFAR-10 loading and the fixed data splits (plan sections 4.1 / 4.3.1).

Splits are created once, saved to configs/ and COMMITTED, so both collaborators
use identical indices. Indices refer to the 60k array made of CIFAR-10 train
(first 50k) followed by test (last 10k).

    python -m src.data        # creates missing split files, prints checks
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "configs" / "splits.npz"
REF_SUBSETS_PATH = ROOT / "configs" / "ref_subsets.npz"

N_TOTAL, N_P, N_R, N_Z = 60_000, 20_000, 30_000, 10_000   # [proposed] sizes
N_TARGET_SPLITS = 6                                        # first 3 as before, 3 added later
N_REF_SUBSETS = 8                                          # [proposed]
# Plan 4.3.1: training-set size is identical for all models, so each reference
# subset has the same size as a target's member set (N_P // 2).
REF_SUBSET_SIZE = N_P // 2
SPLIT_SEED = 0


def load_cifar10_arrays(data_dir=ROOT / "data"):
    from torchvision import datasets
    tr = datasets.CIFAR10(str(data_dir), train=True, download=True)
    te = datasets.CIFAR10(str(data_dir), train=False, download=True)
    x = np.concatenate([tr.data, te.data])                         # uint8 [N,32,32,3]
    y = np.concatenate([np.array(tr.targets), np.array(te.targets)])
    return x, y


def _target_members(P, i):
    """Member set of target split i: a random half of P, fixed by (SPLIT_SEED, i)."""
    r = np.random.default_rng([SPLIT_SEED, 1, i])
    return np.sort(r.permutation(P)[: N_P // 2])


def make_splits(force=False):
    """P (target pool), R (attacker data), Z (population), and for each target
    split i the member indices (a random half of P).

    If the saved file has fewer than N_TARGET_SPLITS splits, the missing ones are
    appended. P, R, Z and the existing splits are kept exactly as they are."""
    if SPLITS_PATH.exists() and not force:
        s = load_splits()
        members = list(s["target_members"])
        if len(members) >= N_TARGET_SPLITS:
            return s
        for i, m in enumerate(members):
            if not np.array_equal(m, _target_members(s["P"], i)):
                raise RuntimeError(f"saved split {i} cannot be regenerated; not extending {SPLITS_PATH}")
        members += [_target_members(s["P"], i) for i in range(len(members), N_TARGET_SPLITS)]
        s["target_members"] = np.stack(members)
        np.savez(SPLITS_PATH, **s)
        return load_splits()
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(N_TOTAL)
    P = np.sort(perm[:N_P])
    R = np.sort(perm[N_P:N_P + N_R])
    Z = np.sort(perm[N_P + N_R:])
    members = [_target_members(P, i) for i in range(N_TARGET_SPLITS)]
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SPLITS_PATH, P=P, R=R, Z=Z, target_members=np.stack(members))
    return load_splits()


def load_splits():
    d = np.load(SPLITS_PATH)
    return {k: d[k] for k in d.files}


def make_ref_subsets(force=False):
    """8 random subsets of R (each REF_SUBSET_SIZE images). Reference j at every
    DP setting trains on the same subset j. Returns array [8, REF_SUBSET_SIZE]."""
    if REF_SUBSETS_PATH.exists() and not force:
        return load_ref_subsets()
    R = load_splits()["R"]
    subsets = []
    for j in range(N_REF_SUBSETS):
        r = np.random.default_rng([SPLIT_SEED, 2, j])
        subsets.append(np.sort(r.permutation(R)[:REF_SUBSET_SIZE]))
    np.savez(REF_SUBSETS_PATH, subsets=np.stack(subsets))
    return load_ref_subsets()


def load_ref_subsets():
    return np.load(REF_SUBSETS_PATH)["subsets"]


def load_tensors(device):
    """All 60k images as normalized float32 on `device`, plus labels.
    Per-channel mean/std are computed from the data itself (label-free, same for every model).
    No augmentation."""
    import torch
    x, y = load_cifar10_arrays()
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255)
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    std = x.std(dim=(0, 2, 3), keepdim=True)
    x = (x - mean) / std
    return x.to(device), torch.from_numpy(y).long().to(device)


if __name__ == "__main__":
    s = make_splits()
    ref = make_ref_subsets()
    P, R, Z = set(s["P"]), set(s["R"]), set(s["Z"])
    assert not (P & R) and not (P & Z) and not (R & Z), "P/R/Z overlap"
    assert len(P) + len(R) + len(Z) == N_TOTAL
    for m in s["target_members"]:
        assert set(m) <= P and len(m) == N_P // 2
    assert ref.shape == (N_REF_SUBSETS, REF_SUBSET_SIZE)
    for sub in ref:
        assert set(sub) <= R and len(set(sub)) == REF_SUBSET_SIZE
    print(f"splits OK: |P|={len(P)} |R|={len(R)} |Z|={len(Z)}, "
          f"{len(s['target_members'])} target splits of {N_P // 2} members each")
    print(f"ref subsets OK: {ref.shape[0]} subsets of {ref.shape[1]} images, all inside R, none touch P")