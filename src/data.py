"""CIFAR-10 loading and the fixed data splits (plan section 4.1 / 4.3.1).

Splits are created once, saved to configs/splits.npz and COMMITTED, so both
collaborators use identical indices. Indices refer to the 60k array made of
CIFAR-10 train (first 50k) followed by test (last 10k).

    python -m src.data        # creates configs/splits.npz if missing, prints checks
"""
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "configs" / "splits.npz"

N_TOTAL, N_P, N_R, N_Z = 60_000, 20_000, 30_000, 10_000   # [proposed] sizes
N_TARGET_SPLITS = 3                                        # [proposed]
SPLIT_SEED = 0


def load_cifar10_arrays(data_dir=ROOT / "data"):
    from torchvision import datasets
    tr = datasets.CIFAR10(str(data_dir), train=True, download=True)
    te = datasets.CIFAR10(str(data_dir), train=False, download=True)
    x = np.concatenate([tr.data, te.data])                         # uint8 [N,32,32,3]
    y = np.concatenate([np.array(tr.targets), np.array(te.targets)])
    return x, y


def make_splits(force=False):
    """P (target pool), R (attacker data), Z (population), and for each target
    split i the member indices (a random half of P)."""
    if SPLITS_PATH.exists() and not force:
        return load_splits()
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(N_TOTAL)
    P = np.sort(perm[:N_P])
    R = np.sort(perm[N_P:N_P + N_R])
    Z = np.sort(perm[N_P + N_R:])
    members = []
    for i in range(N_TARGET_SPLITS):
        r = np.random.default_rng([SPLIT_SEED, 1, i])
        members.append(np.sort(r.permutation(P)[: N_P // 2]))
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SPLITS_PATH, P=P, R=R, Z=Z, target_members=np.stack(members))
    return load_splits()


def load_splits():
    d = np.load(SPLITS_PATH)
    return {k: d[k] for k in d.files}


def load_tensors(device):
    """All 60k images as normalized float32 on `device`, plus labels.
    Per-channel mean/std are computed from the data itself (label-free, same for every model).
    No augmentation."""
    x, y = load_cifar10_arrays()
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255)
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    std = x.std(dim=(0, 2, 3), keepdim=True)
    x = (x - mean) / std
    return x.to(device), torch.from_numpy(y).long().to(device)


if __name__ == "__main__":
    s = make_splits()
    P, R, Z = set(s["P"]), set(s["R"]), set(s["Z"])
    assert not (P & R) and not (P & Z) and not (R & Z), "P/R/Z overlap"
    assert len(P) + len(R) + len(Z) == N_TOTAL
    for i, m in enumerate(s["target_members"]):
        assert set(m) <= P and len(m) == N_P // 2
    print(f"splits OK: |P|={len(P)} |R|={len(R)} |Z|={len(Z)}, "
          f"{len(s['target_members'])} target splits of {N_P // 2} members each")
    print(f"saved at {SPLITS_PATH}")
