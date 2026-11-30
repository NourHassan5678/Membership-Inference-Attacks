"""Train one model and export logits + train_mask in the file-contract format
(plan section 5.1). Resumable: skips any job whose output file already exists.

Settings: nodp, eps1, eps2, eps4, eps8   (DP via Opacus, delta from config)
Roles:    target    -> member set = target_members[idx]   (idx 0..2)
          reference -> member set = ref_subsets[idx]      (idx 0..7)

Run from the repo root, e.g.
    python -m src.train --role reference --setting eps8 --idx 0
    python -m src.train --role reference --setting nodp --all
    python -m src.train --role reference --setting all --all
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data import ROOT, N_TOTAL, make_splits, make_ref_subsets, load_tensors
from src.model import SmallCNN

CONFIG_PATH = ROOT / "configs" / "train_config.json"
SETTINGS = {"nodp": None, "eps1": 1.0, "eps2": 2.0, "eps4": 4.0, "eps8": 8.0}


def load_config():
    with open(CONFIG_PATH) as f:
        return json.load(f)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, x, bs=2000):
    model = getattr(model, "_module", model)         # unwrap Opacus GradSampleModule
    model.eval()
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def build_model(cfg):
    return SmallCNN(width=cfg.get("width", 64), act=cfg.get("activation", "relu"))


def _make_opt(model, cfg):
    return torch.optim.SGD(model.parameters(), lr=cfg["lr"],
                           momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])


def train_nodp(x, y, train_idx, cfg, seed, device):
    set_seed(seed)
    model = build_model(cfg).to(device)
    opt = _make_opt(model, cfg)
    g = torch.Generator().manual_seed(seed)
    train_idx = torch.as_tensor(train_idx, dtype=torch.long)
    n, bs = len(train_idx), cfg["batch_size"]
    for epoch in range(cfg["epochs"]):
        model.train()
        order = train_idx[torch.randperm(n, generator=g)].to(device)
        total = 0.0
        for i in range(0, n, bs):
            b = order[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[b]), y[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        print(f"  epoch {epoch + 1}/{cfg['epochs']}  train_loss={total / n:.4f}", flush=True)
    return model, None, None


def train_dp(x, y, train_idx, cfg, target_eps, seed, device):
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator
    from torch.utils.data import DataLoader, TensorDataset

    assert cfg["clip_norm"] is not None, "set clip_norm in configs/train_config.json for DP runs"
    set_seed(seed)
    model = build_model(cfg).to(device)
    errors = ModuleValidator.validate(model, strict=False)
    assert not errors, f"model not Opacus-compatible: {errors}"
    opt = _make_opt(model, cfg)

    idx = torch.as_tensor(train_idx, dtype=torch.long)
    ds = TensorDataset(x[idx.to(x.device)].cpu(), y[idx.to(y.device)].cpu())
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)

    pe = PrivacyEngine(accountant=cfg["accountant"])
    model, opt, loader = pe.make_private_with_epsilon(
        module=model, optimizer=opt, data_loader=loader,
        epochs=cfg["epochs"], target_epsilon=target_eps,
        target_delta=cfg["delta"], max_grad_norm=cfg["clip_norm"],
    )
    print(f"  noise_multiplier={opt.noise_multiplier:.4f} (target eps={target_eps}, "
          f"delta={cfg['delta']}, accountant={cfg['accountant']})", flush=True)

    n = len(idx)
    for epoch in range(cfg["epochs"]):
        model.train()
        total, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            seen += len(xb)
        print(f"  epoch {epoch + 1}/{cfg['epochs']}  train_loss={total / max(seen, 1):.4f}", flush=True)
    return model, float(pe.get_epsilon(cfg["delta"])), float(opt.noise_multiplier)


def run_job(role, setting, idx, x, y, splits, ref_subsets, cfg, out_dir, device, force=False):
    if role == "target":
        path = Path(out_dir) / "targets" / f"{setting}_split{idx}.npz"
        members = splits["target_members"][idx]
        seed = cfg["seed_base"] + idx
    else:
        path = Path(out_dir) / "references" / f"{setting}_ref{idx}.npz"
        members = ref_subsets[idx]
        seed = cfg["seed_base"] + 100 + idx
    if path.exists() and not force:
        print(f"[skip] {path} already exists")
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    train_mask = np.zeros(N_TOTAL, dtype=bool)
    train_mask[members] = True
    target_eps = SETTINGS[setting]

    print(f"[train] {role} {setting} idx={idx} seed={seed} members={len(members)} "
          f"device={device}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    if target_eps is None:
        model, eps_achieved, noise_mult = train_nodp(x, y, members, cfg, seed, device)
    else:
        model, eps_achieved, noise_mult = train_dp(x, y, members, cfg, target_eps, seed, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.time() - t0

    logits = predict(model, x)                       # [60000, 10], eval mode
    correct = logits.argmax(1) == y
    mem = torch.from_numpy(train_mask).to(device)
    inP = torch.zeros_like(mem)
    inP[torch.from_numpy(splits["P"]).to(device)] = True
    inZ = torch.zeros_like(mem)
    inZ[torch.from_numpy(splits["Z"]).to(device)] = True
    acc = lambda m: correct[m].float().mean().item()

    meta = {
        "role": role, "setting": setting, "index": idx,
        "epsilon_target": target_eps, "epsilon_achieved": eps_achieved,
        "noise_multiplier": noise_mult,
        "clip_norm": cfg["clip_norm"] if target_eps is not None else None,
        "delta": cfg["delta"] if target_eps is not None else None,
        "accountant": cfg["accountant"] if target_eps is not None else None,
        "epochs": cfg["epochs"], "batch_size": cfg["batch_size"], "seed": seed,
        "width": cfg.get("width", 64), "activation": cfg.get("activation", "relu"),
        "lr": cfg["lr"], "momentum": cfg["momentum"], "weight_decay": cfg["weight_decay"],
        "test_acc_Z": acc(inZ),
        "train_acc_members": acc(mem),
        "acc_P_nonmembers": acc(inP & ~mem),
        "train_seconds": train_seconds,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "config_status": cfg.get("_status"),
    }
    if role == "target":
        meta["split"] = idx

    tmp = path.with_name(path.stem + ".tmp.npz")     # atomic write: Colab disconnect-safe
    np.savez(tmp, logits=logits.cpu().numpy().astype(np.float32),
             train_mask=train_mask, meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)

    print(f"[done] {path}")
    for k in ("epsilon_target", "epsilon_achieved", "noise_multiplier", "test_acc_Z",
              "train_acc_members", "acc_P_nonmembers", "train_seconds", "gpu"):
        print(f"   {k}: {meta[k]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["target", "reference"])
    ap.add_argument("--setting", required=True, choices=list(SETTINGS) + ["all"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--idx", type=int, help="target split (0-2) or reference subset (0-7)")
    g.add_argument("--all", action="store_true", help="all indices for this role")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: no GPU found, this will be slow")
    cfg = load_config()
    print("config:", {k: v for k, v in cfg.items() if not k.startswith("_")})
    print("config status:", cfg.get("_status"))
    splits = make_splits()
    ref_subsets = make_ref_subsets()
    x, y = load_tensors(device)

    n = len(splits["target_members"]) if a.role == "target" else len(ref_subsets)
    indices = range(n) if a.all else [a.idx]
    settings = list(SETTINGS) if a.setting == "all" else [a.setting]
    for s in settings:
        for i in indices:
            run_job(a.role, s, i, x, y, splits, ref_subsets, cfg, a.out_dir, device, a.force)


if __name__ == "__main__":
    main()