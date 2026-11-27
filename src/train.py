"""Train one model and export logits + train_mask in the file-contract format
(plan section 5.1). Resumable: skips any job whose output file already exists.

Implemented now: target models, setting = nodp (the 3 sanity targets).
DP settings (Opacus) plug in at the marked spot in `run_target`.

Run from the repo root:
    python -m src.data                                  # once, creates splits
    python -m src.train --split 0                       # smoke test
    python -m src.train --all-splits --out-dir /content/drive/MyDrive/mia_outputs
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data import ROOT, N_TOTAL, make_splits, load_tensors
from src.model import SmallCNN

CONFIG_PATH = ROOT / "configs" / "train_config.json"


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
    model.eval()
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def train_nodp(x, y, train_idx, cfg, seed, device):
    set_seed(seed)
    model = SmallCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"],
                          momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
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
    return model


def run_target(split, setting, x, y, splits, cfg, out_dir, device, force=False):
    path = Path(out_dir) / "targets" / f"{setting}_split{split}.npz"
    if path.exists() and not force:
        print(f"[skip] {path} already exists")
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    P, Z = splits["P"], splits["Z"]
    members = splits["target_members"][split]
    train_mask = np.zeros(N_TOTAL, dtype=bool)
    train_mask[members] = True
    seed = cfg["seed_base"] + split

    print(f"[train] target {setting} split={split} seed={seed} "
          f"members={len(members)} device={device}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    if setting == "nodp":
        model = train_nodp(x, y, members, cfg, seed, device)
        eps_achieved, noise_mult = None, None
    else:
        # --- DP hook: Opacus PrivacyEngine training goes here (epsilon in {1,2,4,8}) ---
        raise NotImplementedError("DP settings are not implemented yet")

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.time() - t0

    logits = predict(model, x)                       # [60000, 10], eval mode
    correct = logits.argmax(1) == y
    mem = torch.from_numpy(train_mask).to(device)
    inP = torch.zeros_like(mem)
    inP[torch.from_numpy(P).to(device)] = True
    inZ = torch.zeros_like(mem)
    inZ[torch.from_numpy(Z).to(device)] = True
    acc = lambda m: correct[m].float().mean().item()

    meta = {
        "role": "target", "setting": setting, "split": split,
        "epsilon_target": None, "epsilon_achieved": eps_achieved,
        "noise_multiplier": noise_mult, "clip_norm": cfg["clip_norm"],
        "epochs": cfg["epochs"], "batch_size": cfg["batch_size"], "seed": seed,
        "lr": cfg["lr"], "momentum": cfg["momentum"], "weight_decay": cfg["weight_decay"],
        "test_acc_Z": acc(inZ),
        "train_acc_members": acc(mem),
        "acc_P_nonmembers": acc(inP & ~mem),
        "train_seconds": train_seconds,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "config_status": cfg.get("_status"),
    }

    tmp = path.with_name(path.stem + ".tmp.npz")     # atomic write: Colab disconnect-safe
    np.savez(tmp, logits=logits.cpu().numpy().astype(np.float32),
             train_mask=train_mask, meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)

    print(f"[done] {path}")
    for k in ("test_acc_Z", "train_acc_members", "acc_P_nonmembers", "train_seconds", "gpu"):
        print(f"   {k}: {meta[k]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="nodp", choices=["nodp"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", type=int, help="target split index (0, 1, 2)")
    g.add_argument("--all-splits", action="store_true")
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
    x, y = load_tensors(device)

    n_splits = len(splits["target_members"])
    todo = range(n_splits) if a.all_splits else [a.split]
    for s in todo:
        run_target(s, a.setting, x, y, splits, cfg, a.out_dir, device, a.force)


if __name__ == "__main__":
    main()
