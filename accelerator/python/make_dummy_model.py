#!/usr/bin/env python3
"""Make a stand-in weights.npz / config.json / cache with train_model.py's exact network, for
testing the RTL flow before the real training run. Needs PyTorch and train_model.py next to it
(or train_model_ref.py, the copy kept in this folder). Also checks that acc_model.float_forward()
gives the same logits as the PyTorch model.

    python make_dummy_model.py --out dummy_model
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import train_model as tm
except ImportError:
    import train_model_ref as tm
import acc_model as am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dummy_model")
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=256, help="windows in the stand-in cache")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    import torch

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tm.N_CLASSES[0] = 6
    model = tm.make_model(torch, 7, a.emb, tm.MODS, a.width).eval()
    # give BatchNorm non-trivial statistics so folding is exercised
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm1d):
                n = mod.num_features
                mod.running_mean.copy_(torch.randn(n) * 0.3)
                mod.running_var.copy_(torch.rand(n) * 2 + 0.2)
                mod.weight.copy_(1 + 0.3 * torch.randn(n))
                mod.bias.copy_(0.2 * torch.randn(n))
        model.log_gamma.fill_(0.4)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W = {k: v.numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez(out / "weights.npz", **W)
    cfg = dict(labels=tm.EMOTIONS, modalities=tm.MODS, fs=tm.FS, window_s=10.0, emb=a.emb,
               width=a.width, eeg_channels=7)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    # stand-in cache: band-limited noise + sinusoids, robust-scaled range
    data = {}
    for m in tm.MODS:
        C = 7 if m == "eeg" else 1
        L = int(10 * tm.FS[m])
        t = np.arange(L) / tm.FS[m]
        f = rng.uniform(0.7, 15, (a.n, C, 1))
        x = np.sin(2 * np.pi * f * t + rng.uniform(0, 6, (a.n, C, 1))) + 0.6 * rng.standard_normal((a.n, C, L))
        data[f"x_{m}"] = np.clip(0.8 * x, -20, 20).astype(np.float32)
        q = rng.uniform(0.05, 1.0, a.n).astype(np.float32)
        q[rng.random(a.n) < 0.1] = 0
        data[f"q_{m}"] = q
    data["y"] = np.array([tm.EMOTIONS[i] for i in rng.integers(0, 6, a.n)])
    data["pid"] = np.array([f"P{i % 8:02d}" for i in range(a.n)])
    data["seg"] = np.arange(a.n)
    np.savez_compressed(out / "cache_dummy.npz", **data)

    # cross-check the numpy float model against PyTorch
    arch = am.arch_from_weights(W, cfg)
    xs = {m: data[f"x_{m}"][:16].astype(np.float64) for m in tm.MODS}
    qs = {m: data[f"q_{m}"][:16].astype(np.float64) for m in tm.MODS}
    with torch.no_grad():
        lt, _ = model({m: torch.from_numpy(data[f"x_{m}"][:16]) for m in tm.MODS},
                      {m: torch.from_numpy(data[f"q_{m}"][:16]) for m in tm.MODS})
    ln = am.float_forward(W, arch, xs, qs)
    err = np.abs(lt.numpy() - ln).max()
    print(f"PyTorch vs numpy float model: max |logit difference| = {err:.2e}")
    assert err < 1e-3, "numpy reference does not match the PyTorch model"
    print(f"wrote {out}/weights.npz, config.json, cache_dummy.npz")


if __name__ == "__main__":
    main()
