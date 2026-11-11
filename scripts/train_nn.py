"""Train the pricing network on the Monte Carlo labels and export it for the numpy app.

    python scripts/train_nn.py

Network: 11 inputs -> 4 x 256 SiLU -> 4 outputs [A, B, expected life, P(loss)].
SiLU rather than ReLU: the price surface is smooth, and its derivatives (the Greeks) are
only meaningful if the network's activations are smooth too.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import quoter  # noqa: E402

DATA = ROOT / "data" / "training"
WIDTH, DEPTH = 256, 4
EPOCHS, BATCH, LR = 400, 1024, 2e-3


def make_net() -> nn.Sequential:
    layers, d = [], len(quoter.FEATURES)
    for _ in range(DEPTH):
        layers += [nn.Linear(d, WIDTH), nn.SiLU()]
        d = WIDTH
    layers.append(nn.Linear(d, len(quoter.TARGETS)))
    return nn.Sequential(*layers)


def scale_x(x):
    return 2 * (x - quoter.LO) / (quoter.HI - quoter.LO) - 1


def main(seed: int = 0):
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = np.load(DATA / "train.npz")
    x, y = scale_x(tr["x"]), tr["y"]

    # 5% of the training set held out for model selection; the separate test set is never seen here.
    idx = np.random.default_rng(seed).permutation(len(x))
    n_val = len(x) // 20
    va, tr_i = idx[:n_val], idx[n_val:]
    y_mean, y_std = y[tr_i].mean(0), y[tr_i].std(0)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    xtr, ytr = T(x[tr_i]), T((y[tr_i] - y_mean) / y_std)
    xva, yva = T(x[va]), T((y[va] - y_mean) / y_std)

    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-5)
    steps = EPOCHS * (len(xtr) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)

    history, best, best_state = [], np.inf, None
    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        tot = 0.0
        for b in range(len(xtr) // BATCH):
            sl = perm[b * BATCH:(b + 1) * BATCH]
            loss = nn.functional.mse_loss(net(xtr[sl]), ytr[sl])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        net.eval()
        with torch.no_grad():
            val = nn.functional.mse_loss(net(xva), yva).item()
        history.append((tot / (len(xtr) // BATCH), val))
        if val < best:
            best, best_state = val, {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep % 25 == 0 or ep == EPOCHS - 1:
            print(f"epoch {ep:4d}  train {history[-1][0]:.5f}  val {val:.5f}  ({time.time() - t0:.0f}s)", flush=True)

    net.load_state_dict(best_state)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    weights = {f"W{i}": l.weight.detach().cpu().double().numpy() for i, l in enumerate(lin)}
    weights.update({f"b{i}": l.bias.detach().cpu().double().numpy() for i, l in enumerate(lin)})
    np.savez(ROOT / "app" / "model.npz", n_layers=len(lin), y_mean=y_mean, y_std=y_std, **weights)
    (DATA / "history.json").write_text(json.dumps({"train": [h[0] for h in history], "val": [h[1] for h in history],
                                                   "seconds": time.time() - t0}))
    print(f"best val MSE {best:.6f} (standardised); exported app/model.npz")


if __name__ == "__main__":
    main()
