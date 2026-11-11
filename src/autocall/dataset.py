"""Training-set generation: Sobol points in the product x market domain, labelled by GPU Monte Carlo.

The domain, the product and the feature definitions come from app/quoter.py (numpy-only),
so the deployed app and the trainer share one definition.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
import quoter  # noqa: E402

from .heston_mc import default_device, simulate_heston_batch  # noqa: E402


def phoenix_legs_batch(perf: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """perf: (n_sets, n_paths, n_obs) S_t/S_0; x: (n_sets, 11) features.
    Returns per-set means (n_sets, 4) [A, B, life, p_loss] and the A standard error (n_sets,)."""
    n_sets, n_paths, n_obs = perf.shape
    col = lambda i: x[:, i].to(perf.dtype).unsqueeze(1)
    r, cb, ab, kb, start = col(5), col(7), col(8), col(9), col(10)
    times = torch.tensor(quoter.OBS_TIMES, device=perf.device, dtype=perf.dtype)
    disc = torch.exp(-r * times)                                   # (n_sets, n_obs)

    alive = torch.ones((n_sets, n_paths), dtype=torch.bool, device=perf.device)
    unpaid = torch.zeros((n_sets, n_paths), dtype=perf.dtype, device=perf.device)
    A = torch.zeros_like(unpaid)
    B = torch.zeros_like(unpaid)
    life = torch.full_like(unpaid, times[-1].item())
    loss = torch.zeros_like(alive)
    for i in range(n_obs):
        P = perf[:, :, i]
        d = disc[:, i : i + 1]
        unpaid = unpaid + alive
        pay = alive & (P >= cb)
        B = B + torch.where(pay, unpaid * d, 0.0)
        unpaid = torch.where(pay, 0.0, unpaid)
        if i == n_obs - 1:
            loss = alive & (P < kb)
            A = A + torch.where(alive, torch.where(loss, P, 1.0) * d, 0.0)
        else:
            called = alive & (P >= ab) & (i + 1 >= start)
            A = A + torch.where(called, d, 0.0)
            life = torch.where(called, times[i], life)
            alive = alive & ~called
    half = n_paths // 2
    A_se = (0.5 * (A[:, :half] + A[:, half:])).std(dim=1) / half**0.5
    y = torch.stack([A.mean(1), B.mean(1), life.mean(1), loss.to(perf.dtype).mean(1)], dim=1)
    return y, A_se


def label(x: np.ndarray, paths_per_set: int, sets_per_batch: int = 256, seed: int = 0,
          steps_per_year: int = 52, verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo labels for feature matrix x (n, 11). Returns y (n, 4) and A's standard error (n,)."""
    device = default_device()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    mkt = torch.tensor(quoter.market_from_features(x), device=device)
    xt = torch.tensor(x, device=device)
    ys, ses = [], []
    t0 = time.time()
    for s in range(0, len(x), sets_per_batch):
        sl = slice(s, s + sets_per_batch)
        perf = simulate_heston_batch(mkt[sl], quoter.OBS_TIMES, paths_per_set, steps_per_year, generator=gen)
        y, se = phoenix_legs_batch(perf, xt[sl])
        ys.append(y.double().cpu().numpy())
        ses.append(se.double().cpu().numpy())
        if verbose and (s // sets_per_batch) % 50 == 0:
            print(f"  {s + sets_per_batch:>7}/{len(x)}  {time.time() - t0:6.1f}s", flush=True)
    return np.concatenate(ys), np.concatenate(ses)


def sobol_features(n: int, seed: int) -> np.ndarray:
    u = qmc.Sobol(d=len(quoter.FEATURES), scramble=True, seed=seed).random(n)
    return quoter.sample_domain(u)
