"""Price real Euro Stoxx 50 Memory Express / Phoenix certificates with the project's Heston model.

Real products (public issuer pages, read 2026-11-17), all on the EURO STOXX 50 alone, struck in 2024.
The closest calibrated market is the Bloomberg surface of 2024-07-15, so every product is priced on
that market (an approximation: strike dates range from April to November 2024).

For each product we report:
  PV       model value per 100 nominal of the product WITH its real coupon (risk-free discounting)
  take     issue price - PV  = what the issuer keeps (fees + margin + its funding advantage)
  c_fair   coupon p.a. that would make PV = 100 (zero margin), to compare with the real coupon

Payoff conventions follow the term sheets: memory coupons, autocall step-downs, European
(final-day) or American (daily-close) capital barrier, 1:1 loss (or loss vs a 75% "airbag" strike).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch

from autocall.heston_analytic import HestonParams
from autocall.heston_mc import simulate_heston

ROOT = Path(__file__).resolve().parents[1]
DAYS = 252


@dataclass
class Product:
    name: str
    isin: str
    strike: str                 # strike / initial fixing (approx.)
    maturity: float             # years
    obs_per_year: int           # coupon / autocall observations
    coupon_pa: float            # real coupon, % p.a.
    coupon_barrier: float
    autocall: list              # level per observation date (None = not callable); last date = maturity
    capital_barrier: float
    american: bool              # capital barrier observed on daily closes
    loss_strike: float = 1.0    # redemption below barrier = S_T / (loss_strike * S0)
    issue_price: float = 100.0
    note: str = ""


def stepdown(n, start, levels):
    """Autocall schedule: None before `start` (1-based), then `levels` in order, padded with the last."""
    out = [None] * (start - 1) + list(levels)
    out += [out[-1]] * (n - len(out))
    return out[:n]


PRODUCTS = [
    Product("Citi Memory Express", "DE000KJ2UUP6", "May 2024", 3.0, 4, 5.50, 0.60,
            stepdown(12, 4, [1.00, 1.00, 0.95, 0.95, 0.90, 0.90, 0.85, 0.85, 0.80]), 0.60, american=True,
            note="9 autocall levels on 12 quarterly dates: assumed callable from Q4; barrier on daily closes"),
    Product("Vontobel Memory Express", "DE000VD1EDX5", "Apr 2024", 4.0, 1, 4.70, 0.60,
            [1.00, 0.95, 0.90, None], 0.60, american=False,
            note="47 EUR per 1,000 per year; 2027 level assumed 90%; barrier type not stated (European assumed)"),
    Product("Citi Memory Express (airbag)", "XS2770643323", "Sep 2024", 4.0, 1, 5.50, 0.75,
            [1.00, 0.95, 0.90, None], 0.75, american=False, loss_strike=0.75,
            note="'Airbag/Basispreis 75%': loss measured from 75%"),
    Product("Citi Memory Express", "XS2872773697", "Nov 2024", 4.0, 1, 5.30, 0.75,
            [1.00, 0.95, 0.90, None], 0.75, american=False,
            note="Basispreis not shown: priced with 1:1 loss from 100% (airbag variant below)"),
    Product("Citi Memory Express (if airbag)", "XS2872773697", "Nov 2024", 4.0, 1, 5.30, 0.75,
            [1.00, 0.95, 0.90, None], 0.75, american=False, loss_strike=0.75,
            note="same product, assuming the same 75% airbag as XS2770643323"),
]


def legs(daily: torch.Tensor, p: Product, r: float):
    """Per-path PV of redemption (A) and of one unit of per-period coupon (B)."""
    perf = daily  # S/S0, shape (n, n_days)
    n_paths = perf.shape[0]
    n_obs = round(p.maturity * p.obs_per_year)
    idx = [round((i + 1) * DAYS / p.obs_per_year) - 1 for i in range(n_obs)]
    t = [(i + 1) / p.obs_per_year for i in range(n_obs)]
    dev, dt = perf.device, torch.float64
    alive = torch.ones(n_paths, dtype=torch.bool, device=dev)
    unpaid = torch.zeros(n_paths, dtype=dt, device=dev)
    A = torch.zeros(n_paths, dtype=dt, device=dev)
    B = torch.zeros(n_paths, dtype=dt, device=dev)
    breached = (perf.min(dim=1).values <= p.capital_barrier) if p.american else None
    for i in range(n_obs):
        P = perf[:, idx[i]].double()
        df = math.exp(-r * t[i])
        unpaid += alive
        pay = alive & (P >= p.coupon_barrier)
        B += torch.where(pay, unpaid * df, 0.0)
        unpaid = torch.where(pay, 0.0, unpaid)
        if i == n_obs - 1:
            hit = breached & (P < 1.0) if p.american else (P < p.capital_barrier)
            red = torch.where(hit, P / p.loss_strike, torch.ones_like(P)).clamp(max=1.0)
            A += torch.where(alive, red * df, 0.0)
        elif p.autocall[i] is not None:
            called = alive & (P >= p.autocall[i])
            A += torch.where(called, df, 0.0)
            alive &= ~called
    return A, B


def main(n_paths: int = 2**17, seed: int = 7):
    mk = json.loads((ROOT / "data/market/heston_params.json").read_text())["2024-07-15"]
    hp = HestonParams(mk["v0"], mk["kappa"], mk["theta"], mk["sigma"], mk["rho"])
    results = []
    for r in (mk["r"], 0.023):  # 2024-07 level, and a lower-rate sensitivity for the autumn-2024 strikes
        cache = {}
        for p in PRODUCTS:
            if p.maturity not in cache:
                times = [(d + 1) / DAYS for d in range(round(p.maturity * DAYS))]
                cache[p.maturity] = simulate_heston(1.0, r, mk["q"], hp, times, n_paths, steps_per_year=DAYS, seed=seed)
            A, B = legs(cache[p.maturity], p, r)
            a, b = A.mean().item(), B.mean().item()
            c_period = p.coupon_pa / 100 / p.obs_per_year
            pv = 100 * (a + c_period * b)
            c_fair = (1 - a) / b * p.obs_per_year * 100
            results.append(dict(isin=p.isin, name=p.name, strike=p.strike, r=r, coupon_pa=p.coupon_pa,
                                pv=pv, take=p.issue_price - pv, c_fair=c_fair, note=p.note))
            print(f"r={r:.2%}  {p.isin} {p.name:<32} real {p.coupon_pa:4.2f}%  fair {c_fair:5.2f}%  "
                  f"PV {pv:6.2f}  issuer keeps {p.issue_price - pv:5.2f}")
        del cache
        torch.cuda.empty_cache()
    out = ROOT / "data/market/real_products_check.json"
    out.write_text(json.dumps(results, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
