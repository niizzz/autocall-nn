"""Phoenix autocallable with memory coupon: payoff and the A + c*B decomposition.

Product (notional 1, performance P_i = S_{t_i} / S_0 on observation dates t_1..t_n):
  * Coupon: if P_i >= coupon_barrier, pay c per elapsed period, including any
    previously missed coupons ("memory").
  * Autocall: from observation `autocall_start` on, if P_i >= autocall_barrier,
    pay back 1 and the product ends.
  * Maturity (if never called): pay 1 if P_n >= put_barrier, else P_n (the
    investor is short a European down-and-in put struck at 100%).

Key property: every cash flow is either independent of c (redemption) or
proportional to c (coupons), so for any market state
        PV(c) = A + c * B
with A = PV of redemption, B = PV of "one unit of coupon". The fair coupon for an
issuer margin m (price = 1 - m) is then closed-form: c* = (1 - m - A) / B.
The neural network will learn (A, B) instead of PV for a single coupon.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .heston_analytic import HestonParams
from .heston_mc import simulate_heston


@dataclass(frozen=True)
class PhoenixTerms:
    maturity: float = 3.0            # years
    obs_per_year: int = 4            # quarterly
    coupon_barrier: float = 0.70
    autocall_barrier: float = 1.00
    put_barrier: float = 0.60
    autocall_start: int = 1          # first observation (1-based) where autocall is possible
    memory: bool = True

    @property
    def obs_times(self) -> list[float]:
        n = round(self.maturity * self.obs_per_year)
        return [(i + 1) / self.obs_per_year for i in range(n)]


def phoenix_AB(paths: torch.Tensor, S0: float, terms: PhoenixTerms, r: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-path discounted redemption (A) and coupon units (B).

    paths: (n_paths, n_obs) spot at the observation dates.
    """
    perf = paths / S0
    n_paths, n_obs = perf.shape
    times = torch.tensor(terms.obs_times, device=perf.device, dtype=perf.dtype)
    disc = torch.exp(-r * times)

    alive = torch.ones(n_paths, dtype=torch.bool, device=perf.device)
    unpaid = torch.zeros(n_paths, dtype=perf.dtype, device=perf.device)  # periods owed
    A = torch.zeros(n_paths, dtype=perf.dtype, device=perf.device)
    B = torch.zeros(n_paths, dtype=perf.dtype, device=perf.device)

    for i in range(n_obs):
        P = perf[:, i]
        unpaid = unpaid + alive
        pay = alive & (P >= terms.coupon_barrier)
        units = unpaid if terms.memory else torch.ones_like(unpaid)
        B = B + torch.where(pay, units * disc[i], 0.0)
        unpaid = torch.where(pay, 0.0, unpaid)

        if i == n_obs - 1:
            redemption = torch.where(P >= terms.put_barrier, torch.ones_like(P), P)
            A = A + torch.where(alive, redemption * disc[i], 0.0)
        elif i + 1 >= terms.autocall_start:
            called = alive & (P >= terms.autocall_barrier)
            A = A + torch.where(called, disc[i], 0.0)
            alive = alive & ~called
    return A, B


@dataclass
class PhoenixQuote:
    A: float
    B: float
    A_se: float
    B_se: float
    fair_coupon: float          # per observation period
    fair_coupon_pa: float       # annualised
    expected_life: float        # years, a useful sanity check for autocalls


def price_phoenix_mc(
    S0: float, r: float, q: float, p: HestonParams, terms: PhoenixTerms,
    margin: float = 0.0, n_paths: int = 2**20, seed: int | None = None, **kw,
) -> PhoenixQuote:
    paths = simulate_heston(S0, r, q, p, terms.obs_times, n_paths, seed=seed, **kw).double()
    A, B = phoenix_AB(paths, S0, terms, r)

    # Expected life: first autocall date, else maturity.
    perf = paths / S0
    times = torch.tensor(terms.obs_times, device=perf.device, dtype=perf.dtype)
    callable_ = torch.arange(len(times), device=perf.device) + 1 >= terms.autocall_start
    hit = (perf >= terms.autocall_barrier) & callable_
    hit[:, -1] = True
    life = times[hit.int().argmax(dim=1)]

    half = n_paths // 2
    se = lambda x: (0.5 * (x[:half] + x[half:])).std().item() / math.sqrt(half)
    a, b = A.mean().item(), B.mean().item()
    c = (1 - margin - a) / b
    return PhoenixQuote(a, b, se(A), se(B), c, c * terms.obs_per_year, life.mean().item())
