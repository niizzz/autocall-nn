"""Numpy-only quoting engine used by the web app (no torch, so it runs on a small CPU host).

Single source of truth for:
  * the product: 2-year Phoenix on SX5E, quarterly observations, memory coupon,
  * the training domain of the neural network (feature ranges + constraints),
  * neural-network inference from exported weights,
  * a CPU Monte Carlo (Andersen QE, same scheme as the GPU trainer) used as a live check.

The training code (src/autocall/dataset.py) imports this module, so the app and the
network can never disagree on what a feature means.

Pricing identity: the note pays, per unit notional,
    PV = A + c * B
A = discounted redemption leg, B = discounted "coupon units" (with memory). Both are
independent of the coupon c, so the fair coupon for an issuer margin m is closed form:
    c* = (1 - m - A) / B
The network learns A and B (plus expected life and probability of loss); no root-finding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MATURITY = 2.0
OBS_PER_YEAR = 4
OBS_TIMES = [(i + 1) / OBS_PER_YEAR for i in range(round(MATURITY * OBS_PER_YEAR))]

# Network inputs. Volatilities enter as vols (sqrt of variances) and kappa in logs:
# both make the response closer to linear, which a small MLP learns faster.
FEATURES = ["vol0", "log_kappa", "vol_lr", "sigma", "rho", "r", "q",
            "coupon_barrier", "autocall_barrier", "ki_barrier", "autocall_start"]
LO = np.array([0.08, math.log(0.2), 0.10, 0.10, -0.95, -0.01, 0.00, 0.50, 0.80, 0.40, 1.0])
HI = np.array([0.50, math.log(8.0), 0.40, 2.00, -0.20, 0.05, 0.05, 0.90, 1.10, 0.90, 4.0])
TARGETS = ["A", "B", "life", "p_loss"]


@dataclass
class Market:
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float
    r: float
    q: float


@dataclass
class Product:
    coupon_barrier: float = 0.70
    autocall_barrier: float = 1.00
    ki_barrier: float = 0.60
    autocall_start: int = 1       # first quarterly observation where early redemption is possible


def features(m: Market, p: Product) -> np.ndarray:
    return np.array([math.sqrt(m.v0), math.log(m.kappa), math.sqrt(m.theta), m.sigma, m.rho, m.r, m.q,
                     p.coupon_barrier, p.autocall_barrier, p.ki_barrier, float(p.autocall_start)])


def domain_violations(x: np.ndarray) -> list[str]:
    """Why a point is outside the training domain (empty list = inside)."""
    out = [f"{n} = {v:.3g} outside [{lo:.3g}, {hi:.3g}]"
           for n, v, lo, hi in zip(FEATURES, x, LO, HI) if not lo - 1e-9 <= v <= hi + 1e-9]
    cb, ab, kb = x[7], x[8], x[9]
    if ab < cb - 1e-9:
        out.append("autocall barrier below coupon barrier")
    if kb > cb + 1e-9:
        out.append("knock-in barrier above coupon barrier")
    return out


def sample_domain(u: np.ndarray) -> np.ndarray:
    """Map points of the unit cube (e.g. Sobol) to valid feature vectors.
    Barriers are sampled conditionally so that ki <= coupon <= autocall always holds."""
    x = LO + u * (HI - LO)
    cb = x[:, 7]
    ab_lo = np.maximum(cb, LO[8])
    x[:, 8] = ab_lo + u[:, 8] * (HI[8] - ab_lo)
    x[:, 9] = LO[9] + u[:, 9] * (cb - LO[9])
    x[:, 10] = 1 + np.minimum(np.floor(u[:, 10] * 4), 3)
    return x


def market_from_features(x: np.ndarray) -> np.ndarray:
    """(n, 11) features -> (n, 7) [v0, kappa, theta, sigma, rho, r, q]."""
    return np.column_stack([x[:, 0] ** 2, np.exp(x[:, 1]), x[:, 2] ** 2, x[:, 3], x[:, 4], x[:, 5], x[:, 6]])


# ------------------------------------------------------------------ payoff

def phoenix_legs(perf: np.ndarray, r: float, p: Product):
    """perf: (n_paths, n_obs) S_t/S_0 at OBS_TIMES. Returns per-path A, B, life, loss flag."""
    n, n_obs = perf.shape
    disc = np.exp(-r * np.array(OBS_TIMES))
    alive = np.ones(n, bool)
    unpaid = np.zeros(n)
    A = np.zeros(n)
    B = np.zeros(n)
    life = np.full(n, OBS_TIMES[-1])
    loss = np.zeros(n, bool)
    for i in range(n_obs):
        P = perf[:, i]
        unpaid += alive
        pay = alive & (P >= p.coupon_barrier)
        B += np.where(pay, unpaid * disc[i], 0.0)
        unpaid = np.where(pay, 0.0, unpaid)
        if i == n_obs - 1:
            loss = alive & (P < p.ki_barrier)
            A += np.where(alive, np.where(loss, P, 1.0) * disc[i], 0.0)
        elif i + 1 >= p.autocall_start:
            called = alive & (P >= p.autocall_barrier)
            A += np.where(called, disc[i], 0.0)
            life = np.where(called, OBS_TIMES[i], life)
            alive &= ~called
    return A, B, life, loss


# ------------------------------------------------------------------ CPU Monte Carlo

def simulate(m: Market, n_paths: int = 40_000, steps_per_year: int = 52, seed: int = 0) -> np.ndarray:
    """Heston paths S_t/S_0 at OBS_TIMES, Andersen QE + martingale correction, antithetic."""
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    kappa, theta, sigma, rho = m.kappa, m.theta, m.sigma, m.rho
    v = np.full(2 * half, m.v0)
    logS = np.zeros(2 * half)
    out = np.empty((2 * half, len(OBS_TIMES)))
    t = 0.0
    for j, t_obs in enumerate(OBS_TIMES):
        n_steps = max(1, math.ceil((t_obs - t) * steps_per_year - 1e-9))
        dt = (t_obs - t) / n_steps
        ekdt = math.exp(-kappa * dt)
        K1 = 0.5 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
        K2 = 0.5 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
        K3 = K4 = 0.5 * dt * (1 - rho**2)
        A = K2 + 0.5 * K4
        for _ in range(n_steps):
            zv = rng.standard_normal(half)
            zx = rng.standard_normal(half)
            zv = np.concatenate([zv, -zv])
            zx = np.concatenate([zx, -zx])
            uv = _ndtr(zv)
            mm = theta + (v - theta) * ekdt
            s2 = v * sigma**2 * ekdt / kappa * (1 - ekdt) + theta * sigma**2 / (2 * kappa) * (1 - ekdt) ** 2
            psi = s2 / mm**2
            quad = psi <= 1.5
            psi_q = np.where(quad, psi, 1.0)
            b2 = 2 / psi_q - 1 + np.sqrt(2 / psi_q) * np.sqrt(2 / psi_q - 1)
            a = mm / (1 + b2)
            psi_e = np.where(quad, 2.0, psi)
            pz = (psi_e - 1) / (psi_e + 1)
            beta = (1 - pz) / mm
            v_next = np.where(quad, a * (np.sqrt(b2) + zv) ** 2,
                              np.where(uv <= pz, 0.0, np.log((1 - pz) / np.maximum(1 - uv, 1e-300)) / beta))
            k0q = -A * b2 * a / np.maximum(1 - 2 * A * a, 1e-6) + 0.5 * np.log(np.maximum(1 - 2 * A * a, 1e-6))
            k0e = -np.log(pz + beta * (1 - pz) / np.maximum(beta - A, 1e-6))
            K0 = np.where(quad, k0q, k0e) - (K1 + 0.5 * K3) * v
            logS += (m.r - m.q) * dt + K0 + K1 * v + K2 * v_next + np.sqrt(K3 * v + K4 * v_next) * zx
            v = v_next
        out[:, j] = np.exp(logS)
        t = t_obs
    return out


def _ndtr(z: np.ndarray) -> np.ndarray:
    # Standard normal CDF without scipy (keeps the app's dependencies to numpy + streamlit).
    return 0.5 * _erfc(-z / math.sqrt(2))


def _erfc(x: np.ndarray) -> np.ndarray:
    # Numerical Recipes erfc, |relative error| < 1.2e-7: plenty for a uniform draw.
    z = np.abs(x)
    t = 1 / (1 + 0.5 * z)
    y = t * np.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (
        -0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    return np.where(x >= 0, y, 2 - y)


@dataclass
class Quote:
    A: float
    B: float
    life: float
    p_loss: float
    margin: float
    A_se: float = 0.0
    B_se: float = 0.0

    @property
    def coupon_pa(self) -> float:
        return (1 - self.margin - self.A) / self.B * OBS_PER_YEAR

    @property
    def coupon_pa_se(self) -> float:
        # Delta method on c = (1 - m - A)/B; A and B are positively correlated, ignoring that is conservative.
        c = (1 - self.margin - self.A) / self.B
        return OBS_PER_YEAR * math.hypot(self.A_se / self.B, c * self.B_se / self.B)


def mc_quote(m: Market, p: Product, margin: float = 0.01, n_paths: int = 40_000, seed: int = 0) -> Quote:
    A, B, life, loss = phoenix_legs(simulate(m, n_paths, seed=seed), m.r, p)
    h = len(A) // 2
    se = lambda z: float(np.std(0.5 * (z[:h] + z[h:]), ddof=1) / math.sqrt(h))
    return Quote(float(A.mean()), float(B.mean()), float(life.mean()), float(loss.mean()), margin, se(A), se(B))


# ------------------------------------------------------------------ neural network

class Network:
    """MLP with SiLU activations, weights exported from the PyTorch trainer as .npz."""

    def __init__(self, path: str | Path):
        w = np.load(path)
        n = int(w["n_layers"])
        self.layers = [(w[f"W{i}"], w[f"b{i}"]) for i in range(n)]
        self.y_mean, self.y_std = w["y_mean"], w["y_std"]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (n, 11) raw features -> (n, 4) [A, B, life, p_loss]."""
        h = 2 * (np.atleast_2d(x) - LO) / (HI - LO) - 1
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = h / (1 + np.exp(-h))          # SiLU
        return h * self.y_std + self.y_mean

    def quote(self, m: Market, p: Product, margin: float = 0.01) -> Quote:
        A, B, life, pl = self(features(m, p)[None])[0]
        return Quote(float(A), float(B), float(life), float(np.clip(pl, 0, 1)), margin)
