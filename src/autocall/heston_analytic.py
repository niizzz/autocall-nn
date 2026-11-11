"""Semi-analytic Heston prices for European calls/puts.

This is the ground truth the Monte Carlo pricer is validated against, and the
fast pricer used inside calibration (thousands of evaluations).

Model (risk-neutral):
    dS = (r - q) S dt + sqrt(v) S dW1
    dv = kappa (theta - v) dt + sigma sqrt(v) dW2,     d<W1, W2> = rho dt

Pricing uses Lewis (2000) single-integral formula with forward F = S e^{(r-q)T}:
    C = e^{-rT} [ F - sqrt(F K) / pi * int_0^inf Re( e^{i u X} phi(u - i/2) ) / (u^2 + 1/4) du ]
with X = ln(F/K) and phi the characteristic function of ln(S_T / F).
The characteristic function uses the "little Heston trap" form (Albrecher et al.
2007), which avoids the branch-cut discontinuity of the original formula.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class HestonParams:
    v0: float      # initial variance
    kappa: float   # mean-reversion speed
    theta: float   # long-run variance
    sigma: float   # vol of variance ("vol of vol")
    rho: float     # spot/variance correlation

    def feller_ratio(self) -> float:
        """2 kappa theta / sigma^2; >= 1 means variance never hits zero."""
        return 2 * self.kappa * self.theta / self.sigma**2

    def as_array(self) -> np.ndarray:
        return np.array([self.v0, self.kappa, self.theta, self.sigma, self.rho])


def heston_cf(u: np.ndarray, T: np.ndarray, p: HestonParams) -> np.ndarray:
    """E[exp(i u ln(S_T/F))] under Heston, broadcasting over u and T."""
    kappa, theta, sigma, rho, v0 = p.kappa, p.theta, p.sigma, p.rho, p.v0
    beta = kappa - 1j * rho * sigma * u
    d = np.sqrt(beta**2 + sigma**2 * (1j * u + u**2))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    C = kappa * theta / sigma**2 * ((beta - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (beta - d) / sigma**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


# Gauss-Legendre nodes on [0, U_MAX]: fixed quadrature lets us price a whole
# surface in one vectorised call (fast enough for calibration loops).
_U_MAX = 200.0
_N_NODES = 512
_x, _w = np.polynomial.legendre.leggauss(_N_NODES)
_U = 0.5 * _U_MAX * (_x + 1)
_W = 0.5 * _U_MAX * _w


def heston_call(S: float, K, T, r: float, q: float, p: HestonParams) -> np.ndarray:
    """European call price(s). K and T broadcast against each other."""
    K, T = np.broadcast_arrays(np.asarray(K, float), np.asarray(T, float))
    F = S * np.exp((r - q) * T)
    X = np.log(F / K)
    u = _U.reshape((1,) * K.ndim + (-1,))
    integrand = np.real(np.exp(1j * u * X[..., None]) * heston_cf(u - 0.5j, T[..., None], p)) / (u**2 + 0.25)
    integral = integrand @ _W
    return np.exp(-r * T) * (F - np.sqrt(F * K) / np.pi * integral)


def heston_put(S: float, K, T, r: float, q: float, p: HestonParams) -> np.ndarray:
    """Put via put-call parity."""
    K, T = np.broadcast_arrays(np.asarray(K, float), np.asarray(T, float))
    return heston_call(S, K, T, r, q, p) - S * np.exp(-q * T) + K * np.exp(-r * T)


# ---------------------------------------------------------------- Black-Scholes

def bs_price(S, K, T, r, q, vol, call=True):
    S, K, T, vol = (np.asarray(a, float) for a in (S, K, T, vol))
    sd = vol * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / sd + 0.5 * sd
    d2 = d1 - sd
    if call:
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_vega(S, K, T, r, q, vol):
    S, K, T, vol = (np.asarray(a, float) for a in (S, K, T, vol))
    sd = vol * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / sd + 0.5 * sd
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, S, K, T, r, q, call=True, tol=1e-10, max_iter=100):
    """Vectorised implied vol by bisection (robust; Newton can diverge in the wings)."""
    price, K, T = np.broadcast_arrays(np.asarray(price, float), np.asarray(K, float), np.asarray(T, float))
    lo = np.full(price.shape, 1e-4)
    hi = np.full(price.shape, 5.0)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        too_high = bs_price(S, K, T, r, q, mid, call) > price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
        if np.max(hi - lo) < tol:
            break
    return 0.5 * (lo + hi)
