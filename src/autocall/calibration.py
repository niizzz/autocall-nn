"""Calibrate Heston to an implied-vol surface.

Objective: vega-weighted price errors, (model - market) / vega, which is a
first-order approximation of implied-vol errors without inverting Black-Scholes
inside the optimisation loop.

The optimiser works in an unconstrained space (log for positive parameters,
tanh for rho) so it can never propose an invalid model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .heston_analytic import HestonParams, bs_price, bs_vega, heston_call, implied_vol


@dataclass
class VolSurface:
    S0: float
    r: float
    q: float
    strikes: np.ndarray       # (n,) absolute strikes
    maturities: np.ndarray    # (n,) years
    vols: np.ndarray          # (n,) implied vols (decimal)


@dataclass
class CalibrationResult:
    params: HestonParams
    rmse_vol: float           # RMSE in implied vol points (decimal)
    max_err_vol: float
    model_vols: np.ndarray
    success: bool
    message: str


def _to_params(x: np.ndarray) -> HestonParams:
    v0, kappa, theta, sigma = np.exp(x[:4])
    return HestonParams(v0, kappa, theta, sigma, float(np.tanh(x[4])))


def _from_params(p: HestonParams) -> np.ndarray:
    return np.array([np.log(p.v0), np.log(p.kappa), np.log(p.theta), np.log(p.sigma), np.arctanh(p.rho)])


def calibrate_heston(surf: VolSurface, x0: HestonParams | None = None, feller_penalty: float = 0.0) -> CalibrationResult:
    """Least-squares Heston calibration. Uses OTM options (calls above forward,
    puts below), which are the liquid quotes; parity makes it equivalent in price.
    """
    K, T = surf.strikes, surf.maturities
    F = surf.S0 * np.exp((surf.r - surf.q) * T)
    is_call = K >= F
    mkt = np.where(is_call, bs_price(surf.S0, K, T, surf.r, surf.q, surf.vols, True),
                   bs_price(surf.S0, K, T, surf.r, surf.q, surf.vols, False))
    vega = np.maximum(bs_vega(surf.S0, K, T, surf.r, surf.q, surf.vols), 1e-4 * surf.S0)

    def model_prices(p):
        c = heston_call(surf.S0, K, T, surf.r, surf.q, p)
        put = c - surf.S0 * np.exp(-surf.q * T) + K * np.exp(-surf.r * T)
        return np.where(is_call, c, put)

    def residuals(x):
        p = _to_params(x)
        res = (model_prices(p) - mkt) / vega
        if feller_penalty:
            res = np.append(res, feller_penalty * max(0.0, 1 - p.feller_ratio()))
        return res

    if x0 is None:
        atm_var = float(np.median(surf.vols[np.argsort(np.abs(np.log(K / F)))[:5]]) ** 2)
        x0 = HestonParams(v0=atm_var, kappa=2.0, theta=atm_var, sigma=0.5, rho=-0.6)
    sol = least_squares(residuals, _from_params(x0), method="trf", x_scale="jac", max_nfev=2000)
    p = _to_params(sol.x)

    prices = model_prices(p)
    model_vols = np.where(is_call, implied_vol(prices, surf.S0, K, T, surf.r, surf.q, True),
                          implied_vol(prices, surf.S0, K, T, surf.r, surf.q, False))
    err = model_vols - surf.vols
    return CalibrationResult(p, float(np.sqrt(np.mean(err**2))), float(np.max(np.abs(err))),
                             model_vols, bool(sol.success), sol.message)


def synthetic_surface(p: HestonParams, S0=5000.0, r=0.025, q=0.03, noise_vol=0.0, seed=0) -> VolSurface:
    """SX5E-like grid generated from known Heston params (to test calibration
    before real data arrives). noise_vol adds Gaussian noise in vol points."""
    mats = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    mny = np.array([0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3])
    T, M = np.meshgrid(mats, mny, indexing="ij")
    K = (M * S0).ravel()
    T = T.ravel()
    # Invert on the OTM side: deep ITM prices are mostly intrinsic and invert badly.
    calls = heston_call(S0, K, T, r, q, p)
    puts = calls - S0 * np.exp(-q * T) + K * np.exp(-r * T)
    otm_call = K >= S0 * np.exp((r - q) * T)
    vols = np.where(otm_call, implied_vol(calls, S0, K, T, r, q, True), implied_vol(puts, S0, K, T, r, q, False))
    vols = vols + np.random.default_rng(seed).normal(0, noise_vol, vols.shape)
    return VolSurface(S0, r, q, K, T, vols)
