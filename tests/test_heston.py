import numpy as np
import pytest
from scipy.integrate import quad

from autocall import HestonParams, heston_call, heston_put, mc_european
from autocall.heston_analytic import bs_price, heston_cf

P = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.6, rho=-0.7)  # Feller violated on purpose
S0, r, q = 100.0, 0.025, 0.03


def test_cf_is_normalised():
    # phi(0) = 1 and phi(-i) = E[S_T / F] = 1 (martingale)
    assert abs(heston_cf(np.array(0.0), 1.0, P) - 1) < 1e-12
    assert abs(heston_cf(np.array(-1j), 1.0, P) - 1) < 1e-12


def test_quadrature_matches_adaptive_integration():
    K, T = 80.0, 0.25
    F = S0 * np.exp((r - q) * T)
    X = np.log(F / K)
    f = lambda u: np.real(np.exp(1j * u * X) * heston_cf(u - 0.5j, T, P)) / (u**2 + 0.25)
    ref = np.exp(-r * T) * (F - np.sqrt(F * K) / np.pi * quad(f, 0, np.inf, limit=500)[0])
    assert heston_call(S0, K, T, r, q, P) == pytest.approx(ref, abs=1e-8)


def test_black_scholes_limit():
    # sigma -> 0 and v0 = theta: Heston collapses to Black-Scholes with vol sqrt(theta)
    p = HestonParams(0.04, 1.0, 0.04, 1e-4, 0.0)
    K = np.array([70, 100, 130.0])
    assert np.allclose(heston_call(S0, K, 2.0, r, q, p), bs_price(S0, K, 2.0, r, q, 0.2), atol=1e-6)


def test_put_call_parity_and_bounds():
    K = np.linspace(50, 150, 11)
    c, p = heston_call(S0, K, 1.0, r, q, P), heston_put(S0, K, 1.0, r, q, P)
    assert np.all(c >= np.maximum(S0 * np.exp(-q) - K * np.exp(-r), 0) - 1e-10)
    assert np.all(p >= -1e-10)
    assert np.all(np.diff(c) < 0)  # calls decrease in strike


@pytest.mark.parametrize("K,T", [(60, 3.0), (100, 1.0), (100, 3.0), (130, 3.0), (90, 0.25)])
def test_mc_matches_analytic(K, T):
    call = K >= S0
    mc, se = mc_european(S0, K, T, r, q, P, n_paths=2**20, call=call, seed=1)
    ref = heston_call(S0, K, T, r, q, P) if call else heston_put(S0, K, T, r, q, P)
    assert abs(mc - float(ref)) < 4 * se + 2e-3 * S0 * 0.01, (mc, float(ref), se)
