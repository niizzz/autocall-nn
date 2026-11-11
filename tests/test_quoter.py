"""The app engine (numpy) and the trainer (torch) must agree, and both must be right."""
import math

import numpy as np
import torch

from autocall import HestonParams, heston_call
from autocall.dataset import phoenix_legs_batch, quoter
from autocall.heston_mc import simulate_heston_batch

MKT = quoter.Market(v0=0.04, kappa=1.5, theta=0.05, sigma=0.6, rho=-0.7, r=0.025, q=0.02)
PROD = quoter.Product(coupon_barrier=0.7, autocall_barrier=1.0, ki_barrier=0.6, autocall_start=2)


def test_hand_cases_2y():
    p = quoter.Product(0.7, 1.0, 0.6, autocall_start=2)
    paths = np.array([
        [1.10, 1.20, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2],  # above at obs 1 but non-call -> calls at obs 2, 2 coupons
        [0.80, 0.90, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],  # 8 coupons, par
        [0.50, 0.50, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],  # no coupons, loses 50%
        [0.50, 0.50, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75],  # memory: 8 coupons at maturity (above 70%), par
        [0.50, 0.50, 0.5, 1.05, 1.2, 1.2, 1.2, 1.2],  # memory: 4 coupons + autocall at obs 4
    ])
    A, B, life, loss = quoter.phoenix_legs(paths, 0.0, p)
    assert A.tolist() == [1.0, 1.0, 0.5, 1.0, 1.0]
    assert B.tolist() == [2.0, 8.0, 0.0, 8.0, 4.0]
    assert life.tolist() == [0.5, 2.0, 2.0, 2.0, 1.0]
    assert loss.tolist() == [False, False, True, False, False]


def test_torch_batch_payoff_equals_numpy():
    rng = np.random.default_rng(0)
    perf = np.exp(rng.normal(0, 0.25, (2, 1000, 8)).cumsum(axis=2))
    prods = [PROD, quoter.Product(0.6, 0.9, 0.5, 1)]
    x = np.stack([quoter.features(MKT, p) for p in prods])
    y, _ = phoenix_legs_batch(torch.tensor(perf), torch.tensor(x))
    for k, p in enumerate(prods):
        A, B, life, loss = quoter.phoenix_legs(perf[k], MKT.r, p)
        assert np.allclose(y[k].numpy(), [A.mean(), B.mean(), life.mean(), loss.mean()], atol=1e-12)


def _european_from_perf(perf_T, K, r, T):
    pay = np.maximum(perf_T - K, 0)
    h = len(pay) // 2
    pair = 0.5 * (pay[:h] + pay[h:])
    return math.exp(-r * T) * pair.mean(), math.exp(-r * T) * pair.std() / math.sqrt(h)


def test_numpy_mc_matches_analytic_heston():
    perf = quoter.simulate(MKT, n_paths=200_000, seed=1)
    p = HestonParams(MKT.v0, MKT.kappa, MKT.theta, MKT.sigma, MKT.rho)
    for j, K in [(3, 0.9), (7, 1.0), (7, 1.2)]:
        T = quoter.OBS_TIMES[j]
        mc, se = _european_from_perf(perf[:, j], K, MKT.r, T)
        exact = heston_call(1.0, K, T, MKT.r, MKT.q, p)
        assert abs(mc - exact) < 3.5 * se, (K, T, mc, exact, se)


def test_torch_batch_mc_matches_analytic_heston():
    params = torch.tensor([[MKT.v0, MKT.kappa, MKT.theta, MKT.sigma, MKT.rho, MKT.r, MKT.q],
                           [0.09, 4.0, 0.03, 1.4, -0.7, 0.03, 0.02]], dtype=torch.float64)
    gen = torch.Generator().manual_seed(2)
    perf = simulate_heston_batch(params, quoter.OBS_TIMES, 200_000, generator=gen, dtype=torch.float64).numpy()
    for k in range(2):
        v0, kappa, theta, sigma, rho, r, q = params[k].tolist()
        T = quoter.OBS_TIMES[-1]
        mc, se = _european_from_perf(perf[k, :, -1], 1.0, r, T)
        exact = heston_call(1.0, 1.0, T, r, q, HestonParams(v0, kappa, theta, sigma, rho))
        assert abs(mc - exact) < 3.5 * se, (k, mc, exact, se)


def test_sampled_domain_is_valid():
    x = quoter.sample_domain(np.random.default_rng(0).random((5000, 11)))
    assert all(not quoter.domain_violations(row) for row in x)
    assert set(np.unique(x[:, 10])) == {1.0, 2.0, 3.0, 4.0}


def test_fair_coupon_reprices_to_par():
    q = quoter.mc_quote(MKT, PROD, margin=0.01, n_paths=20_000, seed=3)
    c = q.coupon_pa / quoter.OBS_PER_YEAR
    assert math.isclose(q.A + c * q.B, 1 - 0.01, rel_tol=1e-12)
    assert 0.0 < q.coupon_pa < 0.3 and 0.25 <= q.life <= 2.0 and 0 <= q.p_loss < 0.5


def test_numpy_network_equals_torch_and_is_accurate_on_a_known_point():
    """The app's numpy forward pass must reproduce the PyTorch network it was exported from."""
    from pathlib import Path
    import pytest
    path = Path(quoter.__file__).with_name("model.npz")
    if not path.exists():
        pytest.skip("no trained model yet")
    net = quoter.Network(path)
    w = np.load(path)
    x = quoter.sample_domain(np.random.default_rng(1).random((64, 11)))
    h = torch.tensor(2 * (x - quoter.LO) / (quoter.HI - quoter.LO) - 1)
    n = int(w["n_layers"])
    for i in range(n):
        h = h @ torch.tensor(w[f"W{i}"]).T + torch.tensor(w[f"b{i}"])
        if i < n - 1:
            h = torch.nn.functional.silu(h)
    assert np.allclose(net(x), h.numpy() * w["y_std"] + w["y_mean"], atol=1e-10)
    # And it agrees with a fresh Monte Carlo on an in-domain point (within MC error + a few bp).
    qn = net.quote(MKT, PROD, margin=0.01)
    qm = quoter.mc_quote(MKT, PROD, margin=0.01, n_paths=100_000, seed=9)
    assert abs(qn.coupon_pa - qm.coupon_pa) < 3 * qm.coupon_pa_se + 0.001
