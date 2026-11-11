import numpy as np
import torch

from autocall import HestonParams, PhoenixTerms, phoenix_AB, price_phoenix_mc

T3 = PhoenixTerms(maturity=1.0, obs_per_year=4, coupon_barrier=0.7, autocall_barrier=1.0, put_barrier=0.6)


def ab(rows, terms=T3, r=0.0):
    A, B = phoenix_AB(torch.tensor(rows, dtype=torch.float64), 1.0, terms, r)
    return A.tolist(), B.tolist()


def test_hand_cases():
    A, B = ab([
        [1.10, 1.2, 1.2, 1.2],   # autocalls at obs 1: redemption 1, one coupon
        [0.80, 0.9, 0.9, 0.9],   # coupons every period, never calls, redeems 1
        [0.50, 0.5, 0.5, 0.5],   # no coupon, ends below put barrier -> pays 0.5
        [0.50, 0.5, 1.05, 1.2],  # memory: obs 3 pays 3 coupons and autocalls
        [0.50, 0.5, 0.5, 0.75],  # memory at maturity: 4 coupons, redeems at par
    ])
    assert A == [1.0, 1.0, 0.5, 1.0, 1.0]
    assert B == [1.0, 4.0, 0.0, 3.0, 4.0]


def test_no_memory():
    terms = PhoenixTerms(maturity=1.0, obs_per_year=4, memory=False)
    _, B = ab([[0.5, 0.5, 1.05, 1.2]], terms)
    assert B == [1.0]


def test_discounting():
    A, B = ab([[1.10, 1, 1, 1]], r=0.04)
    assert np.isclose(A[0], np.exp(-0.04 * 0.25)) and np.isclose(B[0], np.exp(-0.04 * 0.25))


def test_linearity_and_fair_coupon_is_sensible():
    p = HestonParams(0.04, 1.5, 0.05, 0.6, -0.7)
    qt = price_phoenix_mc(100.0, 0.025, 0.03, p, PhoenixTerms(), margin=0.01, n_paths=2**18, seed=3)
    # Investor is short a put, so redemption is worth less than a zero-coupon bond
    assert qt.A < np.exp(-0.025 * qt.expected_life)
    assert 0.0 < qt.fair_coupon_pa < 0.25
    assert 0.25 <= qt.expected_life <= 3.0
