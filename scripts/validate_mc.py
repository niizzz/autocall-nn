"""Validation numbers for the report: MC vs analytic Heston, step-size convergence, speed."""
import time

import torch

from autocall import HestonParams, PhoenixTerms, heston_call, heston_put, mc_european, price_phoenix_mc

P = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.6, rho=-0.7)
S0, r, q = 100.0, 0.025, 0.03
N = 2**21

print(f"Feller ratio = {P.feller_ratio():.2f} (<1: variance touches 0, the hard case for MC)\n")
print("1) MC (QE, weekly steps, 2M paths) vs semi-analytic")
print(f"{'K':>5} {'T':>5} {'analytic':>10} {'MC':>10} {'err/SE':>8}")
for K, T in [(60, 3), (80, 3), (100, 0.25), (100, 1), (100, 3), (120, 3), (130, 5)]:
    call = K >= S0
    ref = float(heston_call(S0, K, T, r, q, P) if call else heston_put(S0, K, T, r, q, P))
    mc, se = mc_european(S0, K, T, r, q, P, N, call=call, seed=7)
    print(f"{K:>5} {T:>5} {ref:>10.4f} {mc:>10.4f} {(mc - ref) / se:>8.2f}")

print("\n2) Discretisation bias vs steps per year (K=80 put, T=3)")
ref = float(heston_put(S0, 80, 3, r, q, P))
for spy in [4, 12, 26, 52, 252]:
    mc, se = mc_european(S0, 80, 3, r, q, P, N, call=False, seed=7, steps_per_year=spy)
    print(f"  {spy:>4} steps/yr: bias = {mc - ref:+.4f}  (SE {se:.4f})")

print("\n3) Phoenix 3Y quarterly, CB 70 / AC 100 / PB 60, margin 1%")
terms = PhoenixTerms()
price_phoenix_mc(S0, r, q, P, terms, n_paths=2**14)  # warm-up (CUDA init)
torch.cuda.synchronize()
t0 = time.perf_counter()
qt = price_phoenix_mc(S0, r, q, P, terms, margin=0.01, n_paths=2**20, seed=11)
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"  A = {qt.A:.5f} +/- {qt.A_se:.5f}   B = {qt.B:.5f} ± {qt.B_se:.5f}")
print(f"  fair coupon = {qt.fair_coupon_pa:.2%} p.a.   expected life = {qt.expected_life:.2f}y")
print(f"  1M paths x 156 weekly steps on {torch.cuda.get_device_name(0)}: {dt*1000:.0f} ms")
