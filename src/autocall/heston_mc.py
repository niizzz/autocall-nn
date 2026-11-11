"""GPU Monte Carlo simulation of Heston paths (PyTorch).

Discretisation: Andersen (2008) Quadratic-Exponential (QE) scheme for the
variance, with the martingale-corrected log-spot step. Compared with plain Euler:
  * variance never goes negative (no truncation hack needed),
  * it stays accurate with coarse time steps (weekly steps are plenty),
  * E[S_t] = F_t holds exactly step by step (martingale correction), which
    matters for autocallables because the autocall/coupon barriers sit near the
    forward.

Antithetic variates: the second half of the paths reuses the negated normals,
which cuts variance for monotone payoffs at no extra simulation cost.
"""
from __future__ import annotations

import math

import torch

from .heston_analytic import HestonParams

PSI_C = 1.5  # Andersen's switching threshold between the two QE branches


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def simulate_heston(
    S0: float,
    r: float,
    q: float,
    p: HestonParams,
    obs_times: list[float] | torch.Tensor,
    n_paths: int,
    steps_per_year: int = 52,
    seed: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Simulate S at the requested observation times.

    Returns a tensor of shape (n_paths, len(obs_times)). Only the observation
    dates are stored, so memory is O(n_paths * n_obs) regardless of step count.
    """
    device = device or default_device()
    obs = torch.as_tensor(obs_times, dtype=torch.float64).tolist()
    if any(b <= a for a, b in zip([0.0] + obs, obs)):
        raise ValueError("obs_times must be strictly increasing and > 0")
    if n_paths % 2:
        raise ValueError("n_paths must be even (antithetic pairs)")

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    kappa, theta, sigma, rho = p.kappa, p.theta, p.sigma, p.rho
    half = n_paths // 2
    v = torch.full((n_paths,), p.v0, device=device, dtype=dtype)
    logS = torch.full((n_paths,), math.log(S0), device=device, dtype=dtype)
    out = torch.empty((n_paths, len(obs)), device=device, dtype=dtype)

    t = 0.0
    for j, t_obs in enumerate(obs):
        # Split [t, t_obs] into equal steps so observation dates are hit exactly.
        n_steps = max(1, math.ceil((t_obs - t) * steps_per_year - 1e-9))
        dt = (t_obs - t) / n_steps
        ekdt = math.exp(-kappa * dt)
        # Constants of the log-spot step (gamma1 = gamma2 = 1/2, trapezoidal rule).
        K1 = 0.5 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
        K2 = 0.5 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
        K3 = 0.5 * dt * (1 - rho**2)
        K4 = K3
        A = K2 + 0.5 * K4

        for _ in range(n_steps):
            zv = torch.randn(half, generator=gen, device=device, dtype=dtype)
            zx = torch.randn(half, generator=gen, device=device, dtype=dtype)
            zv = torch.cat([zv, -zv])
            zx = torch.cat([zx, -zx])
            uv = torch.special.ndtr(zv)  # uniform for the exponential branch

            # Conditional mean / variance of v_{t+dt} given v_t (exact CIR moments).
            m = theta + (v - theta) * ekdt
            s2 = v * sigma**2 * ekdt / kappa * (1 - ekdt) + theta * sigma**2 / (2 * kappa) * (1 - ekdt) ** 2
            psi = s2 / m**2
            quad = psi <= PSI_C

            # Branch 1 (psi small): v' = a (b + Z)^2, a non-central chi-square proxy.
            psi_q = torch.where(quad, psi, torch.ones_like(psi))
            b2 = 2 / psi_q - 1 + torch.sqrt(2 / psi_q) * torch.sqrt(2 / psi_q - 1)
            a = m / (1 + b2)
            v_quad = a * (torch.sqrt(b2) + zv) ** 2

            # Branch 2 (psi large, v near 0): point mass at 0 + exponential tail.
            psi_e = torch.where(quad, 2 * torch.ones_like(psi), psi)
            pz = (psi_e - 1) / (psi_e + 1)
            beta = (1 - pz) / m
            v_exp = torch.where(uv <= pz, torch.zeros_like(v), torch.log((1 - pz) / (1 - uv).clamp_min(1e-30)) / beta)

            v_next = torch.where(quad, v_quad, v_exp)

            # Martingale correction: choose K0 so that E[exp(dlogS - (r-q)dt) | v] = 1.
            K0_quad = -A * b2 * a / (1 - 2 * A * a) + 0.5 * torch.log(1 - 2 * A * a)
            K0_exp = -torch.log(pz + beta * (1 - pz) / (beta - A))
            K0 = torch.where(quad, K0_quad, K0_exp) - (K1 + 0.5 * K3) * v

            logS = logS + (r - q) * dt + K0 + K1 * v + K2 * v_next + torch.sqrt(K3 * v + K4 * v_next) * zx
            v = v_next

        out[:, j] = torch.exp(logS)
        t = t_obs
    return out


def mc_european(S0, K, T, r, q, p: HestonParams, n_paths=2**20, call=True, **kw):
    """European option by MC; returns (price, standard error). For validation only."""
    S_T = simulate_heston(S0, r, q, p, [T], n_paths, **kw)[:, 0].double()
    payoff = (S_T - K).clamp_min(0) if call else (K - S_T).clamp_min(0)
    disc = math.exp(-r * T)
    # Standard error over antithetic pair averages (pairs are not independent).
    half = n_paths // 2
    pair = 0.5 * (payoff[:half] + payoff[half:])
    return disc * pair.mean().item(), disc * pair.std().item() / math.sqrt(half)


def simulate_heston_batch(
    params: torch.Tensor,
    obs_times: list[float],
    paths_per_set: int,
    steps_per_year: int = 52,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Same QE scheme as `simulate_heston`, but for many parameter sets at once.

    params: (n_sets, 7) tensor of [v0, kappa, theta, sigma, rho, r, q], on the target device.
    Returns S_t / S_0 at obs_times, shape (n_sets, paths_per_set, n_obs).
    Antithetic pairs live along the path axis: path j and j + paths_per_set/2.
    Used to generate the neural-network training set (one GPU pass prices hundreds of products).
    """
    if paths_per_set % 2:
        raise ValueError("paths_per_set must be even (antithetic pairs)")
    device = params.device
    n_sets, half = params.shape[0], paths_per_set // 2
    col = lambda i: params[:, i].to(dtype).unsqueeze(1)          # (n_sets, 1), broadcasts over paths
    v0, kappa, theta, sigma, rho, r, q = (col(i) for i in range(7))

    v = v0.expand(n_sets, paths_per_set).clone()
    logS = torch.zeros((n_sets, paths_per_set), device=device, dtype=dtype)
    out = torch.empty((n_sets, paths_per_set, len(obs_times)), device=device, dtype=dtype)

    t = 0.0
    for j, t_obs in enumerate(obs_times):
        n_steps = max(1, math.ceil((t_obs - t) * steps_per_year - 1e-9))
        dt = (t_obs - t) / n_steps
        ekdt = torch.exp(-kappa * dt)
        K1 = 0.5 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
        K2 = 0.5 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
        K3 = 0.5 * dt * (1 - rho**2)
        K4 = K3
        A = K2 + 0.5 * K4

        for _ in range(n_steps):
            zv = torch.randn((n_sets, half), generator=generator, device=device, dtype=dtype)
            zx = torch.randn((n_sets, half), generator=generator, device=device, dtype=dtype)
            zv = torch.cat([zv, -zv], dim=1)
            zx = torch.cat([zx, -zx], dim=1)
            uv = torch.special.ndtr(zv)

            m = theta + (v - theta) * ekdt
            s2 = v * sigma**2 * ekdt / kappa * (1 - ekdt) + theta * sigma**2 / (2 * kappa) * (1 - ekdt) ** 2
            psi = s2 / m**2
            quad = psi <= PSI_C

            psi_q = torch.where(quad, psi, torch.ones_like(psi))
            b2 = 2 / psi_q - 1 + torch.sqrt(2 / psi_q) * torch.sqrt(2 / psi_q - 1)
            a = m / (1 + b2)
            v_quad = a * (torch.sqrt(b2) + zv) ** 2

            psi_e = torch.where(quad, 2 * torch.ones_like(psi), psi)
            pz = (psi_e - 1) / (psi_e + 1)
            beta = (1 - pz) / m
            v_exp = torch.where(uv <= pz, torch.zeros_like(v), torch.log((1 - pz) / (1 - uv).clamp_min(1e-30)) / beta)
            v_next = torch.where(quad, v_quad, v_exp)

            # The martingale correction needs 1 - 2Aa > 0 and beta > A; with huge vol-of-vol
            # these can fail, so clamp (only bites far outside realistic parameters).
            K0_quad = -A * b2 * a / (1 - 2 * A * a).clamp_min(1e-6) + 0.5 * torch.log((1 - 2 * A * a).clamp_min(1e-6))
            K0_exp = -torch.log(pz + beta * (1 - pz) / (beta - A).clamp_min(1e-6))
            K0 = torch.where(quad, K0_quad, K0_exp) - (K1 + 0.5 * K3) * v

            logS = logS + (r - q) * dt + K0 + K1 * v + K2 * v_next + torch.sqrt(K3 * v + K4 * v_next) * zx
            v = v_next

        out[:, :, j] = torch.exp(logS)
        t = t_obs
    return out
