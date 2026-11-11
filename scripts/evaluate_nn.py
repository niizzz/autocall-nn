"""Evaluate the trained network: accuracy, speed, extrapolation, market presets.

    python scripts/evaluate_nn.py
Writes app/assets/*.png (shown in the web app and the report) and app/assets/metrics.json.
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import quoter  # noqa: E402
from autocall.dataset import label  # noqa: E402

ASSETS = ROOT / "app" / "assets"
MARGIN = 0.01
STD_PRODUCT = quoter.Product(coupon_barrier=0.70, autocall_barrier=1.00, ki_barrier=0.60, autocall_start=2)

PAPER, INK, NAVY, MAGENTA, GREY = "#faf8f4", "#1b1f2a", "#1f2a44", "#c2185b", "#8a8f99"
plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e2da",
    "font.family": "serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def coupon_bp(y, margin=MARGIN):
    """Fair coupon in % p.a. from [A, B, ...] rows."""
    return (1 - margin - y[:, 0]) / y[:, 1] * quoter.OBS_PER_YEAR * 100


def mc_rows(x, paths=262_144, seed=7):
    y, _ = label(np.atleast_2d(x), paths, sets_per_batch=8, seed=seed, verbose=False)
    return y


T0 = time.perf_counter()


def tick(what):
    print(f"[{time.perf_counter() - T0:6.1f}s] {what}", flush=True)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    net = quoter.Network(ROOT / "app" / "model.npz")
    te = np.load(ROOT / "data" / "training" / "test.npz")
    x, y = te["x"], te["y"]
    y_nn = net(x)
    c_true, c_nn = coupon_bp(y), coupon_bp(y_nn)

    # A Monte Carlo of training quality (16,384 paths) on the same test points, for comparison.
    y16 = label(x, 16_384, sets_per_batch=128, seed=11, verbose=False)[0]
    c16 = coupon_bp(y16)
    # Noise floor: SE of the test labels themselves, in coupon terms.
    c_se_truth = te["a_se"] / y[:, 1] * quoter.OBS_PER_YEAR * 100

    e_nn, e16 = (c_nn - c_true) * 100, (c16 - c_true) * 100     # basis points p.a.
    m = {
        "n_test": int(len(x)),
        "coupon_nn_mae_bp": float(np.mean(np.abs(e_nn))), "coupon_nn_rmse_bp": float(np.sqrt(np.mean(e_nn**2))),
        "coupon_nn_p95_bp": float(np.percentile(np.abs(e_nn), 95)), "coupon_nn_max_bp": float(np.max(np.abs(e_nn))),
        "coupon_mc16k_mae_bp": float(np.mean(np.abs(e16))), "coupon_mc16k_rmse_bp": float(np.sqrt(np.mean(e16**2))),
        "test_label_se_bp_median": float(np.median(c_se_truth) * 100),
        "coupon_range_pct": [float(np.percentile(c_true, 1)), float(np.percentile(c_true, 99))],
    }
    for k, name in enumerate(quoter.TARGETS):
        m[f"{name}_mae"] = float(np.mean(np.abs(y_nn[:, k] - y[:, k])))

    # ---- Figure: accuracy
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(c_true, c_nn, s=3, alpha=0.4, color=NAVY)
    lim = [np.percentile(c_true, 0.5), np.percentile(c_true, 99.5)]
    ax[0].plot(lim, lim, color=MAGENTA, lw=1)
    ax[0].set(xlim=lim, ylim=lim, xlabel="Monte Carlo fair coupon (% p.a., 262k paths)",
              ylabel="Neural network (% p.a.)", title=f"4,096 unseen products: MAE {m['coupon_nn_mae_bp']:.1f} bp")
    bins = np.linspace(-60, 60, 81)
    ax[1].hist(np.clip(e16, -60, 60), bins, color=GREY, alpha=0.6, label=f"Monte Carlo 16k paths (MAE {m['coupon_mc16k_mae_bp']:.1f} bp)")
    ax[1].hist(np.clip(e_nn, -60, 60), bins, color=MAGENTA, alpha=0.75, label=f"Neural network (MAE {m['coupon_nn_mae_bp']:.1f} bp)")
    ax[1].set(xlabel="coupon error vs 262k-path MC (bp p.a.)", ylabel="count", title="Error distribution")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "accuracy.png", dpi=150)
    plt.close(fig)

    tick("accuracy")
    # ---- Speed
    one = x[:1]
    t = time.perf_counter(); [net(one) for _ in range(2000)]; nn_one = (time.perf_counter() - t) / 2000
    big = x[np.arange(10_000) % len(x)]
    t = time.perf_counter(); net(big); nn_10k = time.perf_counter() - t
    mk = quoter.Market(*quoter.market_from_features(one)[0])
    t = time.perf_counter(); quoter.mc_quote(mk, STD_PRODUCT, n_paths=40_000); mc_cpu = time.perf_counter() - t
    mc_rows(one); torch.cuda.synchronize()
    t = time.perf_counter(); mc_rows(one); torch.cuda.synchronize(); mc_gpu = time.perf_counter() - t
    m.update(nn_one_ms=nn_one * 1e3, nn_10k_s=nn_10k, mc_cpu_40k_s=mc_cpu, mc_gpu_262k_s=mc_gpu)

    tick("speed")
    # ---- Market presets (standard product, non-call 6M)
    presets = json.loads((ROOT / "app" / "presets.json").read_text())
    rows = []
    for asof, p in presets.items():
        mk = quoter.Market(p["v0"], p["kappa"], p["theta"], p["sigma"], p["rho"], p["r"], p["q"])
        xf = quoter.features(mk, STD_PRODUCT)
        ymc = mc_rows(xf)
        rows.append({"asof": asof, "in_domain": not quoter.domain_violations(xf),
                     "coupon_mc": float(coupon_bp(ymc)[0]), "coupon_nn": float(coupon_bp(net(xf))[0]),
                     "life_mc": float(ymc[0, 2]), "p_loss_mc": float(ymc[0, 3])})
    m["presets"] = rows
    tick("presets")

    # ---- Extrapolation: walk in feature space from today's market to the COVID-crash market
    base, crash = presets["2026-10-28"], presets["2020-03-16"]
    to_mk = lambda p: quoter.Market(p["v0"], p["kappa"], p["theta"], p["sigma"], p["rho"], p["r"], p["q"])
    x0, x1 = quoter.features(to_mk(base), STD_PRODUCT), quoter.features(to_mk(crash), STD_PRODUCT)
    w = np.linspace(0, 1, 41)
    X = x0 + w[:, None] * (x1 - x0)
    inside = np.array([not quoter.domain_violations(r) for r in X])
    exit_w = w[~inside][0]
    c_mc = coupon_bp(label(X, 262_144, sets_per_batch=8, seed=5, verbose=False)[0])
    c_nn = coupon_bp(net(X))
    m["walk_max_err_bp_inside"] = float(np.max(np.abs(c_nn - c_mc)[inside]) * 100)
    m["walk_err_bp_at_crash"] = float(abs(c_nn[-1] - c_mc[-1]) * 100)

    # Smoothness: one input (vol-of-vol) swept at today's market, network vs a 65k-path MC
    grid = np.linspace(0.10, 2.0, 40)
    Xs = np.repeat(x0[None], len(grid), 0)
    Xs[:, 3] = grid
    s_mc = coupon_bp(label(Xs, 65_536, sets_per_batch=40, seed=6, verbose=False)[0])

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    a = ax[0]
    a.axvspan(exit_w, 1, color=MAGENTA, alpha=0.07)
    a.axvline(exit_w, color=MAGENTA, ls="--", lw=0.8)
    a.annotate("outside training range", xy=(exit_w, 0.04), xycoords=("data", "axes fraction"),
               xytext=(6, 0), textcoords="offset points", color=MAGENTA, fontsize=8)
    a.plot(w, c_mc, "o", ms=3, color=NAVY, label="Monte Carlo (262k paths)")
    a.plot(w, c_nn, color=MAGENTA, lw=1.8, label="Neural network")
    a.set(xlabel="share of the way from 28 Oct 2026 to 16 Mar 2020 (all inputs)", ylabel="fair coupon (% p.a.)",
          title="Walking into the COVID crash")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a = ax[1]
    a.plot(grid, s_mc, "o", ms=3, color=NAVY, label="Monte Carlo (65k paths)")
    a.plot(grid, coupon_bp(net(Xs)), color=MAGENTA, lw=1.8, label="Neural network")
    a.set(xlabel=r"vol-of-vol $\sigma$ (other inputs: 28 Oct 2026)", ylabel="fair coupon (% p.a.)",
          title="Smooth where Monte Carlo is noisy")
    a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "extrapolation.png", dpi=150)
    plt.close(fig)
    tick("extrapolation")

    # ---- Training curve
    h = json.loads((ROOT / "data" / "training" / "history.json").read_text())
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.semilogy(h["train"], color=GREY, label="train")
    ax.semilogy(h["val"], color=MAGENTA, label="validation")
    ax.set(xlabel="epoch", ylabel="MSE (standardised)", title="Training")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "training.png", dpi=150)
    plt.close(fig)
    m["train_seconds"] = h["seconds"]

    (ASSETS / "metrics.json").write_text(json.dumps(m, indent=2))
    tick("done")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
