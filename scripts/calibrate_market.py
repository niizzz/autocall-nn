"""Calibrate Heston to the four Bloomberg OVDV snapshots and save params + fit figures.

    python scripts/calibrate_market.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from autocall.calibration import calibrate_heston
from autocall.market import DATA_DIR, SNAPSHOTS, load_snapshot

FIG_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"
MIN_T = 1 / 12   # below 1M, weeklies are driven by event risk that a diffusion cannot fit
MAX_T = 3.0      # the product is a 2Y note: fit where it matters, not 10Y options

# 2Y EUR ESTR OIS for the historical dates. Not pulled from Bloomberg: approximate public
# levels, only used for discounting (the forward / carry always comes from Bloomberg OVDV).
R2Y_APPROX = {"2024-07-15": 0.0305, "2022-09-30": 0.0230, "2020-03-16": -0.0060}
APP_DIR = Path(__file__).resolve().parents[1] / "app"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for asof in SNAPSHOTS:
        snap = load_snapshot(asof)
        surf = snap.surface(min_T=MIN_T, max_T=MAX_T)
        res = calibrate_heston(surf)
        p = res.params
        out[asof] = {**{k: float(getattr(p, k)) for k in ("v0", "kappa", "theta", "sigma", "rho")},
                     "feller_ratio": float(p.feller_ratio()), "rmse_vol": res.rmse_vol,
                     "max_err_vol": res.max_err_vol, "n_points": int(len(surf.vols)),
                     "T_max": float(surf.maturities.max())}
        r2 = float(snap.curve.zero(2.0)) if snap.curve is not None else R2Y_APPROX[asof]
        out[asof].update(spot=snap.spot, r=r2, q=r2 - float(snap.carry(2.0)),
                         r_source="Bloomberg ESTR OIS" if snap.curve is not None else "approximate public level")
        print(f"\n=== {asof}  spot {snap.spot}  ({len(surf.vols)} quotes, T in [{MIN_T:.2f}, {surf.maturities.max():.2f}]y)")
        print(f"v0={p.v0:.4f} (vol {np.sqrt(p.v0):.1%})  kappa={p.kappa:.3f}  theta={p.theta:.4f} (vol {np.sqrt(p.theta):.1%})"
              f"  sigma={p.sigma:.3f}  rho={p.rho:.3f}  Feller={p.feller_ratio():.2f}")
        print(f"RMSE {res.rmse_vol*100:.2f} vol pts, max {res.max_err_vol*100:.2f}   [{res.message}]")
        err = (res.model_vols - surf.vols) * 100
        for T in np.unique(surf.maturities):
            m = surf.maturities == T
            print(f"  T={T:5.2f}  rmse {np.sqrt(np.mean(err[m]**2)):5.2f}  "
                  + " ".join(f"{e:+5.1f}" for e in err[m]))

        # Smile fit figure: ~6 expiries spread over the surface.
        Ts = np.unique(surf.maturities)
        pick = Ts[np.unique(np.linspace(0, len(Ts) - 1, 6).round().astype(int))]
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=False)
        for ax, T in zip(axes.ravel(), pick):
            m = surf.maturities == T
            k = surf.strikes[m] / snap.spot * 100
            ax.plot(k, surf.vols[m] * 100, "o", color="#1f2a44", label="Bloomberg mid")
            ax.plot(k, res.model_vols[m] * 100, "-", color="#c2185b", label="Heston")
            ax.set_title(f"T = {T:.2f}y")
            ax.set_xlabel("strike, % spot")
            ax.set_ylabel("implied vol, %")
            ax.grid(alpha=0.3)
        axes[0, 0].legend()
        fig.suptitle(f"SX5E Heston calibration, {asof} — RMSE {res.rmse_vol*100:.2f} vol pts")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"calib_{asof}.png", dpi=130)
        plt.close(fig)

    (DATA_DIR / "heston_params.json").write_text(json.dumps(out, indent=2))
    (APP_DIR / "presets.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {DATA_DIR / 'heston_params.json'} and figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
