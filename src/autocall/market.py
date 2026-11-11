"""Load the Bloomberg snapshots (data/market/*.csv) into model inputs.

Three pieces of market data feed the pricer:
  * discount curve  : bootstrapped from EUR ESTR OIS par swap rates,
  * carry (r - q)   : read off Bloomberg's implied forwards in OVDV, which come from
                      put-call parity on listed options, so they already contain
                      dividends AND repo. That is what option prices actually see.
                      BDVD dividends are kept only as a cross-check.
  * implied vols    : the OVDV grid, % of spot moneyness.

Year fractions are ACT/365 from the as-of date (spot lag / business days ignored:
a ~2-day error is far below what matters for 1-5Y products).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import VolSurface

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "market"

# (as-of date, spot) of each OVDV snapshot, from the screenshots.
SNAPSHOTS = {
    "2026-10-28": 6166.08,
    "2024-07-15": 4989.79,
    "2022-09-30": 3322.76,
    "2020-03-16": 2479.33,
}


def _tenor_years(t: str) -> float:
    n, unit = int(t[:-1]), t[-1]
    return {"W": 7 / 365, "M": 1 / 12, "Y": 1.0}[unit] * n


@dataclass
class DiscountCurve:
    """Log-linear interpolation on discount factors (= piecewise-flat forwards)."""
    times: np.ndarray      # years, ACT/365, starting with 0
    dfs: np.ndarray

    def df(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        return np.exp(np.interp(t, self.times, np.log(self.dfs)))

    def zero(self, t) -> np.ndarray:
        """Continuously compounded zero rate, ACT/365."""
        t = np.maximum(np.asarray(t, float), 1e-8)
        return -np.log(self.df(t)) / t


def bootstrap_ois(path: Path | None = None, max_years: int = 12) -> DiscountCurve:
    """Bootstrap ESTR OIS par mids. Fixed leg ACT/360 annual:
       <= 1Y : single payment at maturity  -> DF = 1 / (1 + s * tau)
       > 1Y  : annual payments             -> DF_n = (1 - s * sum tau_i DF_i) / (1 + s * tau_n)
    The 18M swap (stub coupon) is skipped; it is only used as a check of interpolation.
    """
    path = path or DATA_DIR / "estr_ois_2026-10-28.csv"
    q = pd.read_csv(path, comment="#")
    q["T"] = q["tenor"].map(_tenor_years)
    q["mid"] = 0.5 * (q["bid"] + q["ask"]) / 100
    tau = lambda T: T * 365 / 360          # ACT/360 accrual for a period of T years

    times, dfs = [0.0], [1.0]
    for _, row in q[(q["T"] <= 1.0 + 1e-9)].iterrows():
        times.append(row["T"])
        dfs.append(1 / (1 + row["mid"] * tau(row["T"])))
    annual = {int(round(T)): s for T, s in zip(q["T"], q["mid"]) if T > 1.5 and abs(T - round(T)) < 1e-9}
    for n in range(2, max_years + 1):
        s = annual[n]
        annuity = sum(tau(1.0) * dfs[times.index(float(i))] for i in range(1, n))
        times.append(float(n))
        dfs.append((1 - s * annuity) / (1 + s * tau(1.0)))
    return DiscountCurve(np.array(times), np.array(dfs))


@dataclass
class MarketSnapshot:
    asof: date
    spot: float
    table: pd.DataFrame        # long format: expiry, T, fwd, moneyness, vol
    curve: DiscountCurve | None

    def carry(self, T) -> np.ndarray:
        """Implied (r - q)(T), continuously compounded, from Bloomberg forwards."""
        exp = self.table.drop_duplicates("T").sort_values("T")
        c = np.log(exp["fwd"].to_numpy() / self.spot) / exp["T"].to_numpy()
        return np.interp(np.asarray(T, float), exp["T"].to_numpy(), c)

    def surface(self, min_T: float = 1 / 12, max_T: float = 10.0) -> VolSurface:
        """Calibration surface. If a rate curve is available, r(T) comes from it and
        q(T) = r(T) - carry(T); otherwise r = 0 (forward measure). Calibration is
        identical either way: the residuals are vega-normalised, so the discount
        factor cancels. Only the forward matters for vols."""
        t = self.table[(self.table["T"] >= min_T) & (self.table["T"] <= max_T)]
        T = t["T"].to_numpy()
        r = self.curve.zero(T) if self.curve is not None else np.zeros_like(T)
        q = r - np.log(t["fwd"].to_numpy() / self.spot) / T
        return VolSurface(self.spot, r, q, t["moneyness"].to_numpy() * self.spot, T, t["vol"].to_numpy())


def load_snapshot(asof: str = "2026-10-28") -> MarketSnapshot:
    d = date.fromisoformat(asof)
    wide = pd.read_csv(DATA_DIR / f"ovdv_{asof}.csv", comment="#", parse_dates=["expiry"])
    long = wide.melt(id_vars=["expiry", "fwd"], var_name="moneyness", value_name="vol")
    long["moneyness"] = long["moneyness"].astype(float) / 100
    long["vol"] = long["vol"] / 100
    long["T"] = (long["expiry"].dt.date - d).map(lambda x: x.days) / 365
    curve = bootstrap_ois() if asof == "2026-10-28" else None
    return MarketSnapshot(d, SNAPSHOTS[asof], long.sort_values(["T", "moneyness"]).reset_index(drop=True), curve)


def bdvd_dividend_yield(asof: str = "2026-10-28", spot: float = 6167.81) -> float:
    """Trailing-free 12M projected dividend yield from BDVD (index pts / spot).
    The 2026-10 row is excluded: part of that month is already past the as-of date."""
    b = pd.read_csv(DATA_DIR / f"bdvd_{asof}.csv", comment="#")
    return float(b["div_index_pts"].iloc[1:].sum() / spot)
