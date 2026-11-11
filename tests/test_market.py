import numpy as np
import pandas as pd

import pytest

from autocall.market import DATA_DIR, SNAPSHOTS, _tenor_years, bootstrap_ois, load_snapshot

# Raw Bloomberg data is not redistributed (terminal licence): skip on a public clone.
pytestmark = pytest.mark.skipif(not (DATA_DIR / "estr_ois_2026-10-28.csv").exists(),
                                reason="Bloomberg data not available")


def test_ois_bootstrap_matches_bloomberg_zeros():
    """Our continuously compounded zeros must reproduce Bloomberg's zero column (<= 5Y)."""
    curve = bootstrap_ois()
    q = pd.read_csv(DATA_DIR / "estr_ois_2026-10-28.csv", comment="#").dropna(subset=["zero"])
    T = q["tenor"].map(_tenor_years).to_numpy()
    assert np.max(np.abs(curve.zero(T) * 100 - q["zero"].to_numpy())) < 0.005  # 0.5bp


def test_snapshots_load_and_reprice_forwards():
    for asof, spot in SNAPSHOTS.items():
        s = load_snapshot(asof)
        assert s.spot == spot and s.table["vol"].between(0.05, 1.5).all()
        surf = s.surface()
        F = surf.S0 * np.exp((surf.r - surf.q) * surf.maturities)
        fwd = s.table[s.table["T"] >= 1 / 12]["fwd"].to_numpy()
        assert np.allclose(F, fwd, rtol=1e-12)
