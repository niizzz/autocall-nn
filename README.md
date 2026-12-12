# Phoenix Autocall Quoter

**Neural-network pricing of Phoenix autocallables on the Euro Stoxx 50, in about a millisecond.**

A 2-year Phoenix note (quarterly memory coupon, autocall, capital-protection barrier) is normally priced by Monte
Carlo: seconds to minutes per quote, and noisy. This project trains a neural network on 131,072 GPU Monte Carlo
prices from a Heston model calibrated to the Bloomberg SX5E volatility surface. The network then quotes the fair
coupon in under a millisecond (0.07 ms, ~6,500x faster than a 40k-path Monte Carlo), more accurately than the Monte Carlo that generated its training data.

**Live app:** https://phoenix-autocall-quoter.streamlit.app

## How it works

1. **Market data:** SX5E implied-volatility surface (Bloomberg OVDV), €STR OIS curve, option-implied forwards, on
   28 Oct 2026, plus three historical regimes (Jul 2024 calm, Sep 2022 stressed, Mar 2020 COVID crash).
2. **Calibration:** Heston fitted by vega-weighted least squares with a semi-analytic (characteristic function) pricer.
3. **Labels:** Sobol sampling of 7 market + 4 product parameters, each priced on the GPU with the Andersen QE scheme.
4. **Learning:** MLP 11 → 4×256 (SiLU) → 4 outputs.
5. **Quoting:** numpy inference in a Streamlit app, with a Monte Carlo fallback outside the training domain.

The key identity: the note's value is linear in the coupon, `PV = A + c·B`. The network learns `A` (redemption leg)
and `B` (discounted coupon units, with memory), so the fair coupon is closed form, `c* = (1 − margin − A) / B`,
with no root-finding.

## Repository

| Path | What |
|---|---|
| `src/autocall/heston_analytic.py` | Heston characteristic function, semi-analytic calls, Black-Scholes, implied vol |
| `src/autocall/heston_mc.py` | GPU Heston Monte Carlo (Andersen QE + martingale correction, antithetic), batched version |
| `src/autocall/calibration.py`, `market.py` | Calibration; €STR OIS bootstrap; carry from implied forwards |
| `src/autocall/dataset.py` | Sobol training set, labelled by GPU Monte Carlo |
| `app/quoter.py` | Numpy engine: product, training domain, network inference, CPU Monte Carlo |
| `app/streamlit_app.py` | The web app |
| `scripts/` | `calibrate_market.py` → `make_dataset.py` → `train_nn.py` → `evaluate_nn.py` |
| `tests/` | Unit tests: analytic vs MC, payoff hand cases, numpy vs torch engines, calibration recovery |
| `PROMPTS_LOG.md` | How AI (Claude Code) was used, problems met and their solutions |

```bash
pip install -e . && pip install streamlit pytest
pytest                                   # 24 tests
streamlit run app/streamlit_app.py       # app only needs: pip install -r requirements.txt
```

Raw Bloomberg data is not included (terminal licence). The calibrated parameters (`app/presets.json`) and network
weights (`app/model.npz`) are.

*Course project, Machine Learning for Finance (emlyon business school), 2026. Educational, not investment advice.*
