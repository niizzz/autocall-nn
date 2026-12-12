# LLM usage log

Course rule 1: *"LLMs are here to help you, not replace you. Mention when/how you use them."*
Tool: Claude Code (Anthropic, Claude Opus) in the terminal. It wrote most of the code under my
direction; I chose the subject, the design decisions below, and validated every result.

| Date | What I asked (sample prompt) | What the LLM produced | My decision / check |
|---|---|---|---|
| 2026-10-18 | Brainstorm an ambitious ML project combining market finance and Python for my course | Several ideas; chose "neural coupon quoting for Phoenix autocallables" | Picked Heston + SX5E, Phoenix with memory coupon, quarterly obs |
| 2026-10-21 | "pick up where we left off… here are the professor's specs" | Re-scoped the deliverable to a hosted Streamlit app + 2-5 page report | Confirmed topic is in scope of the course |
| 2026-10-21 | Write the semi-analytic Heston pricer, GPU QE Monte Carlo, Phoenix payoff, calibration | `src/autocall/*`, tests | Ran tests: MC vs analytic, hand-computed Phoenix cash flows, parameter recovery |
| 2026-10-30 | "i got the data from bloomberg… here it is" (OVDV screenshots x4, ESTR OIS export, BDVD) | Transcribed screenshots to `data/market/*.csv`, `market.py` (OIS bootstrap, implied carry), `scripts/calibrate_market.py` | Checked transcription against screenshots; bootstrap matches Bloomberg zeros < 0.3bp |
| 2026-10-30 | "we need an app and proper hosting… make sure the machine learning part works, 2y" | Batched GPU simulator, Sobol training set (131,072 x 16,384 paths), MLP training, evaluation, numpy-only Streamlit app | Chose 2Y; checked figures, app tested headless (5 scenarios) and in the browser |
| 2026-11-11 | "make the 3 slides for the oral, with a speech" | Slide deck + speaker notes | I chose the final framing (y = f(X) + e, course links) and edited the slides myself |
| 2026-11-17 | "check the model against real products" | `scripts/compare_real_products.py`: prices 4 real SX5E Memory Express notes (Citi, Vontobel, 2024) | At the Jul-2024 rate (3.05%): fair coupon 0 to 0.5 pp p.a. above the real coupon (issuer keeps 0-0.8 per 100), Nov-2024 note only if it has the same 75% airbag; at 2.3% the gap is -0.6 to +1.0 pp, so the check is rate-sensitive |
| 2026-12-12 | "I need something final to present" | Public repo + Streamlit Cloud deployment config, deck consistency fixes | Report written by me, without AI, as the professor required |

## Problems encountered → solutions
- **Wrong hand-computed test case (2026-10-21).** A Phoenix unit test expected 4 memory coupons on a
  path ending at 65%, but the coupon barrier is 70%, so the code was right and the test wrong.
  Lesson: the LLM-written tests needed checking too, not only the code.
- **Apparent MC bias (2026-10-21).** All 7 MC-vs-analytic errors were negative. Cause: one seed reused
  for every row (common random numbers). Re-run over 10 independent seeds: mean z-score -0.34, so no bias.
- **Feller condition violated** in realistic equity parameters (2*kappa*theta/sigma^2 = 0.42): naive Euler
  produces negative variances. Solution: Andersen QE scheme with martingale correction; validated to <2 SE.
- **Vol surfaces only as screenshots (2026-10-30).** No Excel export from OVDV, so the grids were
  transcribed into CSV and checked line by line; a forward-repricing test guards the loading.
- **Implied dividends disagree with BDVD (2026-10-30).** Forwards from listed options imply q ~ 2.17%
  vs 2.92% from BDVD analyst projections (~75bp). Used the option-implied forwards: they are what the
  vols are quoted against (no-arbitrage consistency), and they include repo. BDVD kept as a cross-check.
- **Heston cannot fit short skew and long term at once (2026-10-30).** RMSE 0.58 vol pts on 2026-10-28,
  but < 1M expiries excluded (event-driven weeklies) and long-dated ATM overpriced by ~0.6 pts.

- **Wrong hand-computed test, again (2026-10-30).** A 2Y memory-coupon case ended at 65%, below the 70% coupon
  barrier: the test expected 8 coupons, the code correctly paid none. Same trap as on 10-21.
- **Over-claiming extrapolation failure (2026-10-30).** First draft said the network "drifts away" outside its range.
  The figure showed that along ONE input (spot vol to 90%) it extrapolates well. Real failure only when all inputs
  move together: walking from today's market to the COVID crash, error < 6 bp inside the range, 141 bp at the crash.
  Figure and app text rewritten to show that; app falls back to Monte Carlo outside the domain.
- **Empty chart in the app (2026-10-30).** Altair reads "." in a column name ("% p.a.") as a nested field, so the
  sensitivity chart drew axes but no line. Headless tests passed; only looking at the page caught it.
- **Negative fair coupons (2026-10-30).** 4% of test products: negative rates + very safe barriers make the
  redemption leg worth more than 100% - margin. Correct, not a bug; the app explains it instead of showing a
  meaningless number.

## Key results (2026-10-30)
- Network vs 262k-path Monte Carlo on 4,096 unseen products: coupon MAE 4.5 bp, 95% within 13.5 bp.
  A 16k-path Monte Carlo (training-label quality) is at 12.8 bp: the network beats its own teacher.
- Real dates (70/100/60, non-call 6M): 4.77% vs 4.79% (2026), 3.80% vs 3.81% (2024), 8.20% vs 8.23% (2022).
- Speed: 0.07 ms per quote (numpy CPU) vs 0.46 s for a 40k-path CPU Monte Carlo (~6,500x).

## Limitations (for the report)
- Heston has a single vol-of-vol: cannot fit short-dated skew and long-dated level together (calibration RMSE 0.58 vol pts on 2026-10-28, ~0.6 pt ATM bias at 2.6Y).
- 2026-10-28 surface stops at 2.63Y; anything longer relies on the model's extrapolation.
- Vol grids transcribed from screenshots (no Excel export available), moneyness 80-120% only.
- Flat r and q over the note's life (2Y-equivalent levels).
- No issuer funding/credit spread: real notes pay more (a bank funds itself above €STR), so our coupons are below market quotes.
- Historical dates use approximate 2Y rates (not pulled from Bloomberg); their carry is exact.

## Extensions (not done for lack of time)
- Local-stochastic vol (Heston + leverage function) to fit the whole surface exactly.
- Worst-of baskets (multi-asset Phoenix), the most traded autocall format.
- Differential ML (train on pathwise Greeks too, Huge & Savine 2020).
