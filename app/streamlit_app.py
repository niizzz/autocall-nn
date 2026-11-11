"""Phoenix autocall quoter: web app.

    streamlit run app/streamlit_app.py
Runs on numpy + streamlit only (the network was trained offline with PyTorch on a GPU).
"""
import json
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import quoter

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
REPO_URL = "https://github.com/niizzz/autocall-nn"

st.set_page_config(page_title="Phoenix Autocall Quoter", page_icon="◆", layout="wide")

st.markdown("""
<style>
  .block-container {max-width: 1150px; padding-top: 3.6rem;}
  h1, h2, h3, h4 {font-family: Georgia, 'Times New Roman', serif !important; color: #1f2a44 !important;}
  .eyebrow {letter-spacing: .14em; text-transform: uppercase; font-size: .78rem; color: #c2185b; font-weight: 600;}
  .lede {font-size: 1.12rem; color: #3a4150; max-width: 760px;}
  .step {display:flex; align-items:center; gap:.6rem; margin: .2rem 0 .6rem 0;}
  .step b {display:inline-flex; width:1.7rem; height:1.7rem; border-radius:50%; background:#1f2a44; color:#faf8f4;
           align-items:center; justify-content:center; font-size:.9rem; font-family: Georgia, serif;}
  .step span {font-family: Georgia, serif; font-size: 1.15rem; color:#1f2a44;}
  .big {font-family: Georgia, serif; font-size: 3rem; color:#c2185b; line-height:1.05;}
  .sub {color:#5a6170; font-size:.92rem;}
  .terms {background:#fff; border:1px solid #e6e2da; border-radius:10px; padding:1rem 1.2rem .9rem 1.2rem;
          box-shadow:0 1px 3px rgba(31,42,68,.06);}
  .terms h5 {font-family: Georgia, serif; font-size:1.02rem; color:#1f2a44; margin:0 0 .15rem 0; padding:0;}
  .terms .when {color:#8a8f99; font-size:.8rem; letter-spacing:.08em; text-transform:uppercase; margin:.75rem 0 .35rem 0;}
  .terms .row {display:grid; grid-template-columns: 7.2rem 1fr; gap:.8rem; align-items:center; padding:.42rem 0;
               border-top:1px solid #f1ede4; font-size:.95rem; line-height:1.4;}
  .terms .chip {display:inline-block; text-align:center; border-radius:999px; padding:.18rem .55rem; font-size:.84rem;
                font-weight:600; white-space:nowrap;}
  .chip.up {background:#1f2a44; color:#faf8f4;} .chip.mid {background:#f8dfe9; color:#a3144c;}
  .chip.low {background:#f1ede4; color:#5a6170;} .chip.loss {background:#fbe9e7; color:#b3261e;}
  .terms .note {color:#8a8f99; font-size:.82rem; margin-top:.6rem;}
  @media (max-width: 480px) {.terms .row {grid-template-columns: 6.4rem 1fr; gap:.6rem;}}
  div[data-testid="stMetricValue"] {font-family: Georgia, serif; color:#1f2a44;}
  @media (max-width: 480px) {h1 {font-size: 2rem !important;} .big {font-size: 2.4rem;}}
  .foot {color:#8a8f99; font-size:.82rem; margin-top:2rem; border-top:1px solid #e6e2da; padding-top:.8rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_network():
    return quoter.Network(HERE / "model.npz")


@st.cache_data
def load_json(name):
    p = (ASSETS if name == "metrics.json" else HERE) / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def mc_quote_cached(mk: tuple, pr: tuple, margin: float, n_paths: int):
    t = time.perf_counter()
    q = quoter.mc_quote(quoter.Market(*mk), quoter.Product(*pr), margin, n_paths=n_paths, seed=0)
    return q, time.perf_counter() - t


def step(n, text):
    st.markdown(f'<div class="step"><b>{n}</b><span>{text}</span></div>', unsafe_allow_html=True)


net = load_network()
presets = load_json("presets.json")
metrics = load_json("metrics.json")

PRESET_LABELS = {
    "2026-10-28": "Latest: 28 Oct 2026 (Bloomberg)",
    "2024-07-15": "Calm market: 15 Jul 2024",
    "2022-09-30": "Stressed market: 30 Sep 2022",
    "2020-03-16": "COVID crash: 16 Mar 2020",
}
SLIDERS = {  # key: (label, min, max, step, from preset, help)
    "vol0": ("Spot volatility (%)", 5.0, 100.0, 0.5, lambda p: 100 * p["v0"] ** 0.5, "Instantaneous volatility today, √v₀"),
    "vol_lr": ("Long-run volatility (%)", 5.0, 60.0, 0.5, lambda p: 100 * p["theta"] ** 0.5, "Level volatility reverts to, √θ"),
    "kappa": ("Mean-reversion speed κ", 0.1, 10.0, 0.1, lambda p: p["kappa"], "How fast volatility returns to its long-run level"),
    "sigma": ("Vol-of-vol σ", 0.05, 3.0, 0.05, lambda p: p["sigma"], "How much volatility itself moves; drives the skew's curvature"),
    "rho": ("Spot-vol correlation ρ", -0.99, 0.0, 0.01, lambda p: p["rho"], "Negative = vol rises when the market falls (equity skew)"),
    "r": ("2Y rate (%)", -1.0, 6.0, 0.05, lambda p: 100 * p["r"], "EUR €STR OIS zero rate"),
    "q": ("Dividend + repo yield (%)", 0.0, 8.0, 0.05, lambda p: 100 * p["q"], "Implied from Bloomberg option forwards"),
}


# Network input -> (plain name, how to display the value)
_PCT = lambda v: f"{100 * v:.3g}%"
_NUM = lambda v: f"{v:.3g}"
FRIENDLY = [("Spot volatility", _PCT), ("Mean-reversion speed", lambda v: f"{np.exp(v):.3g}"), ("Long-run volatility", _PCT),
            ("Vol-of-vol", _NUM), ("Spot-vol correlation", _NUM), ("2Y rate", _PCT), ("Dividend + repo yield", _PCT),
            ("Coupon barrier", _PCT), ("Autocall barrier", _PCT), ("Protection barrier", _PCT),
            ("First autocall date", _NUM)]


def plain_issues(x):
    """Why the inputs are outside what the network has seen, in the words used on the page."""
    out = [f"{name} is {fmt(v)}; the network was trained between {fmt(lo)} and {fmt(hi)}"
           for (name, fmt), v, lo, hi in zip(FRIENDLY, x, quoter.LO, quoter.HI) if not lo - 1e-9 <= v <= hi + 1e-9]
    if x[8] < x[7] - 1e-9:
        out.append("The autocall barrier is below the coupon barrier, an unusual structure the network has not seen")
    if x[9] > x[7] + 1e-9:
        out.append("The protection barrier is above the coupon barrier, an unusual structure the network has not seen")
    return out


def apply_preset():
    p = presets[st.session_state.preset]
    for k, (_, lo, hi, stp, f, _) in SLIDERS.items():
        st.session_state[k] = float(np.clip(round(f(p) / stp) * stp, lo, hi))


if "preset" not in st.session_state:
    st.session_state.preset = "2026-10-28"
    apply_preset()

# ------------------------------------------------------------------ header
st.markdown('<div class="eyebrow">Structured products · Machine learning</div>', unsafe_allow_html=True)
st.title("Phoenix Autocall Quoter")
st.markdown(
    '<p class="lede">Pick a market and set the barriers: a neural network returns the fair coupon of a 2-year '
    "Phoenix note on the Euro Stoxx 50 in about a millisecond, instead of running a Monte Carlo simulation "
    "every time.</p>", unsafe_allow_html=True)

tab_quote, tab_how, tab_val, tab_about = st.tabs(["Quote", "How it works", "Validation", "About"])

# ------------------------------------------------------------------ quote tab
with tab_quote:
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        step(1, "Market")
        st.selectbox("Volatility surface", list(PRESET_LABELS), format_func=PRESET_LABELS.get,
                     key="preset", on_change=apply_preset,
                     help="Heston parameters calibrated to the SX5E implied-volatility surface on that date")
        with st.expander("Model parameters (Heston)", expanded=False):
            c1, c2 = st.columns(2)
            for i, (k, (lab, lo, hi, stp, _, hlp)) in enumerate(SLIDERS.items()):
                (c1 if i % 2 == 0 else c2).slider(lab, lo, hi, step=stp, key=k, help=hlp)
            p_sel = presets[st.session_state.preset]
            st.caption(f"Calibration fit on this date: RMSE {100 * p_sel['rmse_vol']:.2f} vol points over "
                       f"{p_sel['n_points']} quotes. Rate source: {p_sel['r_source']}.")

        step(2, "Product")
        st.caption("All barriers are in % of the index level on the start date.")
        c1, c2 = st.columns(2)
        cb = c1.slider("Coupon barrier (%)", 50, 90, 70, 5,
                       help="Each quarter, the coupon is paid if the index is at or above this level")
        ab = c2.slider("Autocall barrier (%)", 80, 110, 100, 5,
                       help="If the index is at or above this level on a quarterly date, the note ends early and repays 100%")
        kb = c1.slider("Protection barrier (%)", 40, 90, 60, 5,
                       help="Below this level at maturity, the investor takes the full loss of the index")
        margin = c2.slider("Issuer margin (%)", 0.0, 3.0, 1.0, 0.25,
                           help="Upfront fee kept by the issuer; the coupon is set so that the note is worth 100% − margin")
        NC = ["3 m", "6 m", "9 m", "12 m"]
        nc = st.segmented_control("First possible early redemption", NC, default="6 m",
                                  help="The note cannot be redeemed early before this date (non-call period)")
        start = NC.index(nc or "6 m") + 1

    s = st.session_state
    mk = quoter.Market(v0=(s.vol0 / 100) ** 2, kappa=s.kappa, theta=(s.vol_lr / 100) ** 2, sigma=s.sigma,
                       rho=s.rho, r=s.r / 100, q=s.q / 100)
    pr = quoter.Product(cb / 100, ab / 100, kb / 100, start)
    x = quoter.features(mk, pr)
    issues = plain_issues(x) if quoter.domain_violations(x) else []

    with right:
        step(3, "Fair coupon")
        t0 = time.perf_counter()
        qn = net.quote(mk, pr, margin / 100)
        t_nn = time.perf_counter() - t0

        if issues:
            st.warning("**Priced by Monte Carlo instead of the network.** These inputs are outside what the network "
                       "was trained on, so its answer would be a guess (see *Validation*).\n\n- "
                       + "\n- ".join(issues))
            with st.spinner("Running 40,000 Monte Carlo paths…"):
                q, t_q = mc_quote_cached(tuple(mk.__dict__.values()), tuple(pr.__dict__.values()), margin / 100, 40_000)
            engine = f"Monte Carlo, 40,000 paths · {t_q:.2f} s · ± {2 * 100 * q.coupon_pa_se:.2f}% (95%)"
        else:
            q, engine = qn, f"Neural network · {1000 * t_nn:.1f} ms"

        positive = q.coupon_pa > 0
        if positive:
            st.markdown(f'<div class="big">{100 * q.coupon_pa:.2f}% <span style="font-size:1.1rem;color:#5a6170">'
                        f'per year</span></div><div class="sub">{engine}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="big">No coupon</div><div class="sub">{engine}</div>', unsafe_allow_html=True)
            st.info(f"This note is so safe that repaying the capital alone is already worth more than {100 - margin:.2f}% "
                    "(100% minus the margin), so nothing is left to pay a coupon. Raise the protection barrier "
                    "or lower the margin.")
        st.write("")
        m1, m2, m3 = st.columns(3)
        m1.metric("Quarterly coupon", f"{100 * q.coupon_pa / 4:.2f}%" if positive else "none")
        m2.metric("Expected life", f"{q.life:.2f} y", help="Average time until the note is redeemed (autocall or maturity)")
        m3.metric("Probability of loss", f"{100 * q.p_loss:.1f}%",
                  help="Chance that the index ends below the protection barrier at maturity")

        nc_months = 3 * start
        cpn = f"<b>{100 * q.coupon_pa / 4:.2f}%</b> coupon" if positive else "No coupon"
        early = "the note <b>ends early</b>: 100% repaid" + (f" (from month {nc_months})" if nc_months > 3 else "")
        if ab >= cb:
            rows = [("up", f"{ab}% or more", f"{cpn}, and {early}")]
            if ab > cb:
                rows.append(("mid", f"{cb}% to {ab}%", f"{cpn}, plus any coupons missed before (<b>memory</b>)"))
        else:
            rows = [("up", f"{cb}% or more", f"{cpn}, and {early}"),
                    ("mid", f"{ab}% to {cb}%", f"No coupon, but {early}")]
        rows.append(("low", f"below {min(cb, ab)}%", "No coupon this quarter; it is kept in memory"))
        mat = [("mid", f"{kb}% or more", "<b>100% repaid</b>"),
               ("loss", f"below {kb}%", "Capital loss equal to the fall of the index")]
        html_rows = lambda rr: "".join(f'<div class="row"><span class="chip {c}">{lvl}</span><span>{txt}</span></div>'
                                       for c, lvl, txt in rr)
        asof = PRESET_LABELS[s.preset].split(": ")[1].split(" (")[0]
        st.markdown(f'''<div class="terms"><h5>What the investor gets</h5>
<div class="when">Every quarter, if the index is at</div>{html_rows(rows)}
<div class="when">After 2 years, if the index is at</div>{html_rows(mat)}
<div class="note">Levels in % of the index on the start date. Issuer margin {margin:.2f}%.
Heston model calibrated on {asof}. Educational project, not an offer.</div></div>''', unsafe_allow_html=True)

        st.write("")
        if not issues and st.button("Check this quote with Monte Carlo", width="stretch"):
            with st.spinner("Simulating 40,000 Heston paths on the server CPU…"):
                qm, t_m = mc_quote_cached(tuple(mk.__dict__.values()), tuple(pr.__dict__.values()), margin / 100, 40_000)
            se2 = 2 * 100 * qm.coupon_pa_se
            diff_bp = 1e4 * (qn.coupon_pa - qm.coupon_pa)
            st.success(f"Monte Carlo: **{100 * qm.coupon_pa:.2f}% ± {se2:.2f}%** (95%), in {t_m:.2f} s. "
                       f"Network: {100 * qn.coupon_pa:.2f}% in {1000 * t_nn:.1f} ms "
                       f"(difference {diff_bp:+.0f} bp, about {t_m / max(t_nn, 1e-6):,.0f}× faster).")

    st.divider()
    step(4, "What drives the coupon")
    var = st.radio("Vary", ["Coupon barrier", "Protection barrier", "Autocall barrier", "Spot volatility"],
                   horizontal=True, label_visibility="collapsed")
    k, lo, hi, cur, unit = {
        "Coupon barrier": (7, max(0.5, pr.ki_barrier), min(0.9, pr.autocall_barrier), pr.coupon_barrier, 100),
        "Protection barrier": (9, 0.4, pr.coupon_barrier, pr.ki_barrier, 100),
        "Autocall barrier": (8, max(0.8, pr.coupon_barrier), 1.1, pr.autocall_barrier, 100),
        "Spot volatility": (0, quoter.LO[0], quoter.HI[0], x[0], 100),
    }[var]
    grid = np.linspace(lo, hi, 81)
    X = np.repeat(x[None], len(grid), 0)
    X[:, k] = grid
    t0 = time.perf_counter()
    Y = net(X)
    t_grid = time.perf_counter() - t0
    # Plain field names: Altair reads "." in a field name as a nested path (that bug left the chart empty).
    df = pd.DataFrame({"x": grid * unit, "coupon": (1 - margin / 100 - Y[:, 0]) / Y[:, 1] * 400})
    line = alt.Chart(df).mark_line(color="#c2185b", strokeWidth=2.5).encode(
        x=alt.X("x:Q", title=f"{var} (%)", scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=8)),
        y=alt.Y("coupon:Q", title="Fair coupon (% p.a.)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("x:Q", title=var, format=".1f"), alt.Tooltip("coupon:Q", title="Coupon % p.a.", format=".2f")])
    if not issues:
        here = pd.DataFrame({"x": [cur * unit], "coupon": [100 * q.coupon_pa]})
        line = line + alt.Chart(here).mark_point(size=110, filled=True, color="#1f2a44", opacity=1).encode(
            x="x:Q", y="coupon:Q")
    st.altair_chart(line.properties(height=300), width="stretch")
    mc_curve = f" The same curve by Monte Carlo would take about {81 * metrics['mc_cpu_40k_s']:.0f} seconds." if metrics else ""
    st.caption(f"81 full repricings by the network in {1000 * t_grid:.1f} ms.{mc_curve}"
               + (" Other inputs are outside the training range, so this curve is extrapolated." if issues else ""))

# ------------------------------------------------------------------ how it works
with tab_how:
    st.subheader("From a Bloomberg screen to a millisecond quote")
    steps = [
        ("Market data", "Euro Stoxx 50 implied-volatility surface (OVDV), €STR OIS swap curve and implied forwards, "
         "pulled from a Bloomberg terminal on 28 Oct 2026, plus three historical surfaces (2024, 2022, 2020)."),
        ("Calibration", "The Heston stochastic-volatility model is fitted to each surface by vega-weighted least squares "
         "(semi-analytic pricing via the characteristic function). Typical error: about half a volatility point."),
        ("Monte Carlo labels", "131,072 combinations of market and product parameters are drawn with a Sobol sequence. "
         "Each is priced on a GPU with 16,384 Heston paths (Andersen QE scheme), about 8 minutes in total."),
        ("Neural network", "A 4-layer MLP (256 units, SiLU) learns the map from the 11 inputs to the note's value legs."),
        ("Instant quoting", "This page runs the network in plain numpy. Inputs outside the training range fall back to Monte Carlo."),
    ]
    for i, (h, t) in enumerate(steps, 1):
        step(i, h)
        st.write(t)
    st.subheader("The key trick: the price is linear in the coupon")
    st.write("For a coupon *c* per quarter, the note's value per unit of notional splits into a part that does not "
             "depend on the coupon and a part proportional to it:")
    st.latex(r"PV(c) \;=\; \underbrace{A}_{\text{redemption leg}} \;+\; c \cdot \underbrace{B}_{\text{coupon units}}")
    st.write("*A* is the discounted value of what the investor gets back (par, or the index if it ends below the "
             "protection barrier). *B* is the discounted expected number of coupons paid, counting memory catch-ups. "
             "The network learns *A* and *B*, so the fair coupon for a margin *m* is closed form, with no root-finding:")
    st.latex(r"c^\star \;=\; \frac{1 - m - A}{B}")
    st.write("The network also predicts the expected life of the note and the probability of a capital loss, "
             "the two numbers a salesperson is asked about first.")

# ------------------------------------------------------------------ validation
with tab_val:
    if metrics is None:
        st.info("Run scripts/evaluate_nn.py to produce the validation results.")
    else:
        st.subheader("Is the network right?")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean error on the coupon", f"{metrics['coupon_nn_mae_bp']:.1f} bp",
                  help="Mean absolute error vs a 262,144-path Monte Carlo, on 4,096 products never seen in training")
        c2.metric("95% of quotes within", f"{metrics['coupon_nn_p95_bp']:.1f} bp")
        c3.metric("Monte Carlo of training quality", f"{metrics['coupon_mc16k_mae_bp']:.1f} bp",
                  help="Error of a 16,384-path Monte Carlo on the same products")
        c4.metric("Speed-up vs CPU Monte Carlo", f"{metrics['mc_cpu_40k_s'] / (metrics['nn_one_ms'] / 1000):,.0f}×")
        st.write(f"Coupons in the test set range from {metrics['coupon_range_pct'][0]:.1f}% to "
                 f"{metrics['coupon_range_pct'][1]:.1f}% p.a. (1st to 99th percentile; negative only with negative rates "
                 "and very safe structures, where no coupon can be paid). "
                 "The network is **more accurate than the Monte Carlo it learned from**: each label is noisy, but "
                 "fitting 131,072 of them averages the noise out.")
        st.image(str(ASSETS / "accuracy.png"), width="stretch")

        st.subheader("Speed")
        st.dataframe(pd.DataFrame({
            "Method": ["Neural network, 1 quote (CPU)", "Neural network, 10,000 quotes (CPU)",
                       "Monte Carlo, 40k paths (CPU)", "Monte Carlo, 262k paths (GPU, RTX 3070)"],
            "Time": [f"{metrics['nn_one_ms']:.2f} ms", f"{1000 * metrics['nn_10k_s']:.0f} ms",
                     f"{metrics['mc_cpu_40k_s']:.2f} s", f"{metrics['mc_gpu_262k_s']:.2f} s"]}),
            hide_index=True, width="stretch")

        st.subheader("Where it breaks: outside the training range")
        st.write("A network only knows the region it was trained on. Moving every input from today's market towards the "
                 f"COVID crash (left), it stays within {metrics['walk_max_err_bp_inside']:.0f} bp of Monte Carlo inside "
                 f"its training range, then drifts to {metrics['walk_err_bp_at_crash']:.0f} bp off at the crash itself "
                 "(spot vol 88%, vol-of-vol 3.0). That is why this app checks every input and switches to simulation "
                 "outside the range. Right: inside the range, the network's curve is smooth where a Monte Carlo is "
                 "noisy, which is what makes its sensitivities (Greeks) usable.")
        st.image(str(ASSETS / "extrapolation.png"), width="stretch")

        st.subheader("On real market dates")
        st.caption("Standard product: coupon barrier 70%, autocall 100%, protection 60%, first call at 6 months.")
        st.dataframe(pd.DataFrame([{
            "Surface": PRESET_LABELS[r["asof"]], "Monte Carlo (262k paths)": f"{r['coupon_mc']:.2f}%",
            "Network": f"{r['coupon_nn']:.2f}%" if r["in_domain"] else "outside range",
            "Difference": f"{100 * (r['coupon_nn'] - r['coupon_mc']):+.0f} bp" if r["in_domain"] else "",
            "Expected life": f"{r['life_mc']:.2f} y", "P(loss)": f"{100 * r['p_loss_mc']:.1f}%"}
            for r in metrics["presets"]]), hide_index=True, width="stretch")
        st.image(str(ASSETS / "training.png"), width=480)

# ------------------------------------------------------------------ about
with tab_about:
    st.subheader("About this project")
    st.write("Course project for *Machine Learning for Finance* (Prof. Guillaume Coqueret, emlyon business school), "
             "December 2026.")
    st.markdown(f"""
- **Source code:** [{REPO_URL.removeprefix('https://')}]({REPO_URL})
- **Market data:** Bloomberg terminal (OVDV, €STR OIS, BDVD). Raw data is not redistributed; the app ships only
  calibrated model parameters and the trained network.
- **Use of AI (course rule 1):** the code was written with Claude Code (Anthropic) under my direction. I chose the
  subject, the product and the method, and checked every result (unit tests, Monte Carlo vs analytic prices,
  network vs Monte Carlo). The full prompt log is in the repository.
- **Limits:** Heston cannot match the whole volatility surface exactly; rates and dividends are flat over the
  note's life; a single underlying. See the report for details and extensions.
""")
    st.caption("Educational project. Not investment advice and not an offer of any financial product.")

st.markdown('<div class="foot">Phoenix Autocall Quoter · Heston + neural network · built with Streamlit</div>',
            unsafe_allow_html=True)
