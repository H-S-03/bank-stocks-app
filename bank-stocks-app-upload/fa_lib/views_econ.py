"""Page: Econometric analysis - ADF/KPSS stationarity, ARDL bounds test, short-run and long-run relationships."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import econometrics as ec
from .ui import BANK_COLORS, GREY, chart, colors_for, insight, page_header


@st.cache_data(show_spinner=False)
def _adf(prices, volume, freq):
    series = {}
    for b in prices.columns:
        series[f"ln price: {b}"] = np.log(prices[b])
    for b in prices.columns:
        series[f"ln peer index ex-{b}"] = np.log(ec.peer_index(prices, b))
    for b in volume.columns:
        series[f"ln volume: {b}"] = np.log(volume[b].replace(0, np.nan))
    series = {k: ec.resample(v.to_frame(), freq).iloc[:, 0] for k, v in series.items()}
    return ec.adf_table(series)


@st.cache_data(show_spinner=False)
def _ardl(prices, volume, bank, regs, freq, maxlag, ic, trend, start, end):
    p = prices.loc[start:end]
    v = volume.loc[start:end]
    cols = {"y": np.log(p[bank])}
    for r in regs:
        if r == "Peer-bank index":
            cols[r] = np.log(ec.peer_index(p, bank))
        elif r == "Own trading volume":
            cols[r] = np.log(v[bank].replace(0, np.nan))
        else:
            cols[r] = np.log(p[r])
    df = ec.resample(pd.DataFrame(cols), freq)
    res = ec.ardl_analysis(df["y"], df.drop(columns="y"), maxlag=maxlag, ic=ic, trend=trend)
    sr_only, _ = ec.short_run_only(df["y"], df.drop(columns="y"))
    res.pop("uecm")
    return res, sr_only, df


def render(ctx):
    px_all, vol_all, BANKS = ctx["px_all"], ctx["vol_all"], ctx["BANKS"]
    page_header("Econometric analysis: stationarity, ARDL bounds test, short-run and long-run",
                "Unit-root testing decides which models are valid; the ARDL bounds test (Pesaran, Shin & Smith 2001) "
                "then asks whether a bank's price shares a long-run equilibrium with its peers.")
    st.info("**Data used.** Bank log prices and log volumes from the project files, and for each bank an equal-weighted "
            "**peer-bank index built from the other five banks**. The Part B notebook's macro series (Nifty Bank, USD/INR, "
            "crude, India VIX) are not stored in the repository, so they are not used here; their lag-model results remain "
            "on the *Lag model* page.")
    freq = st.sidebar.radio("Data frequency", ["Daily", "Weekly"], index=1, horizontal=True,
                            help="Weekly (Friday close) reduces day-to-day noise and non-synchronous trading effects.")
    t1, t2, t3 = st.tabs(["1 · Stationarity (ADF & KPSS)", "2 · ARDL bounds test", "3 · Short-run vs long-run"])

    with t1:
        adf = _adf(px_all, vol_all, freq)
        show = st.radio("Show", ["Bank prices", "Peer indices", "Volumes", "All"], horizontal=True)
        key = {"Bank prices": "ln price", "Peer indices": "ln peer", "Volumes": "ln volume", "All": ""}[show]
        t = adf[adf.index.str.startswith(key)] if key else adf
        st.dataframe(t.style.format("{:.4f}", subset=["Level ADF p", "Level KPSS p", "1st diff ADF p", "1st diff KPSS p"])
                     .map(lambda v: "background-color:rgba(234,179,8,0.25)" if v == "I(1)" else
                          ("background-color:rgba(34,197,94,0.30)" if v == "I(0)" else ("background-color:rgba(239,68,68,0.30)" if "I(2)" in str(v) else "")),
                          subset=["Order of integration"]), width="stretch")
        st.caption("ADF: H0 = unit root (p < 0.05 → stationary). KPSS: H0 = stationary (p < 0.05 → non-stationary; "
                   "statsmodels caps KPSS p-values at 0.01 and 0.10). Order of integration is taken from ADF on level, "
                   "1st and 2nd difference.")
        cnt = t["Order of integration"].value_counts()
        lab = t.index.str.replace("ln price: ", "").str.replace("ln ", "")
        fig = go.Figure(go.Bar(x=lab, y=t["Level ADF p"], name="Level", marker_color=GREY))
        d1 = t["1st diff ADF p"]
        all_tiny = bool((d1 < 0.001).all())
        fig.add_bar(x=lab, y=d1, marker_color="#e5484d",
                    name="First difference (every p < 0.001, so the bars are almost invisible)" if all_tiny else "First difference",
                    text=None if all_tiny else ["< 0.001" if v < 0.001 else f"{v:.3f}" for v in d1], textposition="outside",
                    textfont=dict(color="#fca5a5", size=11), cliponaxis=False)
        fig.add_hline(y=0.05, line_dash="dash", annotation_text="5% significance", annotation_position="top right")
        fig.update_layout(barmode="group", title=f"ADF p-values: levels vs first differences ({freq.lower()})",
                          yaxis_title="ADF p-value", xaxis_tickangle=-25, height=600,
                          margin=dict(b=190), yaxis_range=[0, 1.05])
        i2 = int((adf["Order of integration"].str.contains("I\\(2")).sum())
        chart(fig, [
            f"{cnt.get('I(1)', 0)} of {len(t)} series shown are **I(1)**: they wander in levels (high ADF p-value, grey) but "
            f"their changes are stationary (red bars far below 5%). {cnt.get('I(0)', 0)} are **I(0)** (stationary in levels).",
            "The red first-difference bars are close to zero (p-values far below 5%), which is exactly what "
            "stationary returns look like.",
            "Bank prices behaving like a random walk is what weak-form market efficiency predicts: yesterday's price level "
            "does not pull today's price back to a fixed mean.",
            (lambda v: f"Log trading volume is I(0) for {int((v == 'I(0)').sum())} of {len(v)} banks: activity spikes around news and then "
             "reverts to normal levels.")(adf.loc[adf.index.str.startswith("ln volume"), "Order of integration"]),
            ("**No series is I(2)**, so the ARDL bounds test is valid: it allows a mix of I(0) and I(1) regressors but breaks "
             "down with I(2) data." if i2 == 0 else f"⚠️ {i2} series look I(2); ARDL is not valid for those."),
            "Practical consequence: regressing one price level on another without a cointegration test risks a *spurious "
            "regression*; returns (first differences) are safe for the short-run models used elsewhere in the app.",
        ], kind="info")

    with t2:
        c = st.columns([2, 2, 1, 1])
        bank = c[0].selectbox("Dependent variable (bank, ln price)", BANKS, index=BANKS.index("Federal Bank") if "Federal Bank" in BANKS else 0)
        others = [b for b in BANKS if b != bank]
        regs = c[1].multiselect("Regressors (in levels)", ["Peer-bank index", "Own trading volume"] + others,
                                default=["Peer-bank index"], max_selections=3)
        maxlag = c[2].number_input("Max lag", 1, 12, 6)
        ic = c[3].selectbox("Lag criterion", ["bic", "aic"])
        trend = st.radio("Deterministic terms", ["Unrestricted constant (case 3)", "Constant + trend (case 5)"], horizontal=True)
        start, end = st.select_slider("Estimation window", options=list(px_all.index.date),
                                      value=(px_all.index[0].date(), px_all.index[-1].date()))
        if not regs:
            st.warning("Pick at least one regressor.")
            return
        try:
            res, sr_only, df = _ardl(px_all, vol_all, bank, tuple(regs), freq, int(maxlag), ic,
                                     "c" if trend.startswith("Unr") else "ct", str(start), str(end))
        except Exception as e:
            st.error(f"ARDL could not be estimated for this choice: {e}")
            return
        st.session_state["ardl_last"] = (bank, regs, res, sr_only, freq)
        s = res["summary"]
        k = st.columns(5)
        k[0].metric("Selected model", s["Selected order"])
        k[1].metric("Bounds F-statistic", f"{s['F-statistic']:.2f}")
        k[2].metric("5% bounds I(0) / I(1)", f"{s['I(0) bound']:.2f} / {s['I(1) bound']:.2f}")
        k[3].metric("Decision (5%)", s["Decision"])
        k[4].metric("Observations", s["n"])
        crit = s["crit"].copy()
        crit.index = [f"{100 - i:g}% significance" for i in crit.index]
        fig = go.Figure()
        for lvl, row in crit.iterrows():
            fig.add_shape(type="rect", x0=row["lower"], x1=row["upper"], y0=lvl, y1=lvl, line=dict(width=14, color="#e5e7eb"))
        fig.add_trace(go.Scatter(x=crit["lower"], y=crit.index, mode="markers", name="I(0) lower bound",
                                 marker=dict(symbol="line-ns", size=22, line=dict(width=3, color="#338ced"))))
        fig.add_trace(go.Scatter(x=crit["upper"], y=crit.index, mode="markers", name="I(1) upper bound",
                                 marker=dict(symbol="line-ns", size=22, line=dict(width=3, color="#ef4444"))))
        fig.add_vline(x=s["F-statistic"], line=dict(color="#f1f5f9", width=3),
                      annotation_text=f"F = {s['F-statistic']:.2f}", annotation_position="top")
        fig.update_layout(title=f"Bounds test for {bank}: F-statistic against Pesaran-Shin-Smith critical bounds (case {s['Case']})",
                          xaxis_title="F-statistic", height=380)
        msg = {"Cointegrated": f"F = {s['F-statistic']:.2f} is **above the I(1) upper bound** ({s['I(1) bound']:.2f}): "
                               f"{bank}'s price and the regressors share a **long-run equilibrium** (cointegration), whatever their "
                               "integration order. The long-run coefficients and error-correction term below are meaningful.",
               "No level relationship": f"F = {s['F-statistic']:.2f} is **below the I(0) lower bound** ({s['I(0) bound']:.2f}): there is "
                                        f"**no long-run level relationship**. {bank}'s price can drift away from the regressors "
                                        "permanently; only short-run (return-on-return) effects should be interpreted.",
               "Inconclusive": f"F = {s['F-statistic']:.2f} lies **between the bounds** ({s['I(0) bound']:.2f}–{s['I(1) bound']:.2f}): the "
                               "result depends on whether the regressors are I(0) or I(1). With I(1) regressors (see tab 1) the upper "
                               "bound applies, so treat cointegration as **not established**."}[s["Decision"]]
        chart(fig, [msg,
                    f"Asymptotic p-values: {s['p-value I(0)']:.3f} if all regressors were I(0), {s['p-value I(1)']:.3f} if all were I(1).",
                    f"Lag order chosen by {ic.upper()} up to {maxlag} {freq.lower()} periods; the error-correction form needs at "
                    f"least one lag of each variable, so it is estimated as {s['UECM order']}. Standard errors are HAC (Newey-West)."],
              kind="good" if s["Decision"] == "Cointegrated" else "info")
        lvl = df.copy()
        lvl = (lvl - lvl.iloc[0])
        fig2 = go.Figure()
        fig2.add_scatter(x=lvl.index, y=lvl["y"], name=bank, line=dict(color=BANK_COLORS.get(bank, "#e5484d")))
        cmap = colors_for([r for r in regs])
        for r in regs:
            fig2.add_scatter(x=lvl.index, y=lvl[r], name=r, line=dict(color=cmap[r] if r in BANK_COLORS else GREY))
        fig2.update_layout(title="Log levels rebased to 0 at the start of the window (log change since start)",
                           yaxis_title="ln(level) − ln(start)")
        gap = float((lvl["y"] - lvl[regs[0]]).iloc[-1])
        chart(fig2, [f"Over the window, {bank}'s log price moved {lvl['y'].iloc[-1]:+.2f} versus {lvl[regs[0]].iloc[-1]:+.2f} for "
                     f"{regs[0]} (gap {gap:+.2f} log points ≈ {np.expm1(gap):+.0%}).",
                     "A persistent, widening gap is what a 'no level relationship' result looks like visually; cointegrated "
                     "series cross back and forth around a stable spread."])
        st.markdown("**Diagnostics on the error-correction regression**")
        st.dataframe(res["diag"].set_index("Test").style.format({"p-value": "{:.4f}"}), width="stretch")
        st.caption("Heteroskedastic and fat-tailed errors are normal for equity returns; they are handled with HAC standard "
                   "errors. Serial correlation, if flagged, suggests raising the maximum lag.")

    with t3:
        last = st.session_state.get("ardl_last")
        if not last:
            st.info("Run the ARDL bounds test in tab 2 first.")
            return
        bank, regs, res, sr_only, fq = last
        s, lr, ect = res["summary"], res["long_run"], res["ect"]
        st.markdown(f"**{bank}** · {s['Selected order']} · {fq.lower()} data · decision: **{s['Decision']}**")
        if s["Decision"] == "Cointegrated":
            c = st.columns(3)
            c[0].metric("Error-correction (speed of adjustment)", f"{ect['coef']:.4f}", help="Coefficient on y(t-1) in the ECM")
            c[1].metric("ECT p-value", f"{ect['p']:.4f}")
            c[2].metric("Half-life of a deviation", f"{ect['half_life']:.1f} {fq.lower()[:-2] if fq != 'Daily' else 'day'}s"
                        if np.isfinite(ect["half_life"]) else "-")
            st.markdown("**Long-run coefficients (elasticities)**")
            st.dataframe(lr.style.format("{:.4f}"), width="stretch")
            st.markdown("**Short-run coefficients (error-correction model)**")
            st.dataframe(res["short_run"].style.format("{:.4f}"), width="stretch")
            fig = go.Figure()
            fig.add_bar(x=list(lr.index), y=lr["Long-run coefficient"], name="Long-run elasticity", marker_color="#e5484d",
                        error_y=dict(type="data", array=1.96 * lr["Std. error"]))
            l0 = [res["short_run"].loc[f"D.{r}.L0", "Coefficient"] if f"D.{r}.L0" in res["short_run"].index else np.nan for r in lr.index]
            fig.add_bar(x=list(lr.index), y=l0, name="Short-run (same-period) effect", marker_color="#338ced")
            fig.update_layout(barmode="group", title="Short-run vs long-run effect on the bank's price (95% CI on long-run)",
                              yaxis_title="Elasticity")
            chart(fig, [f"The error-correction term {ect['coef']:.3f} is negative{' and significant' if ect['p'] < 0.05 else ''}: "
                        f"when the price is above its long-run equilibrium it falls back, closing half the gap in about "
                        f"{ect['half_life']:.1f} periods.",
                        f"Long-run: a 1% permanent rise in {lr.index[0]} goes with a {lr.iloc[0, 0]:.2f}% move in {bank}'s price "
                        f"(p = {lr.iloc[0, 3]:.3f})."], kind="good")
        else:
            st.warning("The bounds test does not establish a long-run relationship, so long-run coefficients would be "
                       "unreliable (they come from a possibly spurious levels relationship). Shown for reference only, "
                       "with the short-run model in first differences as the main result.")
            with st.expander("Long-run coefficients (not statistically supported - reference only)"):
                st.dataframe(lr.style.format("{:.4f}"), width="stretch")
            st.markdown("**Short-run model in first differences (log returns)** with lags 0-2 of each regressor and one lag of "
                        "the bank's own return, HAC standard errors")
            st.dataframe(sr_only.style.format("{:.4f}").map(lambda v: "background-color:rgba(34,197,94,0.30)" if v < 0.05 else "",
                                                            subset=["p-value"]), width="stretch")
            sr = sr_only.reset_index().rename(columns={"index": "Term"})
            def _nice(term):
                base, _, lag = term.rpartition(".L")
                base = base.replace("D.y", f"{bank} return").replace("D.", "")
                return f"Δ {base} (lag {lag})" if lag.isdigit() else term
            fig = go.Figure(go.Bar(x=[_nice(x) for x in sr["Term"]], y=sr["Coefficient"], error_y=dict(type="data", array=1.96 * sr["Std. error"]),
                                   marker_color=np.where(sr["p-value"] < 0.05, "#e5484d", GREY)))
            fig.update_layout(title=f"{bank}: short-run elasticities (red = significant at 5%, bars = 95% CI)",
                              yaxis_title="Coefficient", xaxis_tickangle=-20)
            sig = sr[sr["p-value"] < 0.05]
            l0 = sr[sr["Term"].str.endswith(".L0") & ~sr["Term"].str.startswith("D.y")]
            pts = [f"Same-period effect of {t.replace('D.', '').replace('.L0', '')}: {c:.2f} (p = {p:.3f}) — a 1% move "
                   f"goes with a {c:.2f}% move in {bank} in the same {fq.lower()[:-2] if fq != 'Daily' else 'day'}."
                   for t, c, p in l0[["Term", "Coefficient", "p-value"]].values]
            lag_sig = sig[~sig["Term"].str.endswith(".L0")]
            pts.append("No lagged term is significant, so the adjustment happens within the same period (consistent with "
                       "efficient pricing)." if lag_sig.empty else
                       "Significant lagged terms: " + ", ".join(lag_sig["Term"]) + " — part of the effect arrives with a delay.")
            chart(fig, pts)
        st.caption("Short-run = effect of a change this period; long-run = total effect once the system settles. Long-run "
                   "results are reported only when the bounds test supports a level relationship (\"wherever statistically applicable\").")
