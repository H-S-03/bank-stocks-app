"""Page: Goal programming - predictive (forecast next-year ROA) and prescriptive (bank portfolio)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st

from . import goalprog as gp
from .metrics import metrics_table, style_metrics
from .ui import BANK_COLORS, GREY, chart, insight, page_header

FEATS_ALL = ["ROA", "NIM", "Cost-to-Income", "GNPA", "NNPA", "CRAR", "CET1", "Loan-to-Deposit", "LCR"]
PUBLICATION_LAG_MONTHS = 2   # annual results for FY ending 31 Mar are assumed public by 1 June


def fy_available(asof):
    """Latest financial year (FY_End) whose annual results were public on the as-of date."""
    asof = pd.Timestamp(asof)
    y = asof.year if asof >= pd.Timestamp(asof.year, 3 + 1 + PUBLICATION_LAG_MONTHS, 1) else asof.year - 1
    return y


def forecast_roa(ann, feats, w_under, w_over, last_fy):
    """Fit predictive GP on pairs whose target year <= last_fy and predict ROA for last_fy + 1 from last_fy features."""
    pnl = gp.next_year_panel(ann, feats)
    tr = pnl[(pnl["Target year"] <= last_fy)].dropna(subset=feats + ["ROA next year"])
    m = gp.GPForecaster(w_under, w_over).fit(tr[feats], tr["ROA next year"])
    cur = pnl[pnl["FY_End"] == last_fy].dropna(subset=feats).set_index("Bank")
    return pd.Series(m.predict(cur[feats]), index=cur.index), m, len(tr)


def render(ctx):
    px_all, BANKS, load_csv, rf_default = ctx["px_all"], ctx["BANKS"], ctx["load_csv"], 0.065
    ann = load_csv("bank_annual_with_outcomes.csv")
    page_header("Goal programming: predictive and prescriptive",
                "Goal programming minimises weighted deviations from targets instead of optimising one objective. "
                "The predictive model forecasts next year's ROA; the prescriptive model uses that forecast, together with "
                "return, risk, asset-quality and capital goals, to allocate a portfolio across the six banks.")
    t1, t2 = st.tabs(["1 · Predictive GP: forecast next-year ROA", "2 · Prescriptive GP: bank portfolio allocation"])

    # ------------------------------------------------------------------ predictive
    with t1:
        st.markdown("**Model.** ROA(t+1) = a + Σ bⱼ·xⱼ(t) + n − p, minimise Σ (w_under·n + w_over·p) — a linear programme "
                    "(Charnes, Cooper & Ferguson). Equal weights give least-absolute-deviation regression, which is robust to the "
                    "NPA-crisis outliers; raising the over-prediction weight makes the forecast deliberately conservative.")
        c = st.columns([3, 1, 1, 1])
        feats = c[0].multiselect("Indicators at year t", FEATS_ALL, default=["ROA", "NIM", "Cost-to-Income", "GNPA", "CRAR"],
                                 key="gp_feats")
        w_under = c[1].number_input("Under-prediction weight", 0.1, 10.0, 1.0, 0.5)
        w_over = c[2].number_input("Over-prediction weight", 0.1, 10.0, 2.0, 0.5,
                                   help="Higher = over-estimating a bank's profitability is penalised more.")
        split = c[3].select_slider("Test target years from", [2022, 2023, 2024, 2025], value=2024)
        if not feats:
            st.warning("Select at least one indicator.")
            return
        pnl = gp.next_year_panel(ann, feats).dropna(subset=feats + ["ROA next year"])
        tr, te = pnl[pnl["Target year"] < split], pnl[pnl["Target year"] >= split]
        m = gp.GPForecaster(w_under, w_over).fit(tr[feats], tr["ROA next year"])
        lad = gp.GPForecaster(1, 1).fit(tr[feats], tr["ROA next year"])
        ols = sm.OLS(tr["ROA next year"], sm.add_constant(tr[feats])).fit()
        preds = {"Goal programming (chosen weights)": m.predict(te[feats]), "GP equal weights (LAD)": lad.predict(te[feats]),
                 "OLS regression": ols.predict(sm.add_constant(te[feats], has_constant="add")).values,
                 "Naive: ROA(t+1) = ROA(t)": te["ROA"].values}
        yt = te["ROA next year"].values
        ev = pd.DataFrame({k: {"MAE": np.mean(np.abs(v - yt)), "RMSE": np.sqrt(np.mean((v - yt) ** 2)),
                               "Over-prediction share": np.mean(v > yt), "Mean error (bias)": np.mean(v - yt)}
                           for k, v in preds.items()}).T
        st.markdown(f"Training pairs: **{len(tr)}** (target years {int(tr['Target year'].min())}–{int(tr['Target year'].max())}); "
                    f"test pairs: **{len(te)}** (target years {split}–{int(te['Target year'].max())}). Features standardised with "
                    "training statistics only.")
        st.dataframe(ev.style.format({"MAE": "{:.3%}", "RMSE": "{:.3%}", "Over-prediction share": "{:.0%}", "Mean error (bias)": "{:+.3%}"})
                     .highlight_min(subset=["MAE", "RMSE"], color="rgba(34,197,94,0.30)"), width="stretch")
        fig = go.Figure()
        cols = {"Goal programming (chosen weights)": "#e5484d", "GP equal weights (LAD)": "#e76624", "OLS regression": "#338ced",
                "Naive: ROA(t+1) = ROA(t)": GREY}
        for k in ev.index:
            fig.add_bar(x=["MAE", "RMSE"], y=ev.loc[k, ["MAE", "RMSE"]], name=k, marker_color=cols[k])
        fig.update_layout(barmode="group", title="Out-of-sample forecast error for next-year ROA (lower is better)",
                          yaxis_tickformat=".2%", yaxis_title="Error in ROA")
        bestm = ev["MAE"].idxmin()
        gpm = ev.loc["Goal programming (chosen weights)"]
        chart(fig, [f"Lowest out-of-sample MAE: **{bestm}** ({ev.loc[bestm, 'MAE']:.2%} of ROA).",
                    f"Goal programming with over-weight {w_over:g}: MAE {gpm['MAE']:.2%}, bias {gpm['Mean error (bias)']:+.2%}, "
                    f"over-predicts in {gpm['Over-prediction share']:.0%} of cases (OLS: {ev.loc['OLS regression', 'Over-prediction share']:.0%}).",
                    ("The naive persistence forecast is hard to beat: bank ROA moves slowly, so last year's ROA already contains "
                     "most of the information. The GP model's value is in controlling the *direction* of errors, not only their size."
                     if bestm.startswith("Naive") else
                     "The model beats naive persistence on this test period, so the indicators add information beyond last year's ROA."),
                    f"The test set has only {len(te)} bank-years ({te['Target year'].nunique()} target years × 6 banks), so treat these "
                    "error figures as indicative."])
        coef = m.coef_table()
        fig = go.Figure(go.Bar(x=coef.index, y=coef["Coefficient (per 1 SD)"],
                               marker_color=np.where(coef["Coefficient (per 1 SD)"] > 0, "#22c55e", "#ef4444")))
        fig.update_layout(title="Goal-programming coefficients (effect on next-year ROA of a 1-SD higher indicator)",
                          yaxis_tickformat=".2%", yaxis_title="Δ next-year ROA")
        big = coef["Coefficient (per 1 SD)"].abs().idxmax()
        chart(fig, [f"Largest effect: **{big}** ({coef.loc[big, 'Coefficient (per 1 SD)']:+.2%} of next-year ROA per 1 SD).",
                    "Signs to check against banking logic: higher current ROA and NIM should raise next year's ROA; higher "
                    "cost-to-income and GNPA should lower it. A counter-intuitive sign usually means the indicator overlaps with another one."])
        with st.expander("Coefficient table"):
            st.dataframe(coef.style.format("{:.5f}"), width="stretch")

        last_fy = int(ann["FY_End"].max())
        fc, mfull, ntr = forecast_roa(ann, feats, w_under, w_over, last_fy)
        bank = st.selectbox("Bank", BANKS, key="gp_bank")
        hist = ann[ann["Bank"] == bank].sort_values("FY_End")
        ins = pnl[pnl["Bank"] == bank]
        fig = go.Figure()
        fig.add_scatter(x=hist["FY_End"], y=hist["ROA"], name="Actual ROA", mode="lines+markers",
                        line=dict(color=BANK_COLORS.get(bank, "#e5484d")))
        fig.add_scatter(x=ins["Target year"], y=m.predict(ins[feats]), name="GP forecast made one year earlier", mode="markers",
                        marker=dict(symbol="diamond", size=10, color="#f1f5f9"))
        if bank in fc.index:
            fig.add_scatter(x=[last_fy, last_fy + 1], y=[hist["ROA"].iloc[-1], fc[bank]], name=f"Forecast for FY{last_fy + 1}",
                            mode="lines+markers", line=dict(dash="dash", color="#e5484d"), marker=dict(size=11, symbol="star"))
        fig.add_vrect(x0=split - 0.5, x1=int(te["Target year"].max()) + 0.5, fillcolor="#d28e05", opacity=0.25, line_width=0,
                      annotation_text="test period", annotation_position="top left")
        fig.update_layout(title=f"{bank}: ROA and goal-programming forecasts", yaxis_tickformat=".2%",
                          xaxis_title="Financial year ending (March)")
        chart(fig, [f"Diamonds are one-year-ahead forecasts. The star is the FY{last_fy + 1} forecast from FY{last_fy} indicators: "
                    f"**{fc.get(bank, np.nan):.2%}** vs {hist['ROA'].iloc[-1]:.2%} actual in FY{last_fy} (model refitted on all {ntr} pairs).",
                    "This is a model forecast, not reported data. It feeds the 'Forecast ROA' goal in the prescriptive tab."])
        st.dataframe(pd.DataFrame({f"ROA FY{last_fy} (actual)": ann[ann["FY_End"] == last_fy].set_index("Bank")["ROA"],
                                   f"ROA FY{last_fy + 1} (GP forecast)": fc}).loc[BANKS].style.format("{:.2%}"), width="stretch")

    # ------------------------------------------------------------------ prescriptive
    with t2:
        st.markdown("**Model.** Choose weights w (long-only, fully invested, each ≤ cap) to minimise the weighted, *normalised* "
                    "unwanted deviations from five goals. Risk is the annualised mean absolute deviation (MAD) of the daily "
                    "portfolio return, which keeps the problem linear.")
        c = st.columns(3)
        mode = c[0].radio("Decision date", ["Back-test (judge after the date)", "Live (latest data)"], horizontal=False)
        dates = list(px_all.index.date)
        if mode.startswith("Back"):
            asof = c[1].select_slider("As-of date", options=dates[400:-120], value=pd.Timestamp("2023-12-29").date()
                                      if pd.Timestamp("2023-12-29") in px_all.index else dates[len(dates) // 2])
        else:
            asof = dates[-1]
            c[1].metric("As-of date", str(asof))
        look = c[2].slider("Return look-back (years)", 1, 5, 3)
        cap = st.slider("Maximum weight per bank (hard constraint)", 0.2, 1.0, 0.40, 0.05)
        start = pd.Timestamp(asof) - pd.DateOffset(years=look)
        R = px_all.pct_change().loc[start:pd.Timestamp(asof)].dropna()
        last_fy = fy_available(asof)
        if last_fy < int(ann["FY_End"].min()) + 2:
            st.warning("Too little annual data before this date.")
            return
        fund = ann[ann["FY_End"] == last_fy].set_index("Bank").reindex(R.columns)
        feats_p = st.session_state.get("gp_feats") or ["ROA", "NIM", "Cost-to-Income", "GNPA", "CRAR"]
        fc_asof, _, ntr = forecast_roa(ann, feats_p, 1.0, 2.0, last_fy)
        attrs = {"GNPA": fund["GNPA"].values, "CRAR": fund["CRAR"].values,
                 "Forecast ROA": fc_asof.reindex(R.columns).fillna(fund["ROA"]).values}
        st.caption(f"No look-ahead: returns {R.index[0].date()} to {R.index[-1].date()}; fundamentals from FY{last_fy} (results assumed "
                   f"public by 1 June {last_fy}); ROA forecast for FY{last_fy + 1} from a predictive GP fitted on {ntr} pairs "
                   f"available at that date (over-prediction weight 2).")
        Rv = R.values
        ew = np.repeat(1 / R.shape[1], R.shape[1])
        a_ew = gp.achieved(ew, Rv, attrs)
        st.markdown("**Goals** (defaults: 10% better than the equal-weight portfolio on each goal)")
        gcols = st.columns(5)
        defaults = {"Return": a_ew["Return"] * 1.10, "Risk (MAD)": a_ew["Risk (MAD)"] * 0.90, "GNPA": a_ew["GNPA"] * 0.90,
                    "CRAR": a_ew["CRAR"] * 1.05, "Forecast ROA": a_ew["Forecast ROA"] * 1.10}
        targets, weights = {}, {}
        for i, (g, meta) in enumerate(gp.GOALS.items()):
            with gcols[i]:
                st.markdown(f"**{g}** ({meta['sense']})")
                targets[g] = st.number_input("Target (%)", value=round(defaults[g] * 100, 2), step=0.1, format="%.2f",
                                             key=f"t_{g}_{asof}_{look}") / 100
                st.caption(f"Equal weight: {a_ew[g]:.2%}")
                weights[g] = st.slider("Weight", 0.0, 5.0, 1.0, 0.5, key=f"w_{g}")
        method = st.radio("Goal-programming variant", ["Weighted GP", "Pre-emptive (lexicographic) GP"], horizontal=True)
        priorities = None
        if method.startswith("Pre"):
            order = st.multiselect("Priority order (first = most important; goals left out share the last level)", list(gp.GOALS),
                                   default=["Risk (MAD)", "GNPA", "Return", "CRAR", "Forecast ROA"])
            priorities = {g: (order.index(g) + 1 if g in order else len(order) + 1) for g in gp.GOALS}
        try:
            w = gp.solve_gp(Rv, attrs, targets, weights=None if priorities else weights, priorities=priorities, cap=cap)
        except Exception as e:
            st.error(f"The goal programme could not be solved: {e}")
            return
        # comparison portfolios with the same cap
        from scipy.optimize import minimize
        mu, cov = R.mean().values * 252, R.cov().values * 252
        cons, bnds = [{"type": "eq", "fun": lambda x: x.sum() - 1}], [(0, max(cap, 1 / len(mu)))] * len(mu)
        mv = minimize(lambda x: x @ cov @ x, ew, bounds=bnds, constraints=cons, method="SLSQP").x
        ms = minimize(lambda x: -(x @ mu - rf_default) / np.sqrt(x @ cov @ x), ew, bounds=bnds, constraints=cons, method="SLSQP").x
        ports = {"Goal programming": w, "Equal weight": ew, "Min variance": np.clip(mv, 0, 1), "Max Sharpe": np.clip(ms, 0, 1)}
        ach = pd.DataFrame({k: gp.achieved(v, Rv, attrs) for k, v in ports.items()}).T
        gt = pd.DataFrame({"Sense": [gp.GOALS[g]["sense"] for g in gp.GOALS], "Target": [targets[g] for g in gp.GOALS],
                           "Achieved (GP)": [ach.loc["Goal programming", g] for g in gp.GOALS]}, index=list(gp.GOALS))
        gt["Met?"] = [("✅" if (a >= t - 1e-9 if s == ">=" else a <= t + 1e-9) else "❌") for s, t, a in
                      zip(gt["Sense"], gt["Target"], gt["Achieved (GP)"])]
        gt["Shortfall"] = [max(0, t - a) if s == ">=" else max(0, a - t) for s, t, a in zip(gt["Sense"], gt["Target"], gt["Achieved (GP)"])]
        a, b = st.columns([3, 2])
        a.markdown("**Goal achievement**")
        a.dataframe(gt.style.format({"Target": "{:.2%}", "Achieved (GP)": "{:.2%}", "Shortfall": "{:.2%}"}), width="stretch")
        b.markdown("**Optimal weights**")
        b.dataframe(pd.DataFrame(ports, index=R.columns)[["Goal programming", "Equal weight"]].style.format("{:.1%}"), width="stretch")
        wdf = pd.DataFrame(ports, index=R.columns)
        fig = go.Figure()
        for k, colr in zip(wdf.columns, ["#e5484d", GREY, "#338ced", "#d28e05"]):
            fig.add_bar(x=wdf.index, y=wdf[k], name=k, marker_color=colr)
        fig.add_hline(y=cap, line_dash="dot", annotation_text=f"cap {cap:.0%}")
        fig.update_layout(barmode="group", title="Allocation: goal programming vs classical portfolios (same weight cap)",
                          yaxis_tickformat=".0%")
        met = (gt["Met?"] == "✅").sum()
        top = wdf["Goal programming"].sort_values(ascending=False)
        chart(fig, [f"The goal programme meets **{met} of 5 goals**" +
                    ("" if met == 5 else "; unmet: " + ", ".join(f"{g} (short by {gt.loc[g, 'Shortfall']:.2%})" for g in gt.index[gt['Met?'] == '❌'])) + ".",
                    f"Largest holdings: " + ", ".join(
                        f"{k} {v:.0%} (GNPA {fund.loc[k, 'GNPA']:.1%}, CRAR {fund.loc[k, 'CRAR']:.1%}, forecast ROA "
                        f"{attrs['Forecast ROA'][list(R.columns).index(k)]:.2%}, past return {R[k].mean() * 252:.0%})"
                        for k, v in top[top > 0.005].items()) + ".",
                    "Unlike max-Sharpe, which only trades return against variance, GP balances explicit fundamental goals, so the "
                    "allocation is easier to justify to an investment committee. Conflicting goals cannot all be met; the "
                    "weights or priorities decide which give way."])
        achn = ach.copy()
        for g in gp.GOALS:
            t = targets[g]
            achn[g] = achn[g] / t if gp.GOALS[g]["sense"] == ">=" else t / achn[g]
        fig = go.Figure()
        for k, colr in zip(achn.index, ["#e5484d", GREY, "#338ced", "#d28e05"]):
            fig.add_trace(go.Scatterpolar(r=list(achn.loc[k].clip(0, 2)) + [achn.loc[k].clip(0, 2).iloc[0]],
                                          theta=list(achn.columns) + [achn.columns[0]], name=k, line=dict(color=colr)))
        fig.add_trace(go.Scatterpolar(r=[1] * 6, theta=list(achn.columns) + [achn.columns[0]], name="Target = 1.0",
                                      line=dict(color="#f1f5f9", dash="dash")))
        fig.update_layout(title="Goal attainment (1.0 = target met; outside the dashed ring = better than target)", height=520,
                          polar=dict(radialaxis=dict(range=[0, 1.6], angle=90, tickangle=90, tickvals=[0.5, 1, 1.5], tickfont=dict(size=10))))
        short = (1 - achn.clip(upper=1)).mean(axis=1).sort_values()
        chart(fig, ["Each axis is scaled so that 1.0 is the target (for 'lower is better' goals, target ÷ achieved).",
                    "Average shortfall below target across the five goals: " + ", ".join(f"{k} {v:.1%}" for k, v in short.items()) +
                    f". Smallest overall shortfall: **{short.index[0]}**."])
        if mode.startswith("Back"):
            fut = px_all.pct_change().loc[pd.Timestamp(asof):].iloc[1:].dropna()
            if len(fut) > 30:
                rets = {k: pd.Series(fut.values @ v, index=fut.index) for k, v in ports.items()}
                eq = pd.DataFrame({k: (1 + v).cumprod() for k, v in rets.items()})
                fig = go.Figure()
                for k, colr in zip(eq.columns, ["#e5484d", GREY, "#338ced", "#d28e05"]):
                    fig.add_scatter(x=eq.index, y=eq[k], name=k, line=dict(color=colr, width=3 if k == "Goal programming" else 2))
                fig.update_layout(title=f"Out-of-sample growth of ₹1 after {asof} (weights fixed, daily rebalanced)", yaxis_title="Value of ₹1")
                mt = metrics_table(rets, rf_default, bench=rets["Equal weight"])
                chart(fig, [f"Over the {len(fut)} trading days after the decision date the GP portfolio returned "
                            f"{mt.loc['Goal programming', 'Total return']:.1%} (CAGR {mt.loc['Goal programming', 'CAGR']:.1%}, max drawdown "
                            f"{mt.loc['Goal programming', 'Max drawdown']:.1%}) vs {mt.loc['Equal weight', 'Total return']:.1%} for equal weight.",
                            "Only data up to the decision date was used to choose the weights, so this is a genuine out-of-sample test. "
                            "One period is one draw: a different as-of date can change the ranking."])
                st.dataframe(style_metrics(mt[["CAGR", "Volatility", "Sharpe", "Sortino", "Max drawdown", "Calmar", "Beta",
                                               "Jensen alpha", "Information ratio"]]), width="stretch")
