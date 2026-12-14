"""Page: Variable selection - three separate models for ROA, ROE and NIM."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import regression as rg
from .ui import BANK_COLORS, GREY, chart, insight, page_header
from .views_allbanks import sample_picker

UNIT = {"ROA": "pp of ROA", "ROE": "pp of ROE", "NIM": "pp of NIM"}
# sign that standard banking theory expects (+1 / -1); 0 or missing = either sign is defensible
_ALL = lambda s: {"ROA": s, "ROE": s, "NIM": s}
EXPECTED = {"GNPA": _ALL(-1), "NNPA": _ALL(-1), "Cost-to-Income": _ALL(-1), "Fraud amount / assets": _ALL(-1),
            "CRAR": {"ROA": 1, "ROE": 0, "NIM": 1}, "CET1": {"ROA": 1, "ROE": 0, "NIM": 1},
            "Loan-to-Deposit": _ALL(1), "Advances growth": _ALL(1)}
SIGN_TXT = {
    "GNPA": ("higher bad loans eat into profit through provisions", "unexpected: check for reverse causality or collinearity"),
    "NNPA": ("unprovided bad loans depress earnings", "unexpected sign"),
    "CRAR": ("better-capitalised banks earn more (lower funding cost, room to lend)", "more capital dilutes returns on equity"),
    "CET1": ("stronger core capital goes with higher profitability", "core capital dilutes returns"),
    "Cost-to-Income": ("unexpected: costlier banks earning more", "less efficient banks keep less of each rupee of income"),
    "Loan-to-Deposit": ("deploying more deposits as loans raises interest income", "aggressive lending lowers profitability"),
    "LCR": ("liquidity buffers go with profitability", "holding low-yield liquid assets costs income"),
    "ln(Total Assets)": ("scale economies", "larger banks in this sample are the weaker public-sector names"),
    "Advances growth": ("faster loan growth lifts income", "fast growth comes with lower margins or higher provisions"),
    "Deposit growth": ("deposit franchise growth supports earnings", "expensive deposit mobilisation"),
    "Fraud amount / assets": ("unexpected sign", "fraud losses hit profit directly"),
}


@st.cache_data(show_spinner=False)
def _run(ann, dep, cands, method, alpha, vif_lim, lag, fe, cov, winsor):
    d = rg.prepare(ann, winsor_roe=winsor)
    x, X, y = rg.design(d, dep, list(cands), lag=lag, fe=False)
    log = []
    keep, l1 = rg.vif_screen(X, vif_lim)
    log += l1 or [f"All VIFs ≤ {vif_lim:g}; nothing dropped."]
    lasso_coef = None
    if method == "Backward elimination (p-value)":
        cols, l2 = rg.backward(y, X[keep], alpha, cov=cov, groups=x["Bank"])
    elif method == "Stepwise (AIC)":
        cols, l2 = rg.stepwise_aic(y, X[keep])
    else:
        cols, l2, lasso_coef = rg.lasso_select(y, X[keep])
    log += l2
    if not cols:
        cols = [max(keep, key=lambda c: abs(np.corrcoef(X[c], y)[0, 1]))]
        log.append("No variable survived; kept the single most correlated one.")
    # estimate the final model on the SAME observations used for selection; otherwise rows that were dropped only because an
    # unselected candidate was missing would re-enter and can change the p-values of the selected variables
    x2, X2, y2 = rg.design(d, dep, cols, lag=lag, fe=fe)
    same = x2.index.isin(x.index)
    x2, X2, y2 = x2[same], X2[same], y2[same]
    res = rg.fit(y2, X2, cov, x2["Bank"])
    std = rg.standardised(res, X2, y2)
    diag = rg.diagnostics(res, X2)
    vif_final = rg.vif(X2[cols]) if len(cols) > 1 else pd.Series([1.0], index=cols)
    lobo = rg.lobo_rmse(d, dep, cols, lag=lag, rows=x.index)
    tab = pd.DataFrame({"Coefficient": res.params, "Std. error": res.bse, "t": res.tvalues, "p-value": res.pvalues})
    fitted = pd.DataFrame({"Bank": x2["Bank"], "FY": x2["FY_End"], "Actual": y2, "Fitted": res.fittedvalues})
    stats = {"n": int(res.nobs), "R2": res.rsquared, "Adj R2": res.rsquared_adj, "F p": float(res.f_pvalue) if res.f_pvalue is not None else np.nan,
             "AIC": res.aic, "LOBO RMSE": lobo[0], "Baseline RMSE": lobo[1]}
    corr = d[[dep] + list(cands)].corr()[dep].drop(dep)
    return {"log": log, "cols": cols, "tab": tab, "std": std, "diag": diag, "vif": vif_final, "stats": stats,
            "fitted": fitted, "screened": keep, "lasso": lasso_coef, "corr": corr}


def render(ctx):
    page_header("Profitability drivers: variable selection for ROA, ROE and NIM",
                "Three separate models, each with one profitability ratio as the dependent variable and banking "
                "indicators (asset quality, capital, efficiency, liquidity, size, growth, fraud) as candidates.")
    with st.sidebar:
        st.markdown("**Model settings**")
        method = st.selectbox("Selection method", ["Backward elimination (p-value)", "Stepwise (AIC)", "LASSO (5-fold CV)"])
        alpha = st.slider("Significance to stay (backward)", 0.01, 0.20, 0.10, 0.01)
        vif_lim = st.slider("VIF limit (multicollinearity screen)", 5.0, 20.0, 10.0, 1.0)
        lag = st.toggle("Use last year's indicators (t-1)", False,
                        help="Predictive version: explains this year's profitability with last year's indicators (reduces simultaneity).")
        fe = st.toggle("Bank fixed effects", False, help="Adds a dummy per bank so only within-bank variation identifies the effects.")
        cov = st.selectbox("Standard errors", ["HC3 (robust)", "Cluster (bank)"],
                           help="Only 6 banks, so cluster-robust standard errors are unreliable; HC3 is the default.")
        winsor = st.toggle("Winsorise ROE at 5/95%", True, help="Bank of Maharashtra FY2018-19 ROE is -208% (Part A note).")
    ann, sample_lbl, _ = sample_picker("pr")
    cands = st.multiselect("Candidate independent variables", list(rg.CANDIDATES), default=list(rg.CANDIDATES),
                           help="; ".join(f"{k}: {v}" for k, v in rg.CANDIDATES.items()))
    if len(cands) < 2:
        st.warning("Select at least two candidates.")
        return
    st.caption(f"Sample: {sample_lbl} × FY2016-17 to FY2025-26; NBFC / small-finance-bank transition years (AU, and in the 14-bank file "
               "Equitas and Ujjivan FY2016-17) are excluded as not bank-comparable. "
               "Growth variables lose each bank's first year. ROA, ROE and NIM are not used to explain each other "
               "(ROE = ROA × leverage is an identity), and market variables (P/B, return) are excluded because they react to profits.")
    covk = "HC3" if cov.startswith("HC3") else "Cluster (bank)"
    results = {dep: _run(ann, dep, tuple(cands), method, alpha, vif_lim, lag, fe, covk, winsor) for dep in rg.DEPENDENTS}

    # ---------- comparison across the three models
    st.subheader("Selected variables in the three models")
    grid = pd.DataFrame("", index=cands, columns=rg.DEPENDENTS)
    tone = pd.DataFrame("", index=cands, columns=rg.DEPENDENTS)
    for dep, r in results.items():
        for c in r["cols"]:
            p = r["tab"].loc[c, "p-value"]
            b = r["std"].loc[c, "Std. beta"]
            stars = "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""
            grid.loc[c, dep] = f"{b:+.2f} {stars}".replace("-", "−").strip()
            exp = EXPECTED.get(c, {}).get(dep, 0)
            kind = "neutral" if exp == 0 else ("expected" if np.sign(b) == exp else "unexpected")
            tone.loc[c, dep] = f"{kind}|{len(stars)}"
        for c in cands:
            if c not in r["screened"]:
                grid.loc[c, dep] = "VIF-dropped"
    used = [c for c in cands if any(grid.loc[c, d] not in ("", "VIF-dropped") for d in rg.DEPENDENTS)]
    order = used + [c for c in cands if c not in used]
    grid, tone = grid.loc[order], tone.loc[order]
    grid.index = [c if c in used else f"{c} (not selected)" for c in order]
    tone.index = grid.index
    base = {"expected": (34, 197, 94), "unexpected": (234, 179, 8), "neutral": (51, 140, 237)}

    def _style(col):
        out = []
        for v, t in zip(col, tone[col.name]):
            if not t:
                out.append("color:#64748b" if v else "")
                continue
            k, n = t.split("|")
            r_, g_, b_ = base[k]
            out.append(f"background-color:rgba({r_},{g_},{b_},{[0.12, 0.25, 0.38, 0.55][int(n)]});font-weight:{600 if int(n) else 400}")
        return out
    st.dataframe(grid.style.apply(_style, axis=0), width="stretch", height=38 + 35 * len(grid))
    st.caption("Number = standardised coefficient (change in the ratio, in standard deviations, for a 1-SD higher indicator); "
               "\\*\\*\\* p<0.01, \\*\\* p<0.05, \\* p<0.10. **Green** = sign economic theory expects, **amber** = "
               "unexpected sign, **blue** = theory allows either sign. Darker = more significant. Blank = not selected; "
               "VIF-dropped = removed before selection for multicollinearity.")
    summ = pd.DataFrame({dep: r["stats"] for dep, r in results.items()}).T
    fig = go.Figure()
    fig.add_bar(x=summ.index, y=summ["Adj R2"], name="Adjusted R² (in-sample)", marker_color="#e5484d")
    fig.add_bar(x=summ.index, y=1 - (summ["LOBO RMSE"] / summ["Baseline RMSE"]) ** 2, name="Out-of-sample R² (leave-one-bank-out)",
                marker_color="#338ced")
    fig.update_layout(barmode="group", title="How much of each profitability ratio the selected indicators explain",
                      yaxis_tickformat=".0%", yaxis_title="Share of variance explained")
    best = summ["Adj R2"].idxmax()
    oos = 1 - (summ["LOBO RMSE"] / summ["Baseline RMSE"]) ** 2
    chart(fig, [f"**{best}** is best explained in-sample (adjusted R² {summ.loc[best, 'Adj R2']:.0%}); "
                + ", ".join(f"{d}: {summ.loc[d, 'Adj R2']:.0%}" for d in summ.index if d != best) + ".",
                "The blue bars re-estimate each model without one bank and predict that bank: "
                + ", ".join(f"{d} {oos[d]:.0%}" for d in oos.index) + ". "
                + ("Out-of-sample fit is close to in-sample fit, so the relationships generalise across banks."
                   if (summ["Adj R2"] - oos).max() < 0.10 else
                   "Out-of-sample fit well below in-sample fit for " + ", ".join(summ.index[(summ["Adj R2"] - oos) >= 0.10]) +
                   " means part of that relationship is bank-specific."),
                (lambda common: "Selected in at least two of the three models: " + ", ".join(common) + "."
                 if common else "No indicator is selected in more than one model: each ratio has its own drivers.")(
                    [c for c in cands if sum(c in results[d]["cols"] for d in rg.DEPENDENTS) >= 2])])

    # ---------- detail per dependent
    st.subheader("Model detail")
    dep = st.radio("Dependent variable", rg.DEPENDENTS, horizontal=True)
    r = results[dep]
    k = st.columns(5)
    k[0].metric("Observations", r["stats"]["n"])
    k[1].metric("R²", f"{r['stats']['R2']:.3f}")
    k[2].metric("Adjusted R²", f"{r['stats']['Adj R2']:.3f}")
    k[3].metric("F-test p-value", f"{r['stats']['F p']:.2e}")
    k[4].metric("Leave-one-bank-out RMSE", f"{r['stats']['LOBO RMSE']:.2%}",
                delta=f"{r['stats']['LOBO RMSE'] - r['stats']['Baseline RMSE']:+.2%} vs mean-only", delta_color="inverse")
    with st.expander("Selection log (how the variables were chosen)", expanded=False):
        for line in r["log"]:
            st.markdown("- " + line)
    st.dataframe(r["tab"].style.format("{:.4f}").map(lambda v: "background-color:rgba(34,197,94,0.30)" if v < 0.05 else "", subset=["p-value"]),
                 width="stretch")
    std = r["std"].sort_values("Std. beta")
    fig = go.Figure(go.Scatter(x=std["Std. beta"], y=std.index, mode="markers",
                               marker=dict(size=12, color=np.where(std["Std. beta"] > 0, "#22c55e", "#ef4444")),
                               error_x=dict(type="data", symmetric=False, array=std["hi"] - std["Std. beta"],
                                            arrayminus=std["Std. beta"] - std["lo"], color=GREY)))
    fig.add_vline(x=0, line_color="#94a3b8")
    fig.update_layout(title=f"{dep}: standardised coefficients with 95% confidence intervals", xaxis_title="Std. beta (SD change in "
                      f"{dep} per 1 SD change in the indicator)", height=max(320, 90 * len(std) + 120))
    pts = []
    for c, row in r["std"].sort_values("Std. beta", key=abs, ascending=False).iterrows():
        coef = r["tab"].loc[c, "Coefficient"]
        pos, neg = SIGN_TXT.get(c, ("positive link", "negative link"))
        unit = "1 pp" if c not in ("ln(Total Assets)",) else "10% larger balance sheet"
        eff = coef * (0.01 if c != "ln(Total Assets)" else np.log(1.1)) * 100
        pts.append(f"**{c}** ({'+' if coef > 0 else '−'}, p = {row['p-value']:.3f}): {unit} → {eff:+.2f} {UNIT[dep]}; "
                   f"{pos if coef > 0 else neg}.")
    pts.append(f"Confidence intervals crossing zero mean the sign is not reliable in this sample ({sample_lbl}, {r['stats']['n']} bank-years).")
    chart(fig, pts)
    f = r["fitted"]
    fig = go.Figure()
    for b in f["Bank"].unique():
        s = f[f["Bank"] == b]
        fig.add_scatter(x=s["Fitted"], y=s["Actual"], mode="markers", name=b, text=s["FY"].astype(str),
                        marker=dict(size=10, color=BANK_COLORS.get(b, GREY), line=dict(color="#111b2e", width=1)),
                        hovertemplate="%{text}<br>Fitted %{x:.2%}<br>Actual %{y:.2%}")
    lo_, hi_ = float(min(f["Fitted"].min(), f["Actual"].min())), float(max(f["Fitted"].max(), f["Actual"].max()))
    fig.add_scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", name="Perfect fit", line=dict(dash="dash", color=GREY))
    fig.update_layout(title=f"{dep}: actual vs fitted", xaxis_title="Fitted", yaxis_title="Actual", xaxis_tickformat=".1%",
                      yaxis_tickformat=".1%", height=520)
    resid = (f["Actual"] - f["Fitted"])
    worst = f.loc[resid.abs().idxmax()]
    chart(fig, [f"Points close to the dashed line are well explained. The largest miss is {worst['Bank']} FY{int(worst['FY'])} "
                f"(actual {worst['Actual']:.2%}, fitted {worst['Fitted']:.2%}).",
                "Average residual by bank: " + ", ".join(f"{b} {v:+.2%}" for b, v in resid.groupby(f['Bank']).mean().items()) +
                ". A bank with a consistently positive residual earns more than its indicators suggest (franchise or business-mix effect)."])
    a, b = st.columns(2)
    a.markdown("**Diagnostics**")
    a.dataframe(r["diag"].set_index("Test").style.format({"p-value": "{:.4f}"}), width="stretch")
    b.markdown("**VIF of the final variables**")
    b.dataframe(r["vif"].to_frame("VIF").style.format("{:.2f}"), width="stretch")
    insight(["Heteroskedasticity is handled by the robust (HC3) standard errors used for every p-value above.",
             "A RESET warning means the linear form misses some curvature (for example, losses in the NPA-crisis years behave "
             "differently from profits); treat coefficients as average associations, not causal effects.",
             (f"Largest VIF in the final model is {r['vif'].max():.1f} (below 5), so the selected indicators carry separate information."
              if r["vif"].max() < 5 else f"Largest VIF in the final model is {r['vif'].max():.1f}: some selected indicators overlap, "
              "so individual coefficients are less precise than the overall fit.")],
            title="Reading the diagnostics")
    if r["lasso"] is not None:
        st.markdown("**LASSO coefficients (standardised)**")
        st.dataframe(r["lasso"].to_frame("LASSO coefficient").style.format("{:.4f}"), width="stretch")
    st.markdown("**Simple correlation of each candidate with " + dep + "**")
    st.dataframe(r["corr"].to_frame("Correlation").style.format("{:.2f}").background_gradient(cmap="RdBu", vmin=-1, vmax=1),
                 width="stretch")
