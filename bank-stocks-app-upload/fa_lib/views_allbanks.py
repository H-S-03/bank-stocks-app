"""All 14 class banks: data quality, fundamental scorecard, peer trends, and a sample switch used by other pages."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .ui import ACCENT, GREY, SHORT, chart, insight, page_header

DATA = Path(__file__).resolve().parents[1] / "data"
PROJECT = ["Bank of Maharashtra", "South Indian Bank", "Punjab and Sindh Bank", "Federal Bank", "IDBI Bank", "AU Small Finance Bank"]
OTHER_C = "#338ced"
# metric: (label, higher is better)
METRICS = {"ROA": ("Return on assets", True), "ROE": ("Return on equity", True), "NIM": ("Net interest margin", True),
           "GNPA": ("Gross NPA", False), "NNPA": ("Net NPA", False), "Cost-to-Income": ("Cost-to-income", False),
           "CRAR": ("Capital adequacy (CRAR)", True), "CET1": ("Core equity (CET1)", True), "LCR": ("Liquidity coverage", True)}
FLAGGED_DEFAULT = ["Karur Vysya Bank"]


@st.cache_data
def load_all():
    return pd.read_csv(DATA / "all_banks_annual.csv"), pd.read_csv(DATA / "all_banks_quality.csv")


def sample_picker(key, where=st):
    """Radio used on the ML and profitability pages. Returns (data, label, impute)."""
    choice = where.radio("Sample", ["Project banks (6)", "All class banks (14)"], horizontal=True, key=f"{key}_sample",
                         help="All class banks = the 14 banks collected from all groups (data/all_banks_annual.csv). Rows "
                              "from other groups are as supplied, after unit fixes; see the All banks page for the quality log.")
    if choice.startswith("Project"):
        return pd.read_csv(DATA / "bank_annual_with_outcomes.csv"), "6 project banks", False
    d, _ = load_all()
    excl = where.multiselect("Leave out banks with flagged data", sorted(d["Bank"].unique()), default=FLAGGED_DEFAULT,
                             key=f"{key}_excl", help="Karur Vysya Bank's ₹ amounts have been corrected (they were 10x too small), but its "
                                                     "stock return and volatility series still look unusual (-72%, +175% in a year), "
                                                     "so it is left out by default.")
    d = d[~d["Bank"].isin(excl)].reset_index(drop=True)
    return d, f"{d['Bank'].nunique()} class banks", True


def _colors(banks, highlight):
    return [ACCENT if b in highlight else OTHER_C for b in banks]


def render(ctx):
    d, q = load_all()
    page_header("All class banks (14): peer comparison and fundamental ranking",
                "Annual fundamentals collected from all groups (FY2016-17 to FY2025-26). Use it to see where the six project "
                "banks stand among their peers and to shortlist banks on fundamentals.")
    st.info("**Data.** 14 banks from 7 groups (one group did not submit). The six project banks use the verified Part A data; the "
            "other eight are as supplied by their groups, with unit fixes only (percent → fraction for Citibank and Karur Vysya; Karur Vysya's ₹ amounts × 10, "
            "checked against its published FY2025-26 profit of ₹2,510 cr). Other suspicious values are flagged, not edited. Daily-price analyses elsewhere in the app cover the six project banks; "
            "the other banks' live prices can be added on the *Portfolio analytics (stocks)* page.")
    with st.expander(f"Data-quality log ({len(q)} items) and downloads"):
        st.dataframe(q, width="stretch", hide_index=True)
        c = st.columns(2)
        c[0].download_button("Download cleaned 14-bank data (CSV)", d.to_csv(index=False).encode(), "all_banks_annual.csv", "text/csv")
        raw = DATA / "Combined_Data_14_banks_raw.xlsx"
        if raw.exists():
            c[1].download_button("Download original combined file (Excel)", raw.read_bytes(), raw.name,
                                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    c = st.columns([2, 2, 3])
    basis = c[0].radio("Score on", ["Latest year", "Last 3 years (average)"], key="ab_basis")
    last = int(d["FY_End"].max())
    excl = c[1].multiselect("Leave out", sorted(d["Bank"].unique()), default=FLAGGED_DEFAULT, key="ab_excl")
    hl = c[2].multiselect("Highlight", sorted(d["Bank"].unique()), default=PROJECT, key="ab_hl")
    dd = d[~d["Bank"].isin(excl)]
    snap = (dd[dd["FY_End"] == last] if basis.startswith("Latest") else dd[dd["FY_End"] > last - 3]).groupby("Bank")[list(METRICS)].mean()

    st.subheader("Fundamental scorecard")
    st.caption("Each metric is turned into a percentile rank among the banks shown (100 = best; for NPAs and cost-to-income lower is "
               "better). The score is the weighted average of the available percentiles. Set a weight to 0 to drop a metric.")
    wc = st.columns(len(METRICS))
    wts = {m: wc[i].number_input(m, 0.0, 5.0, 2.0 if m in ("ROA", "GNPA", "CRAR") else 1.0, 0.5, key=f"ab_w_{m}")
           for i, m in enumerate(METRICS)}
    if sum(wts.values()) == 0:
        st.warning("Give at least one metric a weight above 0.")
        return
    pct = pd.DataFrame({m: snap[m].rank(pct=True, ascending=hb) * 100 for m, (_, hb) in METRICS.items()})
    w = pd.Series(wts)
    score = (pct * w).sum(axis=1) / pct.notna().mul(w).sum(axis=1)
    cover = pct.notna().mul(w).sum(axis=1) / w.sum()
    score = score.sort_values(ascending=False)
    fig = go.Figure(go.Bar(x=score.values, y=score.index, orientation="h", marker_color=_colors(score.index, hl),
                           text=[f"{v:.0f}" for v in score.values], textposition="outside"))
    fig.update_layout(title=f"Fundamental score, {'FY' + str(last - 1) + '-' + str(last)[-2:] if basis.startswith('Latest') else 'average of the last 3 years'} "
                            "(red = highlighted banks)", xaxis_title="Score (0–100)", xaxis_range=[0, 110], yaxis=dict(autorange="reversed"),
                      height=max(420, 34 * len(score) + 140), showlegend=False)
    rank = {b: i + 1 for i, b in enumerate(score.index)}
    ours = [b for b in PROJECT if b in rank]
    best_ours = min(ours, key=rank.get) if ours else None
    pts = [f"Top three on fundamentals: **{score.index[0]}** ({score.iloc[0]:.0f}), {score.index[1]} ({score.iloc[1]:.0f}), "
           f"{score.index[2]} ({score.iloc[2]:.0f})."]
    if best_ours:
        pts.append(f"Best of the six project banks: **{best_ours}**, rank {rank[best_ours]} of {len(score)}. Project-bank ranks: "
                   + ", ".join(f"{SHORT.get(b, b)} {rank[b]}" for b in sorted(ours, key=rank.get)) + ".")
    low = cover[cover < 0.8]
    if len(low):
        pts.append("Scored on fewer metrics because of missing data: " + ", ".join(f"{b} ({v:.0%} of weight)" for b, v in low.items()) + ".")
    pts.append("This ranks balance-sheet quality, not the share price: a strong bank can still be an expensive stock.")
    chart(fig, pts)

    show = snap.loc[score.index].astype(float).copy()
    show.insert(0, "Score", score)
    show.insert(0, "Rank", range(1, len(show) + 1))
    fmt = {"Score": lambda v: f"{v:.0f}", "Rank": lambda v: f"{v:.0f}", "LCR": lambda v: "-" if pd.isna(v) else f"{v:.2f}x",
           **{m: (lambda v: "-" if pd.isna(v) else f"{v:.2%}") for m in METRICS if m != "LCR"}}
    st.dataframe(show.style.format(fmt)
                 .apply(lambda r: ["background-color:rgba(229,72,77,.18)" if r.name in hl else "" for _ in r], axis=1),
                 width="stretch")

    fig = px.imshow(pct.loc[score.index].round(0), text_auto=".0f", color_continuous_scale="RdYlGn", zmin=0, zmax=100, aspect="auto",
                    title="Percentile by metric (100 = best among these banks)")
    fig.update_layout(height=max(420, 34 * len(score) + 150), coloraxis_showscale=False)
    strong = {b: pct.loc[b].idxmax() for b in score.index[:3]}
    chart(fig, ["Strongest metric for the top three: " + ", ".join(f"{b}: {m}" for b, m in strong.items()) + ".",
                "A bank that is green across profitability, asset quality and capital is a robust pick; red in NPA columns is the "
                "usual reason a bank ranks low."])

    st.subheader("Trend against peers")
    c = st.columns([2, 4])
    metric = c[0].selectbox("Metric", list(METRICS), key="ab_metric")
    pick = c[1].multiselect("Banks to draw", sorted(dd["Bank"].unique()), default=[b for b in PROJECT if b in dd["Bank"].unique()][:6],
                            key="ab_pick")
    pv = dd.pivot_table(index="FY_End", columns="Bank", values=metric)
    med, q1, q3 = pv.median(axis=1), pv.quantile(0.25, axis=1), pv.quantile(0.75, axis=1)
    fig = go.Figure()
    fig.add_scatter(x=list(pv.index) + list(pv.index[::-1]), y=list(q3) + list(q1[::-1]), fill="toself", fillcolor="rgba(148,163,184,.15)",
                    line=dict(width=0), name="Middle 50% of class banks", hoverinfo="skip")
    fig.add_scatter(x=pv.index, y=med, name="Class median", line=dict(color="#f1f5f9", width=3, dash="dot"))
    pal = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
    for i, b in enumerate(pick[:8]):
        fig.add_scatter(x=pv.index, y=pv[b], name=b, mode="lines+markers", line=dict(color=pal[i]), marker=dict(size=7))
    hb = METRICS[metric][1]
    fig.update_layout(title=f"{metric}: selected banks vs the class median ({'higher' if hb else 'lower'} is better)",
                      xaxis_title="Financial year ending (March)", yaxis_tickformat=".1%" if metric != "LCR" else ".2f", hovermode="x unified")
    if pick:
        lv = pv.iloc[-1][pick[:8]].dropna()
        better = [b for b, v in lv.items() if (v > med.iloc[-1]) == hb]
        pts = [f"Class median {metric} moved from {med.iloc[0]:.2%} to {med.iloc[-1]:.2%}." if metric != "LCR" else
               f"Class median LCR moved from {med.iloc[0]:.2f}x to {med.iloc[-1]:.2f}x.",
               f"Better than the median in the latest year: {', '.join(better) if better else 'none of the selected banks'}."]
    else:
        pts = ["Select banks to compare with the class median."]
    if len(pick) > 8:
        pts.append("Only the first eight selected banks are drawn (eight colours keep lines distinguishable).")
    chart(fig, pts)

    st.subheader("Stock risk and return (annual data, listed banks)")
    rr = dd.groupby("Bank").agg(ret=("Return_Avg", "mean"), vol=("Vol_Avg", "mean"), yrs=("Return_Avg", "count")).dropna()
    rr = rr[rr["yrs"] >= 3]
    fig = go.Figure(go.Scatter(x=rr["vol"], y=rr["ret"], mode="markers+text", text=list(rr.index), textposition="top center",
                               marker=dict(size=14, color=_colors(rr.index, hl), line=dict(color="#0b1220", width=1)),
                               customdata=rr["yrs"], hovertemplate="%{text}<br>avg return %{y:.1%}<br>avg volatility %{x:.1%}<br>%{customdata} years"))
    fig.update_layout(title="Average annual stock return vs volatility (as reported by each group)", xaxis_title="Average volatility",
                      yaxis_title="Average annual return", xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=540)
    rr["ratio"] = rr["ret"] / rr["vol"]
    chart(fig, [f"Best return per unit of risk: {rr['ratio'].idxmax()}; weakest: {rr['ratio'].idxmin()}.",
                "Groups computed returns and volatility in their own way (window and method), so treat this chart as indicative; "
                "the daily-price pages use one consistent method for the six project banks."])
    top = score.index[:5].tolist()
    insight([f"On fundamentals ({basis.lower()}), the shortlist is: " + ", ".join(f"{i + 1}. {b}" for i, b in enumerate(top)) + ".",
             "Before any investment view, check price and valuation (P/B, trend) for these banks; the daily analytics and live "
             "prices are available for any listed bank on the Portfolio and Algorithmic trading pages.",
             "This is decision support for an academic project, not investment advice."], title="Shortlist", kind="good")
