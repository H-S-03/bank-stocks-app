"""User-selected stocks: live Yahoo Finance prices, portfolio analytics and a live algo-trading universe."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

from . import live
from .metrics import drawdown_series, metrics_table, style_metrics
from .ui import GREY, chart, colors_for, insight

DEFAULT = ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "FEDERALBNK.NS", "TCS.NS", "INFY.NS", "RELIANCE.NS",
           "HINDUNILVR.NS", "LT.NS", "BHARTIARTL.NS"]


def options():
    return {f"{n} ({t})": t for grp, d in live.UNIVERSE.items() for n, t in sorted(d.items())}


def stock_picker(key, default=None, max_n=15):
    opts = options()
    inv = {v: k for k, v in opts.items()}
    c = st.columns([4, 2])
    picked = c[0].multiselect("Select stocks (banks and other NSE companies)", list(opts),
                              default=[inv[t] for t in (default or DEFAULT) if t in inv], key=f"{key}_pick", max_selections=max_n)
    extra = c[1].text_input("Other Yahoo Finance tickers (comma-separated)", key=f"{key}_extra", placeholder="e.g. TATAPOWER.NS, DMART.NS",
                            help="Any symbol that works on finance.yahoo.com. NSE stocks end in .NS, BSE stocks in .BO.")
    tickers = [opts[p] for p in picked] + [t.strip().upper() for t in extra.split(",") if t.strip()]
    return list(dict.fromkeys(tickers))


def latest_table(close):
    last = close.iloc[-1]
    def chg(days):
        i = max(0, len(close) - 1 - days)
        return last / close.iloc[i] - 1
    ytd_base = close[close.index.year == close.index[-1].year]
    yr = close.loc[close.index >= close.index[-1] - pd.Timedelta(days=365)]
    t = pd.DataFrame({"Company": [live.label(c) for c in close.columns], "Last close": last, "1 day": chg(1), "1 month": chg(21),
                      "YTD": last / ytd_base.iloc[0] - 1 if len(ytd_base) else np.nan, "52-week high": yr.max(), "52-week low": yr.min()},
                     index=close.columns)
    t["From 52w high"] = last / t["52-week high"] - 1
    return t


def style_latest(t):
    def col(v):
        return "color:#22c55e" if v > 0 else ("color:#ef4444" if v < 0 else "")
    return (t.style.format({"Last close": "₹{:,.2f}", "1 day": "{:+.2%}", "1 month": "{:+.2%}", "YTD": "{:+.2%}",
                            "52-week high": "₹{:,.2f}", "52-week low": "₹{:,.2f}", "From 52w high": "{:+.1%}"})
            .map(col, subset=["1 day", "1 month", "YTD"]))


def _opt(mu, cov, rf, cap):
    n = len(mu)
    w0 = np.repeat(1 / n, n)
    b, c = [(0, cap)] * n, [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    mv = minimize(lambda w: w @ cov @ w, w0, bounds=b, constraints=c, method="SLSQP").x
    ms = minimize(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), w0, bounds=b, constraints=c, method="SLSQP").x
    front = []
    lo = float(np.clip(mv, 0, 1) @ mu)
    for t in np.linspace(lo, mu.max(), 30):
        r = minimize(lambda w: w @ cov @ w, w0, bounds=b, constraints=c + [{"type": "eq", "fun": lambda w, t=t: w @ mu - t}], method="SLSQP")
        if r.success:
            front.append((np.sqrt(r.x @ cov @ r.x), t))
    return w0, np.clip(mv, 0, 1), np.clip(ms, 0, 1), np.array(front)


def render_portfolio():
    st.markdown("Pick any mix of banks and other listed companies. Prices are downloaded from **Yahoo Finance** (adjusted for splits, "
                "bonuses and dividends) and refreshed automatically every day; analytics recompute instantly.")
    tickers = stock_picker("pf")
    c = st.columns(5)
    start = c[0].date_input("From", pd.Timestamp("2021-01-01"), min_value=pd.Timestamp("2010-01-01"), key="pf_start")
    freq = c[1].radio("Returns", ["Daily", "Monthly"], horizontal=True, key="pf_freq")
    bench_name = c[2].selectbox("Benchmark", list(live.INDICES), key="pf_bench")
    rf = c[3].number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f", key="pf_rf")
    cap = c[4].slider("Max weight", 0.1, 1.0, 0.4, 0.05, key="pf_cap")
    if len(tickers) < 2:
        st.warning("Select at least two stocks.")
        return
    with st.spinner("Downloading prices from Yahoo Finance..."):
        close, vol, msg, when = live.fetch(tuple(tickers + [live.INDICES[bench_name]]), str(start))
    if msg:
        st.warning(msg)
    bt = live.INDICES[bench_name]
    bench = close[bt].dropna() if bt in close.columns else None
    close = live.clean(close.drop(columns=[bt], errors="ignore"), min_obs=60)
    if close.shape[1] < 2:
        st.error("Fewer than two stocks have enough price history from Yahoo Finance. Yahoo may be unreachable from this server "
                 "right now; try again later, or use the course portfolio (switch above).")
        return
    b1, b2 = st.columns([4, 1])
    b1.caption(f"Prices up to **{close.index[-1]:%d %b %Y}** · fetched {when:%d %b %Y %H:%M} UTC · cached for up to 6 hours, so they "
               "update automatically each trading day.")
    if b2.button("🔄 Refresh prices", key="pf_refresh", width="stretch"):
        live.refresh(); st.rerun()
    names = {c_: live.label(c_) for c_ in close.columns}
    st.subheader("Latest prices")
    lt = latest_table(close)
    st.dataframe(style_latest(lt), width="stretch")
    k = 12 if freq == "Monthly" else 252
    px_ = close.resample("ME").last() if freq == "Monthly" else close
    R = px_.pct_change().dropna()
    R.columns = [names[c_] for c_ in R.columns]
    mu, cov = R.mean().values * k, R.cov().values * k
    rb = (bench.resample("ME").last() if freq == "Monthly" else bench).pct_change().reindex(R.index).dropna() if bench is not None else None
    t1, t2, t3 = st.tabs(["Risk & return", "Optimisation", f"Portfolio vs {bench_name}"])
    with t1:
        summ = pd.DataFrame({"Annual return": R.mean() * k, "Annual volatility": R.std() * np.sqrt(k)})
        summ["Sharpe"] = (summ["Annual return"] - rf) / summ["Annual volatility"]
        summ["Max drawdown"] = [float(drawdown_series(R[c_]).min()) for c_ in R.columns]
        if rb is not None and len(rb) > 20:
            summ[f"Beta vs {bench_name}"] = [np.cov(R[c_].loc[rb.index], rb)[0, 1] / rb.var() for c_ in R.columns]
        st.dataframe(summ.style.format({"Annual return": "{:.1%}", "Annual volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                        "Max drawdown": "{:.1%}", f"Beta vs {bench_name}": "{:.2f}"}), width="stretch")
        cum = (1 + R).cumprod() * 100
        cmap = colors_for(list(cum.columns))
        fig = go.Figure()
        for c_ in cum.columns:
            fig.add_scatter(x=cum.index, y=cum[c_], name=c_, line=dict(color=cmap[c_], width=1.8))
        if rb is not None and len(rb):
            bc = (1 + rb).cumprod() * 100
            fig.add_scatter(x=bc.index, y=bc, name=bench_name, line=dict(color="#f1f5f9", width=3, dash="dot"))
        fig.update_layout(title="Growth of ₹100", hovermode="x unified", yaxis_title="Value")
        endv = cum.iloc[-1].sort_values(ascending=False)
        chart(fig, [f"Best: **{endv.index[0]}** (₹100 → ₹{endv.iloc[0]:,.0f}); weakest: **{endv.index[-1]}** (₹{endv.iloc[-1]:,.0f}).",
                    (f"{int((endv > (1 + rb).prod() * 100).sum())} of {len(endv)} stocks beat the {bench_name} index over the period."
                     if rb is not None and len(rb) else "")])
        bs = summ["Sharpe"].idxmax()
        corr = R.corr()
        off = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
        chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                        title=f"Correlation of {freq.lower()} returns").update_layout(height=max(420, 40 * len(corr) + 160)),
              [f"Average pairwise correlation {off.mean():.2f}; highest {off.idxmax()[0]} & {off.idxmax()[1]} ({off.max():.2f}); lowest "
               f"{off.idxmin()[0]} & {off.idxmin()[1]} ({off.min():.2f}).",
               f"Best risk-adjusted stock: {bs} (Sharpe {summ.loc[bs, 'Sharpe']:.2f}). Mixing low-correlation names lowers portfolio risk."])
    with t2:
        cap_ = max(cap, 1 / len(mu))
        ew, mv, ms, front = _opt(mu, cov, rf, cap_)
        ports = {"Equal weight": ew, "Min variance": mv, "Max Sharpe": ms}
        st_ = pd.DataFrame({k_: {"Return": w @ mu, "Volatility": np.sqrt(w @ cov @ w),
                                 "Sharpe": (w @ mu - rf) / np.sqrt(w @ cov @ w)} for k_, w in ports.items()}).T
        rng = np.random.default_rng(7)
        rw = rng.dirichlet(np.ones(len(mu)), 3000)
        rw = rw[(rw <= cap_ + 1e-9).all(axis=1)]
        fig = go.Figure()
        if len(rw):
            rr, rs = rw @ mu, np.sqrt(np.einsum("ij,jk,ik->i", rw, cov, rw))
            fig.add_scatter(x=rs, y=rr, mode="markers", name="Random portfolios", opacity=0.5,
                            marker=dict(size=4, color=(rr - rf) / rs, colorscale="Viridis", showscale=True, colorbar=dict(title="Sharpe")))
        if len(front):
            fig.add_scatter(x=front[:, 0], y=front[:, 1], mode="lines", name="Efficient frontier", line=dict(color="#e5484d", width=3))
        for (k_, w), sym in zip(ports.items(), ["square", "diamond", "star"]):
            fig.add_scatter(x=[st_.loc[k_, "Volatility"]], y=[st_.loc[k_, "Return"]], mode="markers", name=k_,
                            marker=dict(size=16, symbol=sym, line=dict(color="#f1f5f9", width=1)))
        fig.add_scatter(x=np.sqrt(np.diag(cov)), y=mu, mode="markers+text", text=list(R.columns), textposition="top center",
                        name="Single stocks", marker=dict(size=7, color=GREY))
        fig.update_layout(title=f"Risk vs return (annualised, {freq.lower()} returns, weight cap {cap_:.0%})", xaxis_title="Volatility",
                          yaxis_title="Return", xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=600)
        chart(fig, [f"Max Sharpe: return {st_.loc['Max Sharpe', 'Return']:.1%}, volatility {st_.loc['Max Sharpe', 'Volatility']:.1%}, "
                    f"Sharpe {st_.loc['Max Sharpe', 'Sharpe']:.2f} vs {st_.loc['Equal weight', 'Sharpe']:.2f} for equal weight.",
                    f"Min variance reaches {st_.loc['Min variance', 'Volatility']:.1%} volatility, below the least volatile single stock "
                    f"({np.sqrt(np.diag(cov)).min():.1%})" + (" — diversification at work." if st_.loc['Min variance', 'Volatility'] < np.sqrt(np.diag(cov)).min() else ".")])
        st.dataframe(st_.style.format({"Return": "{:.2%}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}"}), width="stretch")
        wdf = pd.DataFrame(ports, index=R.columns)
        fig = go.Figure()
        for k_, colr in zip(wdf.columns, [GREY, "#338ced", "#e5484d"]):
            fig.add_bar(x=wdf.index, y=wdf[k_], name=k_, marker_color=colr)
        fig.update_layout(barmode="group", title="Portfolio weights", yaxis_tickformat=".0%")
        top = wdf["Max Sharpe"].sort_values(ascending=False)
        chart(fig, ["Max Sharpe holds " + ", ".join(f"{i} {v:.0%}" for i, v in top[top > 0.005].items()) + ".",
                    "Weights use historical means, which are noisy; the weight cap limits concentration."])
        st.download_button("Download prices (CSV)", close.to_csv().encode(), "my_portfolio_prices.csv", "text/csv")
    with t3:
        if rb is None or len(rb) < 20:
            st.info(f"{bench_name} data is not available right now.")
            return
        rets = {k_: pd.Series(R.values @ w, index=R.index) for k_, w in ports.items()}
        rets[bench_name] = rb
        eq = pd.DataFrame({k_: (1 + v.reindex(rb.index).fillna(0)).cumprod() for k_, v in rets.items()})
        fig = go.Figure()
        for k_, colr in zip(eq.columns, [GREY, "#338ced", "#e5484d", "#f1f5f9"]):
            fig.add_scatter(x=eq.index, y=eq[k_], name=k_, line=dict(color=colr, width=3 if k_ == bench_name else 2))
        fig.update_layout(title=f"Portfolios vs {bench_name} (weights fixed, rebalanced each period)", hovermode="x unified",
                          yaxis_title="Growth of ₹1")
        mt = metrics_table({k_: v for k_, v in rets.items()}, rf, bench=rb) if freq == "Daily" else None
        chart(fig, [f"Equal weight ended at ₹{eq['Equal weight'].iloc[-1]:.2f} vs ₹{eq[bench_name].iloc[-1]:.2f} for {bench_name}.",
                    "Min-variance and max-Sharpe weights are estimated on the same period they are shown on (in-sample), so they look "
                    "better than they would in real time; equal weight has no look-ahead."])
        if mt is not None:
            st.dataframe(style_metrics(mt[["CAGR", "Volatility", "Sharpe", "Sortino", "Max drawdown", "Beta", "Jensen alpha",
                                           "Information ratio", "Up capture", "Down capture"]]), width="stretch")
        else:
            insight(["Switch to daily returns for the full benchmark metric table (beta, alpha, information ratio, capture ratios)."])


STRATS = ["MA crossover", "RSI (30/70)", "MACD", "MA + RSI", "MA + Volume"]


def _monitor_table(px_, vol_, short_ma, long_ma, signals, rsi, macd, picks):
    rows, alerts = [], []
    for b in px_.columns:
        p, v = px_[b].dropna(), vol_[b].reindex(px_[b].dropna().index).fillna(0)
        if len(p) < max(long_ma, 35) + 2:
            continue
        sg = signals(p, v, short_ma, long_ma)
        r_, (ml, ms) = rsi(p), macd(p)
        ma_l = p.rolling(long_ma).mean()
        row = {"Stock": b, "Date": p.index[-1].date(), "Last price": p.iloc[-1], "1 day": p.iloc[-1] / p.iloc[-2] - 1,
               f"vs MA{long_ma}": p.iloc[-1] / ma_l.iloc[-1] - 1, "RSI(14)": r_.iloc[-1],
               "MACD": "▲ above signal" if ml.iloc[-1] > ms.iloc[-1] else "▼ below signal"}
        for nm in STRATS:
            pos = sg[nm]
            now, before = pos.iloc[-1], pos.iloc[-2]
            if now > before:
                act = "🟢 BUY"
            elif now < before:
                act = "🔴 SELL"
            else:
                act = "LONG" if now == 1 else "CASH"
            row[nm] = act
            if act in ("🟢 BUY", "🔴 SELL"):
                alerts.append((b, nm, act))
        row["Rule chosen on train"] = picks.get(b, "-")
        rows.append(row)
    return pd.DataFrame(rows).set_index("Stock") if rows else pd.DataFrame(), alerts


def render_monitor(U_px, U_vol, U_tick, short_ma, long_ma, signals, rsi, macd, sel_tbl):
    st.markdown("Latest price, trend and momentum for every selected stock, with each strategy's **signal on the latest bar**. "
                "🟢 BUY / 🔴 SELL means the rule changed its position on the last close (executed at the next session); "
                "LONG / CASH means no change.")
    c = st.columns([2, 2, 3])
    use_live = c[0].toggle("Use live Yahoo prices", True, key="mon_live",
                           help="Off = use the price data already loaded for this page.")
    auto = c[1].toggle("Auto-refresh every 15 min", False, key="mon_auto")
    picks = sel_tbl["Best on train"].to_dict() if "Best on train" in sel_tbl.columns else {}

    @st.fragment(run_every=900 if auto else None)
    def panel():
        px_, vol_, src = U_px, U_vol, "loaded page data"
        tick = {k: v for k, v in U_tick.items() if v}
        if use_live and tick:
            cl, vl, msg, when = live.fetch_monitor(tuple(tick.values()))
            inv = {v: k for k, v in tick.items()}
            if len(cl) and cl.shape[1]:
                px_ = cl.rename(columns=inv).ffill()
                vol_ = vl.rename(columns=inv).reindex(px_.index).ffill().fillna(0)
                src = f"Yahoo Finance, fetched {when:%d %b %Y %H:%M} UTC"
            else:
                st.warning("Live prices unavailable right now; using the loaded data. " + (msg or ""))
        tbl, alerts = _monitor_table(px_, vol_, short_ma, long_ma, signals, rsi, macd, picks)
        if tbl.empty:
            st.info("Not enough history to compute signals.")
            return
        k = st.columns(3)
        k[0].metric("Stocks monitored", len(tbl))
        k[1].metric("New BUY signals", sum(a[2] == "🟢 BUY" for a in alerts))
        k[2].metric("New SELL signals", sum(a[2] == "🔴 SELL" for a in alerts))

        def colr(v):
            if isinstance(v, str):
                return ("background-color:rgba(34,197,94,.28)" if "BUY" in v else "background-color:rgba(239,68,68,.28)" if "SELL" in v
                        else "color:#22c55e" if v == "LONG" else "color:#94a3b8" if v == "CASH" else "")
            return ""
        st.dataframe(tbl.style.format({"Last price": "₹{:,.2f}", "1 day": "{:+.2%}", f"vs MA{long_ma}": "{:+.1%}", "RSI(14)": "{:.0f}"})
                     .map(colr, subset=STRATS).map(lambda v: "color:#22c55e" if v > 0 else "color:#ef4444", subset=["1 day"]),
                     width="stretch")
        st.caption(f"Source: {src}. Signals use MA{short_ma}/MA{long_ma} (sidebar), RSI 30/70 and MACD 12/26/9.")
        if alerts:
            insight([f"**{a[2]}** — {a[0]} ({a[1]})" for a in alerts], title="Signal alerts on the latest bar", kind="warn")
        else:
            insight(["No strategy changed position on the latest bar. Current positions are shown as LONG / CASH."],
                    title="Signal alerts on the latest bar")
        ob = tbl[tbl["RSI(14)"] > 70].index.tolist()
        os_ = tbl[tbl["RSI(14)"] < 30].index.tolist()
        up = tbl[tbl[f"vs MA{long_ma}"] > 0].index.tolist()
        insight([f"Above their {long_ma}-day average (up-trend): {', '.join(up) if up else 'none'}.",
                 f"Overbought (RSI > 70): {', '.join(ob) if ob else 'none'}; oversold (RSI < 30): {', '.join(os_) if os_ else 'none'}.",
                 "Signals are rules, not recommendations; the strategy-selection tab shows how each rule performed out of sample."],
                title="Market read-out")
    panel()
