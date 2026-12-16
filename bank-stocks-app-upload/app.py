"""
Banking Stocks Reliability in Trading Application of Analytics
Financial Analytics project - Group 3 (SBM-NMIMS)

Streamlit dashboard. Prices/volumes come from the NSE daily file (data/prices_daily.csv, data/volume_daily.csv).
As-Is, portfolio, events, algo-trading, econometric (ADF / ARDL) and goal-programming pages are computed LIVE from
those prices and the annual bank file. Lag-model and scorecard pages show results exported from the Colab notebooks;
the machine-learning and ROA/ROE/NIM pages re-estimate the models live from the Part A annual data.
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.optimize import minimize

from fa_lib import eventstudy as es
from fa_lib import live, views_allbanks, views_custom, views_econ, views_gp, views_ml, views_profit
from fa_lib.metrics import drawdown_series, metrics_table, style_metrics
from fa_lib.ui import (BANK_COLORS, CSS, GREY, add_events, chart, colors_for, event_legend, insight, page_header,
                       setup_theme)

st.set_page_config(page_title="Bank Stocks Analytics", page_icon="📈", layout="wide")
setup_theme()


def apply_style():
    """Dark navy theme with a crimson accent (NMIMS colours). Works with .streamlit/config.toml, and also on its own."""
    st.markdown(
        """<style>
        .stApp { background: radial-gradient(1200px 600px at 85% -10%, rgba(229,72,77,.10), transparent 60%),
                             linear-gradient(160deg, #0b1220 0%, #0d1628 55%, #0f1424 100%); color:#e5e7eb; }
        [data-testid="stSidebar"] { background: #0a111e; border-right: 1px solid rgba(148,163,184,.12); }
        [data-testid="stSidebar"] * { color: #cbd5e1; }
        [data-testid="stHeader"] { background: rgba(11,18,32,.6); }
        [data-testid="stMetric"] { background: linear-gradient(160deg,#16223a 0%,#111b2e 100%); padding: 14px 18px; border-radius: 14px;
                                   border: 1px solid rgba(148,163,184,.14); }
        [data-testid="stMetricLabel"] p { color:#94a3b8 !important; letter-spacing:.02em; }
        [data-testid="stMetricValue"] { color:#f8fafc; }
        h1 { color:#f8fafc !important; border-bottom: 2px solid #e5484d; padding-bottom: .4rem; font-weight:800 !important; }
        h2, h3 { color:#f1f5f9 !important; }
        [data-baseweb="tab-list"] button[aria-selected="true"] p { color:#e5484d !important; font-weight:700; }
        [data-testid="stVerticalBlockBorderWrapper"] { border-color: rgba(148,163,184,.16) !important; }
        div[data-testid="stExpander"] details { background:#0f1a2d; border-color: rgba(148,163,184,.16); }
        .stButton button[kind="primary"] { background:#e5484d; border:1px solid #e5484d; color:white; font-weight:600; }
        .stButton button[kind="primary"]:hover { background:#c93a40; border-color:#c93a40; }
        .stButton button[kind="secondary"] { background:#111b2e; border:1px solid rgba(148,163,184,.25); color:#e5e7eb; }
        </style>""",
        unsafe_allow_html=True,
    )
    st.markdown(CSS, unsafe_allow_html=True)


apply_style()

DATA = Path(__file__).parent / "data"
TD = 252  # trading days per year


# ----------------------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------------------
@st.cache_data
def load_prices(full):
    """full=False: project period (Jan 2021 onward). full=True: all history where every bank has a price."""
    if not full:
        return pd.read_csv(DATA / "prices_daily.csv", index_col=0, parse_dates=True)
    d = pd.read_csv(DATA / "prices_full.csv", index_col=0, parse_dates=True)
    return d.ffill(limit=3).dropna(how="any")


@st.cache_data
def load_volume(full):
    if not full:
        return pd.read_csv(DATA / "volume_daily.csv", index_col=0, parse_dates=True)
    d = pd.read_csv(DATA / "volume_full.csv", index_col=0, parse_dates=True)
    return d.reindex(load_prices(True).index).ffill(limit=3)


@st.cache_data
def load_csv(name, **kw):
    return pd.read_csv(DATA / name, **kw)


@st.cache_data
def load_events():
    """Verified event list (data/events.csv): announcement date, first Indian trading-day reaction date, category, source."""
    e = pd.read_csv(DATA / "events.csv", parse_dates=["Announced", "Reaction date"])
    return e.sort_values("Reaction date").reset_index(drop=True)


@st.cache_resource
def img_b64(rel):
    import base64
    p = Path(__file__).parent / rel
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


# College logo: put a file named logo.png (or logo.jpg) next to app.py in the repository. Skipped if absent.
for _n in ("logo.png", "logo.jpg", "logo.jpeg", "logo.webp"):
    if (Path(__file__).parent / _n).exists():
        st.sidebar.image(str(Path(__file__).parent / _n), width=190)
        break
st.sidebar.title("📈 Bank Stocks Analytics")
HIST = st.sidebar.radio("Price data", ["Project period (Jan 2021 onward)", "Full history (Jul 2017 onward)",
                                       "Live: Yahoo Finance (updated daily)"],
                        help="Project period = the NSE file used in the report (Jan 2021 onward). Full history starts when AU "
                             "Small Finance Bank was listed. Live downloads the latest daily prices from Yahoo Finance "
                             "(refreshed automatically, at most every 6 hours) and falls back to the project file if Yahoo is unavailable.")
FULL = HIST.startswith("Full")
LIVE = HIST.startswith("Live")
px_all = load_prices(FULL)
vol_all = load_volume(FULL)
DATA_NOTE = f"NSE project file, {px_all.index[0]:%d %b %Y} – {px_all.index[-1]:%d %b %Y}"
if LIVE:
    with st.spinner("Fetching the latest prices from Yahoo Finance..."):
        _lc, _lv, _msg, _when = live.fetch_banks("2021-01-01")
    _lc = live.clean(_lc) if len(_lc) else _lc
    if len(_lc.columns) == 6 and len(_lc) > 300:
        px_all, vol_all = _lc, _lv.reindex(_lc.index).ffill().fillna(0)
        DATA_NOTE = (f"Yahoo Finance (split/bonus/dividend-adjusted), {px_all.index[0]:%d %b %Y} – {px_all.index[-1]:%d %b %Y}; "
                     f"fetched {_when.astimezone(dt.timezone(dt.timedelta(hours=5, minutes=30))):%d %b %Y %H:%M} IST")
        if st.sidebar.button("🔄 Refresh prices now", width="stretch"):
            live.refresh()
            st.rerun()
    else:
        st.sidebar.warning("Live prices unavailable; showing the project file. " + (_msg or ""))
        LIVE = False
st.sidebar.caption(f"📅 {DATA_NOTE}")
BANKS = list(px_all.columns)
EVENTS = load_events()

# ----------------------------------------------------------------------------------------------
# Helper functions (same logic as the Colab notebook)
# ----------------------------------------------------------------------------------------------
def load_dlm():
    """Lag-model results for the selected price history. Returns (dlm, koyck, lag_table, matches_selected_period)."""
    tag = "full" if FULL else "project"
    if (DATA / f"dlm_results_{tag}.csv").exists():
        dlm = load_csv(f"dlm_results_{tag}.csv", index_col=0)
        kk = load_csv(f"koyck_results_{tag}.csv", index_col=0)
        lags = load_csv(f"dlm_lags_{tag}.csv") if (DATA / f"dlm_lags_{tag}.csv").exists() else None
        return dlm, kk, lags, True
    if (DATA / "dlm_results_project.csv").exists():      # fall back to the Jan 2021 results
        dlm = load_csv("dlm_results_project.csv", index_col=0)
        kk = load_csv("koyck_results_project.csv", index_col=0)
        lags = load_csv("dlm_lags_project.csv") if (DATA / "dlm_lags_project.csv").exists() else None
    else:
        dlm, kk, lags = load_csv("dlm_results.csv", index_col=0), load_csv("koyck_results.csv", index_col=0), None
    return dlm, kk, lags, not FULL


def returns(prices, method):
    """LN = ln(Pt/Pt-1); Avg = simple return Pt/Pt-1 - 1."""
    return np.log(prices / prices.shift(1)).dropna() if method == "LN" else prices.pct_change().dropna()


def max_drawdown(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def port_stats(w, mu, cov, rf):
    r = float(w @ mu)
    v = float(np.sqrt(w @ cov @ w))
    return r, v, (r - rf) / v


def optimise(mu, cov, rf, cap):
    n = len(mu)
    w0 = np.repeat(1 / n, n)
    bnds = [(0, cap)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    minvar = minimize(lambda w: w @ cov @ w, w0, bounds=bnds, constraints=cons, method="SLSQP").x
    maxsh = minimize(lambda w: -port_stats(w, mu, cov, rf)[2], w0, bounds=bnds, constraints=cons, method="SLSQP").x
    front = []
    for t in np.linspace(mu.min(), mu.max(), 30):
        c2 = cons + [{"type": "eq", "fun": lambda w, t=t: w @ mu - t}]
        res = minimize(lambda w: w @ cov @ w, w0, bounds=bnds, constraints=c2, method="SLSQP")
        if res.success:
            front.append((np.sqrt(res.x @ cov @ res.x), t))
    return w0, np.clip(minvar, 0, 1), np.clip(maxsh, 0, 1), np.array(front)


def var_cvar(w, daily, level=0.05):
    p = daily.values @ w
    q = np.quantile(p, level)
    return -q, -p[p <= q].mean()


def rsi(s, n=14):
    d = s.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    ru = up.ewm(alpha=1 / n, adjust=False).mean()
    rd = dn.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ru / rd)


def macd(s, f=12, sl=26, sg=9):
    line = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return line, line.ewm(span=sg, adjust=False).mean()


def rsi_position(r, lo=30, hi=70):
    pos, state = np.zeros(len(r)), 0
    for i, v in enumerate(r.values):
        if not np.isnan(v):
            if state == 0 and v < lo:
                state = 1
            elif state == 1 and v > hi:
                state = 0
        pos[i] = state
    return pd.Series(pos, index=r.index)


def signals(p, v, short_ma, long_ma):
    """Long-only positions (1 = invested, 0 = cash) for each strategy."""
    sma_s, sma_l = p.rolling(short_ma).mean(), p.rolling(long_ma).mean()
    r = rsi(p)
    line, sig = macd(p)
    trend = (sma_s > sma_l).astype(float).where(sma_l.notna(), 0.0)
    vol_up = (v.rolling(5).mean() > v.rolling(20).mean()).astype(float)  # rising participation
    return {
        "MA crossover": trend,
        "RSI (30/70)": rsi_position(r),
        "MACD": (line > sig).astype(float),
        "MA + RSI": (trend.astype(bool) & (r < 70)).astype(float),
        "MA + Volume": (trend.astype(bool) & vol_up.astype(bool)).astype(float),
        "Buy & hold": pd.Series(1.0, index=p.index),
    }


def perf(r, rf):
    r = r.dropna()
    if len(r) < 30:
        return dict(CAGR=np.nan, Vol=np.nan, Sharpe=np.nan, MaxDD=np.nan)
    cagr = (1 + r).prod() ** (TD / len(r)) - 1
    vol = r.std() * np.sqrt(TD)
    return dict(CAGR=cagr, Vol=vol, Sharpe=(cagr - rf) / vol if vol > 0 else np.nan, MaxDD=max_drawdown(r))


def trade_stats(pos, net):
    on = pos == 1
    if on.sum() == 0:
        return 0, np.nan
    run = (pos.diff().fillna(pos.iloc[0]) != 0).cumsum()
    tr = net[on].groupby(run[on]).apply(lambda x: (1 + x).prod() - 1)
    return len(tr), float((tr > 0).mean())


@st.cache_data(ttl=6 * 3600)
def backtest(short_ma, long_ma, cost, train_end, rf, full, prices=None, volume=None):
    """Back-test every strategy on every stock. Next-day execution, cost on each position change.
    prices / volume default to the six banks of the selected data source."""
    prices = px_all if prices is None else prices
    volume = vol_all if volume is None else volume
    r_all = prices.pct_change().dropna()
    rows, curves = [], {}
    for b in prices.columns:
        sig = signals(prices[b], volume[b], short_ma, long_ma)
        r = r_all[b]
        for name, pos in sig.items():
            pos_s = pos.shift(1).reindex(r.index).fillna(0)
            c = COST_ZERO if name == "Buy & hold" else cost * pos_s.diff().abs().fillna(pos_s.abs())
            net = pos_s * r - c
            curves[(b, name)] = net
            for per, mask in [("Train", net.index <= train_end), ("Test", net.index > train_end)]:
                m = perf(net[mask], rf)
                n_tr, win = trade_stats(pos_s[mask], net[mask])
                rows.append({"Bank": b, "Strategy": name, "Period": per, **m, "Trades": n_tr, "Win rate": win})
    return pd.DataFrame(rows), pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in curves.items()})


COST_ZERO = 0.0


def bank_line(df, title, yfmt=None, ytitle=None, height=None):
    """Line chart with each bank in its fixed colour."""
    fig = go.Figure()
    cmap = colors_for(list(df.columns))
    for c in df.columns:
        fig.add_scatter(x=df.index, y=df[c], name=c, line=dict(color=cmap[c], width=1.8))
    fig.update_layout(title=title, hovermode="x unified")
    if yfmt:
        fig.update_layout(yaxis_tickformat=yfmt)
    if ytitle:
        fig.update_layout(yaxis_title=ytitle)
    if height:
        fig.update_layout(height=height)
    return fig


def fmt_list(s, f="{:.1%}"):
    return ", ".join(f"{k} ({f.format(v)})" for k, v in s.items())


# ----------------------------------------------------------------------------------------------
# Sidebar navigation (the cover page buttons set the same key)
# ----------------------------------------------------------------------------------------------
# Sidebar shows only: Home, the six modules in order (1 to 6) and the Scorecard. The other pages are still reachable from the
# "More pages" buttons on Home; while one of them is open it appears in the sidebar just under its parent module.
HOME = "🏠 Home"
MAIN = ["Bank selection (pick a bank)", "Portfolio optimisation", "Econometric analysis (ADF & ARDL)",
        "Machine learning & fundamentals", "Goal programming", "Algorithmic trading"]
SCORECARD = "Scorecard & recommendation"
EXTRA = {  # page -> module (or Home) it is shown under
    "Overview & data": HOME,
    "All class banks (14): peer comparison": "Bank selection (pick a bank)",
    "As-Is market view": "Portfolio optimisation",
    "Portfolio analytics (stocks)": "Portfolio optimisation",
    "Economic events": "Econometric analysis (ADF & ARDL)",
    "Lag model (short vs long run)": "Econometric analysis (ADF & ARDL)",
    "Profitability drivers (ROA / ROE / NIM)": "Econometric analysis (ADF & ARDL)",
}
PAGES = [HOME] + MAIN + [SCORECARD] + list(EXTRA)          # every page the app can show
_LABEL = {HOME: HOME, SCORECARD: SCORECARD}
_LABEL.update({p_: f"{i}. {p_}" for i, p_ in enumerate(MAIN, 1)})
_LABEL.update({p_: f"↳ {p_}" for p_ in EXTRA})


def _sidebar_pages(cur):
    opts = [HOME] + MAIN + [SCORECARD]
    if cur in EXTRA:
        opts.insert(opts.index(EXTRA[cur]) + 1, cur)
    return opts


if st.session_state.get("nav") not in PAGES:
    st.session_state["nav"] = PAGES[0]


def go_to(p):
    st.session_state["nav"] = p


page = st.sidebar.radio("Go to", _sidebar_pages(st.session_state["nav"]), key="nav", format_func=lambda p_: _LABEL[p_])
st.sidebar.markdown("---")
st.sidebar.caption("Financial Analytics | SBM-NMIMS | Group 3")
st.sidebar.markdown("**Group members**  \nHarshita Jain  \nHimesh Singhi  \nPreyansh Parashar")

# These pages use their own data, so the price-history toggle does not change them.
_NOTE = {
    "Machine learning & fundamentals": "This page uses annual (financial-year) bank data, which does not depend on the daily price "
                                       "history. The price-history toggle does not change it.",
    "Profitability drivers (ROA / ROE / NIM)": "This page uses annual (financial-year) bank data; the price-history toggle does not change it.",
    "All class banks (14): peer comparison": "This page uses annual data for the 14 class banks; the price-data toggle does not change it.",
    "Portfolio analytics (stocks)": "This page uses its own data (your selected stocks from Yahoo Finance, or the course file of "
                                    "10 large-cap stocks); the price-data toggle does not change it.",
}
if FULL and page in _NOTE:
    st.info(_NOTE[page])

CTX = {"px_all": px_all, "vol_all": vol_all, "BANKS": BANKS, "FULL": FULL, "load_csv": load_csv, "EVENTS": EVENTS}


# ==============================================================================================
# 0. Home / cover page
# ==============================================================================================
if page == "🏠 Home":
    r_d = px_all.pct_change().dropna()
    ew = r_d.mean(axis=1)
    logo_b64, day_b64, night_b64 = img_b64("logo.png"), img_b64("assets/campus_day.jpg"), img_b64("assets/campus_night.jpg")
    st.markdown(f"""
    <style>
    .h-top {{ display:flex; justify-content:space-between; align-items:center; gap:24px; flex-wrap:wrap; padding:6px 0 22px 0;
              border-bottom:1px solid rgba(229,72,77,.45); margin-bottom:34px; }}
    .h-logo {{ background:#fff; border-radius:16px; padding:14px 20px; box-shadow:0 10px 30px rgba(0,0,0,.35); }}
    .h-logo img {{ height:74px; display:block; }}
    .h-uni {{ text-align:right; }}
    .h-uni .a {{ color:#cbd5e1; font-size:.78rem; letter-spacing:.32em; font-weight:700; }}
    .h-uni .b {{ color:#f8fafc; font-size:2.0rem; font-weight:800; letter-spacing:.04em; line-height:1.25; }}
    .h-uni .c {{ color:#e5484d; font-size:.86rem; letter-spacing:.34em; font-weight:700; margin-top:6px; }}
    .h-uni .d {{ color:#94a3b8; font-size:.78rem; letter-spacing:.2em; margin-top:8px; }}
    .h-hero {{ display:flex; gap:40px; align-items:center; flex-wrap:wrap; }}
    .h-card {{ flex:1 1 480px; border-radius:26px; padding:40px 44px; border:1px solid rgba(148,163,184,.16);
               background:linear-gradient(160deg,#16223a 0%,#0f1a2d 100%); box-shadow:0 20px 50px rgba(0,0,0,.35); }}
    .h-card h1 {{ border:none !important; font-size:4.0rem !important; line-height:1.02; margin:.6rem 0 .2rem 0; letter-spacing:.01em; }}
    .h-card h1 .dot {{ color:#e5484d; }}
    .h-card .proj {{ color:#f1f5f9; font-size:1.5rem; font-weight:700; letter-spacing:.05em; margin-top:.6rem; }}
    .h-card .tag {{ color:#cbd5e1; font-size:1.02rem; margin:.9rem 0 .4rem 0; }}
    .h-card .desc {{ color:#94a3b8; font-size:.98rem; line-height:1.75; }}
    .h-photo {{ flex:1 1 380px; text-align:center; }}
    .h-photo img {{ width:100%; height:460px; object-fit:cover; object-position:50% 60%; border-radius:18px; box-shadow:0 20px 50px rgba(0,0,0,.45); border:1px solid rgba(148,163,184,.18); }}
    .h-cap {{ color:#94a3b8; font-size:.74rem; letter-spacing:.26em; margin-top:14px; }}
    .h-sec {{ margin:46px 0 6px 0; }}
    .h-sec h2 {{ font-size:2.0rem !important; font-weight:800 !important; margin:.3rem 0 .1rem 0; }}
    .h-sec p {{ color:#94a3b8; }}
    .h-team {{ display:flex; gap:30px; flex-wrap:wrap; align-items:stretch; margin-top:10px; }}
    .h-team .box {{ flex:1 1 420px; border-radius:24px; padding:30px 32px; border:1px solid rgba(148,163,184,.16);
                    background:linear-gradient(160deg,#16223a 0%,#0f1a2d 100%); }}
    .h-team h3 {{ font-size:1.9rem !important; font-weight:800 !important; margin:.4rem 0 .1rem 0; }}
    .h-mem {{ display:flex; align-items:center; gap:16px; background:#1a2640; border:1px solid rgba(148,163,184,.12);
              border-radius:14px; padding:14px 18px; margin-top:12px; color:#f8fafc; font-weight:700; font-size:1.05rem; }}
    .h-num {{ background:#e5484d; color:#fff; border-radius:999px; width:36px; height:36px; display:flex; align-items:center;
              justify-content:center; font-size:.8rem; font-weight:800; }}
    .h-night {{ flex:1 1 420px; border-radius:24px; overflow:hidden; position:relative; min-height:380px;
                background:url('data:image/jpeg;base64,{night_b64}') center/cover; border:1px solid rgba(148,163,184,.16); }}
    .h-night .ov {{ position:absolute; inset:0; background:linear-gradient(180deg,rgba(11,18,32,.45) 0%,rgba(11,18,32,.80) 45%,rgba(11,18,32,.96) 100%);
                    display:flex; flex-direction:column; justify-content:flex-end; align-items:center; text-align:center; padding:30px; }}
    .h-night h3 {{ font-size:2.1rem !important; }}
    .h-night .red {{ color:#e5484d; }}
    .h-night .l {{ color:#cbd5e1; font-size:.92rem; letter-spacing:.04em; line-height:1.9; }}
    .h-bar {{ width:90px; height:3px; background:#e5484d; border-radius:3px; margin:14px auto; }}
    .h-foot {{ border-top:1px solid rgba(148,163,184,.16); margin-top:40px; padding-top:18px; }}
    .h-foot b {{ color:#f8fafc; letter-spacing:.24em; font-size:.82rem; }}
    .h-foot p {{ color:#64748b; font-size:.76rem; letter-spacing:.06em; }}
    </style>
    <div class='h-top'>
      <div class='h-logo'><img src='data:image/png;base64,{logo_b64}' alt='NMIMS logo'></div>
      <div class='h-uni'><div class='a'>SVKM'S NMIMS</div><div class='b'>DEEMED-TO-BE UNIVERSITY</div>
        <div class='c'>INDORE CAMPUS</div><div class='d'>SCHOOL OF BUSINESS MANAGEMENT</div></div>
    </div>
    <div class='h-hero'>
      <div class='h-card'>
        <div class='fa-kicker'>Finance • Markets • Analytics</div>
        <h1>FINANCIAL<br>ANALYTICS<span class='dot'>.</span></h1>
        <div class='proj'>PROJECT</div>
        <div class='tag'>Banking Stocks Reliability in Trading — from financial data to analytical insights</div>
        <div class='desc'>An integrated analysis environment for six Indian banks: portfolio construction, econometrics, machine
        learning, goal programming and algorithmic trading on NSE daily prices and ten years of annual bank fundamentals.</div>
        <span class='fa-pill'>MBA • FINANCE &amp; ANALYTICS</span><span class='fa-pill'>{len(BANKS)} BANKS</span>
        <span class='fa-pill'>{px_all.index[0]:%b %Y} – {px_all.index[-1]:%b %Y}</span>
      </div>
      <div class='h-photo'><img src='data:image/jpeg;base64,{day_b64}' alt='NMIMS Indore campus'>
        <div class='h-cap'>SVKM'S NMIMS • INDORE CAMPUS</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='h-sec'><div class='fa-kicker'>Market snapshot</div></div>", unsafe_allow_html=True)
    last, prev = px_all.iloc[-1], px_all.iloc[-2]
    ticks = "".join(
        f"<div class='fa-tick'><b>{b}</b><span>₹{last[b]:,.2f} <small class='{'fa-up' if last[b] >= prev[b] else 'fa-dn'}'>"
        f"{'▲' if last[b] >= prev[b] else '▼'} {last[b] / prev[b] - 1:+.2%}</small></span></div>" for b in BANKS)
    st.markdown(f"<div class='fa-ticker'>{ticks}</div>", unsafe_allow_html=True)
    st.caption(f"Last close {px_all.index[-1]:%d %b %Y} · {DATA_NOTE}. Choose *Live: Yahoo Finance* in the sidebar for the latest prices.")
    k = st.columns(4)
    best = r_d.mean().idxmax()
    k[0].metric("Bank portfolio CAGR", f"{(1 + ew).prod() ** (TD / len(ew)) - 1:.1%}", help="Equal-weight portfolio of the six banks")
    k[1].metric("Bank portfolio volatility", f"{ew.std() * np.sqrt(TD):.1%}", help="Annualised, equal-weight portfolio")
    k[2].metric("Highest avg. return", f"{r_d[best].mean() * TD:.0%} p.a.", best, delta_color="off")
    k[3].metric("Market events annotated", len(EVENTS))

    st.markdown("<div class='h-sec'><div class='fa-kicker'>Project overview</div><h2>One Financial Analytics Ecosystem.</h2>"
                "<p>Six interconnected modules of financial analysis, research and decision support.</p></div>", unsafe_allow_html=True)
    MODULES = [
        ("Bank Selection", "Pick one bank: price with event annotations, risk, lag model, algo results, portfolio weight, "
                           "fundamentals and scorecard rank.", "Bank selection (pick a bank)"),
        ("Portfolio Analysis", "Equal-weight, minimum-variance and max-Sharpe portfolios, efficient frontier, VaR/CVaR, "
                               "out-of-sample check and benchmark metrics.", "Portfolio optimisation"),
        ("Econometric Analysis", "ADF and KPSS stationarity tests, ARDL bounds test for cointegration, short-run and long-run "
                                 "relationships.", "Econometric analysis (ADF & ARDL)"),
        ("Machine Learning", "Logistic regression vs decision tree vs random forest: ROC-AUC, precision-recall, sensitivity, "
                             "specificity and Youden's index.", "Machine learning & fundamentals"),
        ("Goal Programming", "Predictive GP forecasts next-year ROA; prescriptive GP allocates across banks to meet return, "
                             "risk, NPA, capital and profitability goals.", "Goal programming"),
        ("Algorithmic Trading", "Live price monitor, MA/RSI/MACD/volume signals with buy-sell markers, back-test and benchmark "
                                "comparison for the banks or your own stocks.", "Algorithmic trading"),
    ]
    for r0 in (0, 3):
        cols = st.columns(3)
        for j, (col, (name, desc, target)) in enumerate(zip(cols, MODULES[r0:r0 + 3])):
            with col:
                st.markdown(f"<div class='fa-card'><div class='fa-kicker'>Module {r0 + j + 1:02d}</div><h4>{name}</h4><p>{desc}</p></div>",
                            unsafe_allow_html=True)
                st.button(f"Open {name} →", key=f"home_{name}", on_click=go_to, args=(target,), width="stretch", type="primary")
        st.write("")
    st.markdown("<div class='fa-kicker' style='margin-top:10px'>More pages</div>", unsafe_allow_html=True)
    more = ["Overview & data", "As-Is market view", "Economic events", "Lag model (short vs long run)",
            "Profitability drivers (ROA / ROE / NIM)", "All class banks (14): peer comparison", "Portfolio analytics (stocks)",
            "Scorecard & recommendation"]
    cols = st.columns(len(more))
    for col, p_ in zip(cols, more):
        col.button(p_, key=f"more_{p_}", on_click=go_to, args=(p_,), width="stretch")

    fig = bank_line(px_all / px_all.iloc[0] * 100, "Six banks rebased to 100, with key market events", ytitle="Index (start = 100)")
    add_events(fig, EVENTS, px_all.index[0], px_all.index[-1])
    lastv = (px_all.iloc[-1] / px_all.iloc[0] * 100).sort_values(ascending=False)
    st.write("")
    chart(fig, [f"₹100 invested at the start grew to: {', '.join(f'{b} ₹{v:,.0f}' for b, v in lastv.items())}.",
                f"Hover the coloured E-tags for event names. The best bank ended {lastv.iloc[0] / lastv.iloc[-1]:.1f}× the worst, "
                "which is why bank selection matters."], title="At a glance")
    event_legend(fig)

    team = "".join(f"<div class='h-mem'><div class='h-num'>{i:02d}</div>{n}</div>"
                   for i, n in enumerate(["Harshita Jain", "Himesh Singhi", "Preyansh Parashar"], 1))
    st.markdown(f"""
    <div class='h-team'>
      <div class='box'><div class='fa-kicker'>Project contributors</div><h3>Project Team</h3>
        <div style='color:#94a3b8'>Prepared by</div>{team}</div>
      <div class='h-night'><div class='ov'><div class='fa-kicker'>Academic project</div>
        <h3>Turning Data Into <span class='red'>Decisions.</span></h3>
        <div class='l'>MASTER OF BUSINESS ADMINISTRATION<br>FINANCE &amp; ANALYTICS</div><div class='h-bar'></div>
        <div class='l'>SVKM'S NMIMS · INDORE CAMPUS<br>SCHOOL OF BUSINESS MANAGEMENT</div></div></div>
    </div>
    <div class='h-foot'><b>SVKM'S NMIMS</b><p>SCHOOL OF BUSINESS MANAGEMENT | INDORE CAMPUS | FINANCIAL ANALYTICS PROJECT · Classroom
    project, not investment advice. Assumptions: risk-free rate 6.5%, 0.10% transaction cost, long-only, next-day execution.</p></div>
    """, unsafe_allow_html=True)

# ==============================================================================================
# 1. Overview
# ==============================================================================================
elif page == "Overview & data":
    page_header("Banking stocks reliability in trading application of analytics",
                "Daily-price analysis of six Indian banks: as-is market view, portfolio optimisation, economic-event impact, "
                "econometrics, machine learning, goal programming, algorithmic trading and a final scorecard.")
    c = st.columns(4)
    c[0].metric("Banks", len(BANKS))
    c[1].metric("Trading days", f"{len(px_all):,}")
    c[2].metric("From", str(px_all.index[0].date()))
    c[3].metric("To", str(px_all.index[-1].date()))
    st.subheader("Banks covered")
    st.write(", ".join(BANKS))
    st.subheader("Data and adjustments")
    st.markdown(
        "- **Source:** NSE daily close and volume file (TejHQ / NSE bhavcopy). Cross-check against Bloomberg `PX_LAST` where available.\n"
        "- **Corporate actions:** Federal Bank (price halved 8 Jul 2015) and AU Small Finance Bank (1:1 bonus, 9 Jun 2022) are "
        "adjusted so that returns are not distorted. AU volume before the bonus is doubled for the same reason.\n"
        "- **Return methods:** LN return = ln(Pt/Pt-1); Average (simple) return = Pt/Pt-1 - 1. Annual figures = mean x 252, "
        "volatility = std x sqrt(252).\n"
        "- **Assumptions:** risk-free rate 6.5% (changeable in the sidebar of each page), 0.10% transaction cost per position "
        "change, long-only portfolios and strategies.\n"
        "- **Annual fundamentals:** `bank_annual_with_outcomes.csv` from the Part A notebook (ROA, ROE, NIM, NPAs, capital, "
        "efficiency, liquidity, 0/1 outcome).\n"
        "- **Events:** `events.csv` lists each event with its announcement date, the first Indian trading day that could react, a "
        "category and a source link.")
    fig = bank_line(px_all / px_all.iloc[0] * 100, "Rebased prices (start = 100) with market events", ytitle="Index")
    add_events(fig, EVENTS, px_all.index[0], px_all.index[-1])
    r_d = px_all.pct_change().dropna()
    chart(fig, [f"Best performer over the period: **{(px_all.iloc[-1] / px_all.iloc[0]).idxmax()}**; weakest: "
                f"**{(px_all.iloc[-1] / px_all.iloc[0]).idxmin()}**.",
                f"Average pairwise correlation of daily returns is {r_d.corr().values[np.triu_indices(len(BANKS), 1)].mean():.2f}: "
                "the banks share a common sector factor, but enough idiosyncratic movement remains for diversification."])
    event_legend(fig)
    with st.expander("Event list with sources"):
        st.dataframe(EVENTS.assign(**{"Announced": EVENTS["Announced"].dt.date, "Reaction date": EVENTS["Reaction date"].dt.date}),
                     width="stretch", hide_index=True,
                     column_config={"Source": st.column_config.LinkColumn("Source", display_text="open")})

elif page == "Bank selection (pick a bank)":
    page_header("Bank selection: pick a bank, see all its numbers")
    bank = st.selectbox("Choose a bank", BANKS)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    p_b = px_all[bank]
    r_b = p_b.pct_change().dropna()
    c = st.columns(5)
    c[0].metric("Last close", f"{p_b.iloc[-1]:,.2f}")
    c[1].metric("Annual return", f"{r_b.mean() * TD:.1%}")
    c[2].metric("Annual volatility", f"{r_b.std() * np.sqrt(TD):.1%}")
    c[3].metric("Sharpe ratio", f"{(r_b.mean() * TD - rf) / (r_b.std() * np.sqrt(TD)):.2f}")
    c[4].metric("Max drawdown", f"{max_drawdown(r_b):.1%}")
    st.caption(f"Price history in use: {p_b.index[0].date()} to {p_b.index[-1].date()} (change it with the sidebar toggle).")
    t1, t2, t3, t4, t5 = st.tabs(["Price and risk", "Lag model", "Algo trading", "Portfolio weight", "Fundamentals and rank"])

    with t1:
        cc = st.columns([3, 2])
        ma = cc[0].slider("Moving average (days)", 5, 200, 50, key="bv_ma")
        show_ev = cc[1].toggle("Show events", True, key="bv_ev")
        fig = go.Figure()
        fig.add_scatter(x=p_b.index, y=p_b, name="Close", line=dict(color=BANK_COLORS.get(bank, "#e5484d")))
        fig.add_scatter(x=p_b.index, y=p_b.rolling(ma).mean(), name=f"MA{ma}", line=dict(color="#cbd5e1", width=1.5, dash="dot"))
        fig.update_layout(title=f"{bank}: price, {ma}-day moving average and events", yaxis_title="Price (₹)", hovermode="x unified", height=520)
        if show_ev:
            add_events(fig, EVENTS, p_b.index[0], p_b.index[-1], bank=bank)
        above = bool(p_b.iloc[-1] > p_b.rolling(ma).mean().iloc[-1])
        ev_rows = []
        for _, e in EVENTS.iterrows():
            if not ((e["Banks"] == "All") or bank in e["Banks"]):
                continue
            i0 = r_b.index.searchsorted(e["Reaction date"])
            if 5 <= i0 < len(r_b) - 5:
                ev_rows.append((e["Event"], r_b.iloc[i0], (1 + r_b.iloc[i0:i0 + 6]).prod() - 1))
        ev_txt = ""
        if ev_rows:
            big = max(ev_rows, key=lambda x: abs(x[1]))
            ev_txt = (f"Largest event-day move for {bank}: **{big[0]}** ({big[1]:+.1%} on the day, {big[2]:+.1%} over six sessions).")
        chart(fig, [f"The price is {'above' if above else 'below'} its {ma}-day average, a {'bullish' if above else 'bearish'} trend signal "
                    "in the moving-average sense.",
                    f"From {p_b.index[0]:%b %Y} the price moved {p_b.iloc[-1] / p_b.iloc[0] - 1:+.0%}.", ev_txt])
        if show_ev:
            event_legend(fig)
        dd = drawdown_series(r_b)
        fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color="#ef4444", width=1), name="Drawdown"))
        fig.update_layout(title=f"{bank}: drawdown from previous peak", yaxis_tickformat=".0%", showlegend=False)
        trough = dd.idxmin()
        chart(fig, [f"Worst peak-to-trough fall {dd.min():.1%}, bottoming on {trough:%d %b %Y}.",
                    f"Current drawdown: {dd.iloc[-1]:.1%} ({'at a new high' if dd.iloc[-1] > -0.01 else 'still below the previous peak'})."])
        cr = px_all.pct_change().dropna().corr()[bank].drop(bank).sort_values(ascending=False)
        fig = go.Figure(go.Bar(x=cr.values, y=cr.index, orientation="h", marker_color=[BANK_COLORS.get(b, GREY) for b in cr.index],
                               text=[f"{v:.2f}" for v in cr.values], textposition="outside"))
        fig.update_layout(title=f"Correlation of {bank}'s daily returns with the other banks", xaxis_range=[0, 1], height=360,
                          yaxis=dict(autorange="reversed"))
        chart(fig, [f"Most similar: {cr.index[0]} ({cr.iloc[0]:.2f}); least: {cr.index[-1]} ({cr.iloc[-1]:.2f}). Pairing {bank} with "
                    "low-correlation banks gives the largest diversification benefit."])

    with t2:
        dlm, kk, lags, exact = load_dlm()
        if not exact:
            st.warning("Lag-model results for the full history have not been added yet, so these are the Jan 2021 onward results.")
        d = dlm.loc[bank]
        rows = []
        for v in ["NiftyBank", "USDINR", "Crude", "IndiaVIX"]:
            jc = [x for x in dlm.columns if x.startswith(f"{v} lags") and x.endswith("joint p")]
            kv = kk[(kk["Bank"] == bank) & (kk["Variable"] == v)]
            rows.append({"Variable": v, "Short-run effect": d[f"{v} short-run"], "Long-run effect": d[f"{v} long-run"],
                         "Long-run p-value": d[f"{v} LR p"],
                         "Significant (5%)": "Yes" if d[f"{v} LR p"] < 0.05 else "No",
                         "Lags 1+ joint p": d[jc[0]] if jc else np.nan,
                         "Koyck lambda": kv["lambda"].iloc[0] if len(kv) else np.nan,
                         "Mean lag (days)": kv["Mean lag (days)"].iloc[0] if len(kv) else np.nan})
        lt = pd.DataFrame(rows).set_index("Variable")
        st.dataframe(lt.style.format(
            {"Short-run effect": "{:.3f}", "Long-run effect": "{:.3f}", "Long-run p-value": "{:.4f}", "Lags 1+ joint p": "{:.4f}",
             "Koyck lambda": "{:.3f}", "Mean lag (days)": "{:.2f}"}, na_rep="-"), width="stretch")
        st.caption(f"Best lag by BIC: {int(d['Best lag (BIC)'])}" +
                   (f", by AIC: {int(d['Best lag (AIC)'])}" if "Best lag (AIC)" in dlm.columns else "") +
                   f". Adjusted R-squared: {d['Adj R2']:.3f}. A dash means the value does not exist (for example no mean lag when lambda is not between 0 and 1).")
        sig = lt.index[lt["Significant (5%)"] == "Yes"].tolist()
        insight([f"Nifty Bank beta (long-run) {lt.loc['NiftyBank', 'Long-run effect']:.2f}: "
                 f"{'amplifies' if lt.loc['NiftyBank', 'Long-run effect'] > 1 else 'moves less than'} the banking index.",
                 "Significant long-run drivers at 5%: " + (", ".join(sig) if sig else "none") + ".",
                 "Short-run and long-run effects are almost equal when the best lag is 0: news is priced the same day."])
        if lags is not None:
            lv = st.selectbox("Show lag-by-lag effect of", ["USDINR", "Crude", "IndiaVIX"], key="bv_lagvar")
            ls = lags[(lags["Bank"] == bank) & (lags["Variable"] == lv)]
            fig = px.bar(ls, x="Lag", y="Coef", title=f"{bank}: effect of {lv} by lag (days)",
                         color=np.where(ls["p-value"] < 0.05, "Significant (5%)", "Not significant"),
                         color_discrete_map={"Significant (5%)": "#e5484d", "Not significant": "#64748b"})
            nsig = int((ls["p-value"] < 0.05).sum())
            chart(fig.update_layout(legend_title=""),
                  [f"{nsig} of {len(ls)} lags of {lv} are significant at 5% for {bank}" +
                   (" — no reliable delayed effect." if nsig == 0 else ".")])

    with t3:
        res_b, _ = backtest(10, 26, 0.001, "2023-12-29", rf, FULL, px_all, vol_all)
        tr_b = res_b[(res_b.Bank == bank) & (res_b.Period == "Train") & (res_b.Strategy != "Buy & hold")].sort_values("Sharpe", ascending=False)
        te_b = res_b[(res_b.Bank == bank) & (res_b.Period == "Test")].set_index("Strategy")
        pick_b = tr_b.iloc[0]["Strategy"]
        st.markdown(f"**Best strategy on train data (to Dec 2023): {pick_b}.** Test Sharpe {te_b.loc[pick_b, 'Sharpe']:.2f} "
                    f"versus buy & hold {te_b.loc['Buy & hold', 'Sharpe']:.2f}.")
        st.dataframe(te_b[["CAGR", "Vol", "Sharpe", "MaxDD", "Trades", "Win rate"]].style.format(
            {"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "MaxDD": "{:.1%}", "Trades": "{:.0f}", "Win rate": "{:.0%}"}), width="stretch")
        st.caption("Live back-test, test period only (MA 10/26, 0.1% cost). Open the Algorithmic trading page to change the parameters.")
        fig = go.Figure(go.Bar(x=te_b.index, y=te_b["Sharpe"],
                               marker_color=["#e5484d" if s == pick_b else (GREY if s != "Buy & hold" else "#338ced") for s in te_b.index]))
        fig.update_layout(title=f"{bank}: test-period Sharpe by strategy (red = picked on train, blue = benchmark)", yaxis_title="Sharpe")
        beats = te_b.loc[pick_b, "Sharpe"] > te_b.loc["Buy & hold", "Sharpe"]
        chart(fig, [f"The rule chosen on 2021–2023 data ({pick_b}) {'beat' if beats else 'did not beat'} buy & hold after 2023 on a "
                    "risk-adjusted basis.",
                    "A rule that wins in-sample but loses out-of-sample was fitted to noise; this is why selection uses train data only."])
        if (DATA / "algo_backtest_results.csv").exists():
            ab = load_csv("algo_backtest_results.csv", index_col=0)
            ab = ab[(ab.Bank == bank) & (ab.Period == "Out-of-sample")].drop(columns=["Bank", "Period"]).set_index("Strategy")
            st.markdown("**Colab notebook back-test (out-of-sample)**")
            st.dataframe(ab.style.format({"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "Max DD": "{:.1%}", "Trades": "{:.0f}", "Win rate": "{:.0%}"}),
                         width="stretch")

    with t4:
        r_all_b = px_all.pct_change().dropna()
        ew_b, mv_b, ms_b, _ = optimise(r_all_b.mean().values * TD, r_all_b.cov().values * TD, rf, 1.0)
        i = BANKS.index(bank)
        a, b2, c2 = st.columns(3)
        a.metric("Equal-weight portfolio", f"{ew_b[i]:.1%}")
        b2.metric("Min-variance portfolio", f"{mv_b[i]:.1%}")
        c2.metric("Max-Sharpe portfolio", f"{ms_b[i]:.1%}")
        wb = pd.DataFrame({"Min variance": mv_b, "Max Sharpe": ms_b}, index=BANKS)
        fig = go.Figure()
        fig.add_bar(x=BANKS, y=mv_b, name="Min variance", marker_color="#338ced",
                    marker_line=dict(color=["#f1f5f9" if b_ == bank else "#111b2e" for b_ in BANKS], width=[3 if b_ == bank else 0 for b_ in BANKS]))
        fig.add_bar(x=BANKS, y=ms_b, name="Max Sharpe", marker_color="#e5484d",
                    marker_line=dict(color=["#f1f5f9" if b_ == bank else "#111b2e" for b_ in BANKS], width=[3 if b_ == bank else 0 for b_ in BANKS]))
        fig.update_layout(barmode="group", title=f"Weights of all six banks ({bank} outlined)", yaxis_tickformat=".0%")
        chart(fig, [f"{bank} gets {mv_b[i]:.0%} in the minimum-variance portfolio and {ms_b[i]:.0%} in the max-Sharpe portfolio.",
                    "A weight near 0% means the optimiser finds better return per unit of risk elsewhere, not that the bank is unattractive "
                    "on every criterion."])
        st.dataframe(wb.loc[[bank]].style.format("{:.1%}"), width="stretch")
        st.caption("Long-only, no weight cap, average returns, whole selected price history.")

    with t5:
        ann_b = load_csv("bank_annual_with_outcomes.csv")
        ab_ = ann_b[ann_b.Bank == bank]
        metric_b = st.selectbox("Metric over the years", ["Comp_Z", "ROA", "ROE", "NIM", "GNPA", "NNPA", "CRAR", "Cost-to-Income", "P/B"], key="bv_metric")
        peer = ann_b.groupby("FY_End")[metric_b].mean().rename("Average of all banks")
        figf = go.Figure()
        figf.add_scatter(x=ab_["FY_End"], y=ab_[metric_b], name=bank, mode="lines+markers", line=dict(color=BANK_COLORS.get(bank, "#e5484d")),
                         marker=dict(size=8))
        figf.add_scatter(x=peer.index, y=peer, name="Average of all banks", mode="lines", line=dict(dash="dash", color=GREY))
        figf.update_layout(title=f"{bank}: {metric_b}", xaxis_title="Financial year ending (March)")
        lastv, peerv = ab_[metric_b].iloc[-1], peer.iloc[-1]
        lower_better = metric_b in ("GNPA", "NNPA", "Cost-to-Income")
        better = (lastv < peerv) if lower_better else (lastv > peerv)
        chart(figf, [f"Latest {metric_b}: {lastv:.3f} vs peer average {peerv:.3f} — {'better' if better else 'weaker'} than peers"
                     f"{' (lower is better for this ratio)' if lower_better else ''}.",
                     f"Change since FY{int(ab_['FY_End'].iloc[0])}: {lastv - ab_[metric_b].iloc[0]:+.3f}."])
        last = ab_.iloc[-1]
        st.markdown(f"**Latest year ({last['Fiscal Year']})**")
        st.dataframe(last[["Total Assets", "Net Profit", "ROA", "ROE", "NIM", "GNPA", "NNPA", "CRAR", "P/B", "Comp_Z", "Target"]]
                     .astype(float).round(3).to_frame("Value"), width="stretch")
        nbsc_b = load_csv("scorecard.csv", index_col=0).sort_values("Overall rank score (lower = better)")
        rank_b = list(nbsc_b.index).index(bank) + 1
        st.markdown(f"**Notebook scorecard rank: {rank_b} of {len(nbsc_b)}** (score {nbsc_b.loc[bank, 'Overall rank score (lower = better)']:.2f}). "
                    "Open the Scorecard page for the live version with adjustable weights.")

# ==============================================================================================
# 2. As-Is
# ==============================================================================================
elif page == "As-Is market view":
    page_header("As-Is market view", "Return, risk, tail behaviour and co-movement of the six banks under the LN and average methods.")
    method = st.sidebar.radio("Return method", ["LN", "Avg"], horizontal=True)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    start, end = st.sidebar.select_slider("Period", options=list(px_all.index.date),
                                          value=(px_all.index[0].date(), px_all.index[-1].date()))
    p = px_all.loc[str(start):str(end)]
    r_ln, r_sm = returns(p, "LN"), returns(p, "Avg")
    r = r_ln if method == "LN" else r_sm
    rows = []
    for b in BANKS:
        rows.append({
            "Bank": b,
            f"Ann return ({method})": r[b].mean() * TD,
            f"Ann vol ({method})": r[b].std() * np.sqrt(TD),
            "CAGR (price)": (p[b].iloc[-1] / p[b].iloc[0]) ** (TD / len(r_sm)) - 1,
            "Sharpe": (r_sm[b].mean() * TD - rf) / (r_sm[b].std() * np.sqrt(TD)),
            "Max drawdown": max_drawdown(r_sm[b]),
            "Skew": r_sm[b].skew(),
            "Excess kurtosis": r_sm[b].kurt(),
        })
    tbl = pd.DataFrame(rows).set_index("Bank")
    pct = [c for c in tbl.columns if c not in ("Sharpe", "Skew", "Excess kurtosis")]
    st.dataframe(tbl.style.format("{:.2%}", subset=pct).format("{:.2f}", subset=["Sharpe", "Skew", "Excess kurtosis"]),
                 width="stretch")
    st.caption("LN and Average returns differ because ln(1+r) < r; the gap grows with volatility. "
               "Excess kurtosis well above 0 means fat tails (large moves are more common than a normal curve suggests).")
    sel = st.multiselect("Banks to plot", BANKS, default=BANKS)
    if not sel:
        st.warning("Select at least one bank.")
        st.stop()
    gap = (r_sm.mean() - r_ln.mean()) * TD
    fig = go.Figure()
    for b in BANKS:
        fig.add_scatter(x=[tbl.loc[b, f"Ann vol ({method})"]], y=[tbl.loc[b, f"Ann return ({method})"]], mode="markers+text",
                        text=[b], textposition="top center", name=b, marker=dict(size=16, color=BANK_COLORS.get(b), line=dict(color="#111b2e", width=2)))
    fig.update_layout(title=f"Risk vs return by bank ({method} method)", xaxis_title="Annual volatility", yaxis_title="Annual return",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", showlegend=False, height=480)
    bs, ws = tbl["Sharpe"].idxmax(), tbl["Sharpe"].idxmin()
    chart(fig, [f"Best risk-adjusted performer: **{bs}** (Sharpe {tbl.loc[bs, 'Sharpe']:.2f}); weakest: **{ws}** ({tbl.loc[ws, 'Sharpe']:.2f}).",
                f"Volatility ranges from {tbl[f'Ann vol ({method})'].min():.0%} to {tbl[f'Ann vol ({method})'].max():.0%}: higher risk was "
                f"{'' if np.corrcoef(tbl[f'Ann vol ({method})'], tbl[f'Ann return ({method})'])[0, 1] > 0.3 else 'not '}clearly rewarded with higher return.",
                f"Average-minus-LN annual return gap (volatility drag ≈ σ²/2): {fmt_list(gap.sort_values(ascending=False).head(3))}."])
    fig = bank_line(p[sel] / p[sel].iloc[0] * 100, "Price rebased to 100", ytitle="Index")
    add_events(fig, EVENTS, p.index[0], p.index[-1])
    fin = (p[sel].iloc[-1] / p[sel].iloc[0] * 100).sort_values(ascending=False)
    chart(fig, [f"End values (start = 100): {', '.join(f'{k} {v:.0f}' for k, v in fin.items())}.",
                "Use the event markers to compare reactions: market-wide shocks should move all banks together, while bank-specific "
                "news should move one bank more than the rest (quantified on the Economic events page)."])
    event_legend(fig)
    eq = (1 + r_sm[sel]).cumprod()
    dd = eq / eq.cummax() - 1
    chart(bank_line(dd, "Drawdown from previous peak", yfmt=".0%"),
          [f"Deepest drawdowns: {fmt_list(dd.min().sort_values().head(3))}.",
           f"Currently furthest below its peak: {dd.iloc[-1].idxmin()} ({dd.iloc[-1].min():.1%}). Drawdown measures the pain an "
           "investor actually lives through, which volatility alone hides."])
    corr = r_ln.corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation of daily LN returns", aspect="auto")
    fig.update_layout(height=520)
    off = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
    chart(fig, [f"Average pairwise correlation {off.mean():.2f}. Highest pair: {off.idxmax()[0]} & {off.idxmax()[1]} ({off.max():.2f}); "
                f"lowest: {off.idxmin()[0]} & {off.idxmin()[1]} ({off.min():.2f}).",
                ("All correlations are positive (one banking-sector factor), so diversification within banks lowers risk but "
                 "cannot remove sector risk." if off.min() > 0 else "Some pairs are negatively correlated, which adds diversification value.")])
    roll = r_sm[sel].rolling(60).std() * np.sqrt(TD)
    fig = bank_line(roll, "Rolling 60-day annualised volatility", yfmt=".0%")
    add_events(fig, EVENTS, roll.index[0], roll.index[-1], label=False)
    pk = roll.max(axis=1).idxmax()
    chart(fig, [f"Volatility peaked around {pk:%b %Y} ({roll.loc[pk].max():.0%} for {roll.loc[pk].idxmax()}).",
                f"Latest 60-day volatility: {fmt_list(roll.iloc[-1].sort_values(ascending=False), '{:.0%}')}. Volatility clusters: calm and "
                "stressed periods persist, which is why VaR estimated in calm times understates risk."])
    kurt = tbl["Excess kurtosis"]
    insight([f"Excess kurtosis ranges from {kurt.min():.1f} to {kurt.max():.1f}; every bank has fatter tails than a normal distribution "
             "would imply." if kurt.min() > 0 else f"Excess kurtosis ranges from {kurt.min():.1f} to {kurt.max():.1f}.",
             f"Skewness: {fmt_list(tbl['Skew'].sort_values(ascending=False), '{:.2f}')}. Positive skew means occasional large up-days "
             "rather than large down-days."], title="Tail behaviour")

# ==============================================================================================
# 3. Portfolio
# ==============================================================================================
elif page == "Portfolio optimisation":
    page_header("Portfolio optimisation (long-only)", "Equal weight vs minimum variance vs maximum Sharpe, efficient frontier, "
                "tail risk, and an honest out-of-sample test against the equal-weight benchmark.")
    method = st.sidebar.radio("Return method", ["LN", "Avg"], horizontal=True)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    cap = st.sidebar.slider("Maximum weight per bank", 0.20, 1.00, 1.00, 0.05,
                            help="1.00 = no cap. A cap such as 0.40 forces diversification.")
    sel = st.sidebar.multiselect("Banks in portfolio", BANKS, default=BANKS)
    if len(sel) < 2:
        st.warning("Select at least two banks.")
        st.stop()
    cap = max(cap, 1 / len(sel))
    daily = returns(px_all[sel], method)
    mu, cov = daily.mean().values * TD, daily.cov().values * TD
    ew, mv, ms, front = optimise(mu, cov, rf, cap)
    ports = {"Equal weight": ew, "Min variance": mv, "Max Sharpe": ms}
    rows = []
    for k, w in ports.items():
        r_, v_, s_ = port_stats(w, mu, cov, rf)
        var, cvar = var_cvar(w, daily)
        rows.append({"Portfolio": k, "Return": r_, "Volatility": v_, "Sharpe": s_, "VaR 95% (1d)": var, "CVaR 95% (1d)": cvar})
    ptab = pd.DataFrame(rows).set_index("Portfolio")
    st.dataframe(ptab.style.format("{:.2%}", subset=["Return", "Volatility", "VaR 95% (1d)", "CVaR 95% (1d)"]).format("{:.2f}", subset=["Sharpe"]),
                 width="stretch")
    rng = np.random.default_rng(123)
    rnd = rng.dirichlet(np.ones(len(sel)), 4000)
    rnd = rnd[(rnd <= cap + 1e-9).all(axis=1)]
    rs = np.array([port_stats(w, mu, cov, rf) for w in rnd]) if len(rnd) else np.empty((0, 3))
    fig = go.Figure()
    if len(rs):
        fig.add_trace(go.Scatter(x=rs[:, 1], y=rs[:, 0], mode="markers", name="Random portfolios",
                                 marker=dict(size=4, color=rs[:, 2], colorscale="Viridis", showscale=True,
                                             colorbar=dict(title="Sharpe")), opacity=0.6))
    if len(front):
        fig.add_trace(go.Scatter(x=front[:, 0], y=front[:, 1], mode="lines", name="Efficient frontier", line=dict(color="#e5484d", width=3)))
    for k, sym in [("Equal weight", "square"), ("Min variance", "diamond"), ("Max Sharpe", "star")]:
        r_, v_, _ = port_stats(ports[k], mu, cov, rf)
        fig.add_trace(go.Scatter(x=[v_], y=[r_], mode="markers", name=k, marker=dict(size=16, symbol=sym, line=dict(color="#f1f5f9", width=1))))
    for i_, b in enumerate(sel):
        fig.add_trace(go.Scatter(x=[np.sqrt(cov[i_, i_])], y=[mu[i_]], mode="markers+text", text=[b], textposition="top center",
                                 showlegend=False, marker=dict(size=9, color=BANK_COLORS.get(b, GREY))))
    fig.update_layout(title=f"Risk vs return ({method} method): random portfolios, efficient frontier and single banks",
                      xaxis_title="Annual volatility", yaxis_title="Annual return", xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=600)
    own = pd.Series(np.sqrt(np.diag(cov)), index=sel)
    chart(fig, [f"Max-Sharpe portfolio: return {ptab.loc['Max Sharpe', 'Return']:.1%}, volatility {ptab.loc['Max Sharpe', 'Volatility']:.1%}, "
                f"Sharpe {ptab.loc['Max Sharpe', 'Sharpe']:.2f} vs {ptab.loc['Equal weight', 'Sharpe']:.2f} for equal weight.",
                f"Diversification: single-bank volatilities range {own.min():.1%}–{own.max():.1%}; the minimum-variance portfolio "
                f"reaches {ptab.loc['Min variance', 'Volatility']:.1%}.",
                "Every random portfolio lies on or below the red frontier: nothing achieves more return for the same risk."])
    wdf = pd.DataFrame(ports, index=sel)
    fig = go.Figure()
    for k, colr in zip(wdf.columns, [GREY, "#338ced", "#e5484d"]):
        fig.add_bar(x=wdf.index, y=wdf[k], name=k, marker_color=colr)
    fig.update_layout(barmode="group", title="Portfolio weights", yaxis_tickformat=".0%")
    topms = wdf["Max Sharpe"].sort_values(ascending=False)
    chart(fig, [f"Max Sharpe concentrates in {fmt_list(topms[topms > 0.01], '{:.0%}')}.",
                f"Min variance favours {fmt_list(wdf['Min variance'].sort_values(ascending=False).head(2), '{:.0%}')}: low-volatility, "
                "less-correlated banks.", "Concentrated optimal weights are sensitive to estimation error; the weight cap in the sidebar is the usual remedy."])
    st.dataframe(wdf.style.format("{:.1%}"), width="stretch")

    if (DATA / "portfolio_stats_LN.csv").exists():
        with st.expander("Colab notebook results (daily data, Jan 2021 onward): LN vs average returns"):
            st.caption("These are the numbers saved by the Part B notebook (risk-free rate 6.5%, no weight cap). "
                       "They match this page when 'Project period', no cap and the same method are selected.")
            for m_, nm_ in [("LN", "Log (LN) returns"), ("Avg", "Average (simple) returns")]:
                if (DATA / f"portfolio_stats_{m_}.csv").exists():
                    st.markdown(f"**{nm_}**")
                    ps_ = load_csv(f"portfolio_stats_{m_}.csv", index_col=0)
                    st.dataframe(ps_.style.format("{:.2%}", subset=[c for c in ps_.columns if c != "Sharpe"]).format("{:.2f}", subset=["Sharpe"]),
                                 width="stretch")
                    ws_ = load_csv(f"portfolio_weights_{m_}.csv", index_col=0)
                    st.dataframe(ws_.style.format("{:.1%}"), width="stretch")
            st.caption("Average returns give a higher Sharpe than LN returns because arithmetic means of volatile stocks are larger than "
                       "log means (volatility drag). Federal Bank gets the largest max-Sharpe weight under both methods.")

    st.subheader("Out-of-sample check and benchmark comparison")
    st.caption("Weights are estimated on the data up to the split date and then judged on the data after it. "
               "A big gap between in-sample and out-of-sample Sharpe means the optimiser over-fitted history. Benchmark = equal-weight "
               "portfolio of the selected banks (the market index is not part of the project data).")
    split = st.select_slider("Split date", options=list(daily.index.date[60:-60]),
                             value=pd.Timestamp("2023-12-29").date() if pd.Timestamp("2023-12-29") in daily.index else daily.index.date[len(daily) // 2])
    tr, te = daily.loc[:str(split)], daily.loc[str(split):].iloc[1:]
    mu_t, cov_t = tr.mean().values * TD, tr.cov().values * TD
    w_e, w_m, w_s, _ = optimise(mu_t, cov_t, rf, cap)
    rows = []
    for k, w in {"Equal weight": w_e, "Min variance": w_m, "Max Sharpe": w_s}.items():
        ins = port_stats(w, mu_t, cov_t, rf)
        mu_o, cov_o = te.mean().values * TD, te.cov().values * TD
        oos = port_stats(w, mu_o, cov_o, rf)
        rows.append({"Portfolio": k, "In-sample Sharpe": ins[2], "Out-of-sample return": oos[0],
                     "Out-of-sample vol": oos[1], "Out-of-sample Sharpe": oos[2]})
    oos_t = pd.DataFrame(rows).set_index("Portfolio")
    st.dataframe(oos_t.style.format("{:.2%}", subset=["Out-of-sample return", "Out-of-sample vol"])
                 .format("{:.2f}", subset=["In-sample Sharpe", "Out-of-sample Sharpe"]), width="stretch")
    te_s = px_all[sel].pct_change().loc[te.index]
    prets = {k: pd.Series(te_s.values @ w, index=te_s.index) for k, w in {"Equal weight": w_e, "Min variance": w_m, "Max Sharpe": w_s}.items()}
    eqc = pd.DataFrame({k: (1 + v).cumprod() for k, v in prets.items()})
    fig = go.Figure()
    for k, colr in zip(eqc.columns, [GREY, "#338ced", "#e5484d"]):
        fig.add_scatter(x=eqc.index, y=eqc[k], name=k, line=dict(color=colr, width=2.5))
    fig.update_layout(title=f"Out-of-sample growth of ₹1 after {split} (weights from data up to the split)", yaxis_title="Value of ₹1",
                      hovermode="x unified")
    mt = metrics_table(prets, rf, bench=prets["Equal weight"])
    gap_ms = oos_t.loc["Max Sharpe", "In-sample Sharpe"] - oos_t.loc["Max Sharpe", "Out-of-sample Sharpe"]
    chart(fig, [f"After the split, max Sharpe returned {mt.loc['Max Sharpe', 'Total return']:.1%} vs {mt.loc['Equal weight', 'Total return']:.1%} "
                f"for equal weight and {mt.loc['Min variance', 'Total return']:.1%} for min variance.",
                f"Max-Sharpe in-sample Sharpe {oos_t.loc['Max Sharpe', 'In-sample Sharpe']:.2f} fell to {oos_t.loc['Max Sharpe', 'Out-of-sample Sharpe']:.2f} "
                f"out of sample (gap {gap_ms:.2f}): {'large estimation error, as is typical for optimised weights' if gap_ms > 0.5 else 'the optimised weights held up reasonably'}.",
                "Equal weight needs no estimates, which is why it is a hard benchmark to beat out of sample (DeMiguel et al. 2009)."])
    st.markdown("**Risk-return metrics after the split (benchmark = equal weight)**")
    st.dataframe(style_metrics(mt[["CAGR", "Volatility", "Sharpe", "Sortino", "Max drawdown", "Calmar", "VaR 95% (1d)", "CVaR 95% (1d)",
                                   "Beta", "Jensen alpha", "Tracking error", "Information ratio"]]), width="stretch")
    st.caption("Sortino uses downside deviation; Calmar = CAGR / |max drawdown|; beta, Jensen alpha, tracking error and information "
               "ratio are measured against the equal-weight benchmark.")

# ==============================================================================================
# 4. Events
# ==============================================================================================
elif page == "Economic events":
    page_header("Impact of economic events on the bank portfolio",
                "Event study around verified market, policy and bank-specific events, and annotated price charts.")
    st.caption("Equal-weight portfolio of the selected banks, daily rebalanced. Day 0 = the first Indian trading day that could react "
               "(events released after market hours move to the next session). The table is editable: add or correct events. "
               "Events before 2021 appear only when 'Full history' is selected in the sidebar.")
    default = EVENTS[["Event", "Reaction date", "Category", "Banks"]].rename(columns={"Reaction date": "Date"})
    ev = st.data_editor(default, num_rows="dynamic", width="stretch",
                        column_config={"Date": st.column_config.DateColumn("Date"),
                                       "Category": st.column_config.SelectboxColumn("Category", options=sorted(EVENTS["Category"].unique())),
                                       "Banks": st.column_config.TextColumn("Banks", help="'All' or bank names separated by ;")})
    sel = st.sidebar.multiselect("Banks in portfolio", BANKS, default=BANKS)
    if not sel:
        st.warning("Select at least one bank.")
        st.stop()
    port = px_all[sel].pct_change().dropna().mean(axis=1)
    sd = port.std()
    rows, paths = [], {}
    for _, e in ev.dropna(subset=["Event", "Date"]).iterrows():
        d = pd.Timestamp(e["Date"])
        pos = port.index.searchsorted(d)
        if pos < 10 or pos + 20 >= len(port):
            continue
        d0 = port.iloc[pos]
        rows.append({"Event": e["Event"], "Category": e.get("Category", ""), "Day 0 date": port.index[pos].date(), "Day 0 return": d0,
                     "Day 0 z-score": d0 / sd,
                     "Pre (-5 to -1)": (1 + port.iloc[pos - 5:pos]).prod() - 1,
                     "Post (0 to +5)": (1 + port.iloc[pos:pos + 6]).prod() - 1,
                     "Post (0 to +20)": (1 + port.iloc[pos:pos + 21]).prod() - 1})
        paths[e["Event"]] = (1 + port.iloc[pos - 10:pos + 21]).cumprod().values / (1 + port.iloc[pos - 10:pos]).prod() - 1
    if not rows:
        st.info("No events with enough data around them.")
        st.stop()
    et = pd.DataFrame(rows).set_index("Event")
    st.dataframe(et.style.format("{:.2%}", subset=["Day 0 return", "Pre (-5 to -1)", "Post (0 to +5)", "Post (0 to +20)"])
                 .format("{:.1f}", subset=["Day 0 z-score"]), width="stretch")
    st.caption("z-score = day-0 return divided by the portfolio's normal daily standard deviation. Beyond +/-2 is an unusual day.")
    fig = go.Figure(go.Bar(x=et.index, y=et["Day 0 return"], marker_color=np.where(et["Day 0 return"] < 0, "#ef4444", "#22c55e"),
                           text=[f"z={z:.1f}" for z in et["Day 0 z-score"]], textposition="outside"))
    fig.update_layout(title="Day-0 portfolio return by event (label = z-score)", yaxis_tickformat=".1%", xaxis_tickangle=-30, height=520)
    unusual = et[et["Day 0 z-score"].abs() > 2]
    chart(fig, [f"{len(unusual)} of {len(et)} events produced an unusual day (|z| > 2)" + (": " + ", ".join(unusual.index) if len(unusual) else "") + ".",
                f"Worst day-0 reaction: **{et['Day 0 return'].idxmin()}** ({et['Day 0 return'].min():.1%}); best: **{et['Day 0 return'].idxmax()}** "
                f"({et['Day 0 return'].max():+.1%}).",
                f"Twenty days later the portfolio was up after {int((et['Post (0 to +20)'] > 0).sum())} of {len(et)} events. Of the "
                f"{int((et['Day 0 return'] < 0).sum())} events with a day-0 fall, {int(((et['Day 0 return'] < 0) & (et['Post (0 to +20)'] > et['Day 0 return'])).sum())} "
                "had recovered at least part of it by day +20."])
    st.subheader("Event window: before and after the event")
    ev_dates = {e["Event"]: pd.Timestamp(e["Date"]) for _, e in ev.dropna(subset=["Event", "Date"]).iterrows()
                if px_all.index[0] < pd.Timestamp(e["Date"]) <= px_all.index[-1]}
    if not ev_dates:
        st.info("No event falls inside the price history in use.")
        st.stop()
    cw = st.columns([3, 2])
    chosen = cw[0].selectbox("Event", list(ev_dates), index=0, key="ew_event")
    series_opts = ["Equal-weight portfolio of selected banks"] + BANKS
    ser = cw[1].selectbox("Series", series_opts, key="ew_series")
    cw = st.columns([2, 1, 1])
    interval = cw[0].radio("Interval", ["Days", "Weeks", "Months"], horizontal=True, key="ew_interval",
                           help="Days = trading days; weeks and months step in calendar time from the event day.")
    lo, hi = es.LIMITS[interval]
    d_lo, d_hi = es.DEFAULTS[interval]
    unit = interval.lower()
    before = cw[1].number_input(f"Start ({unit} before, negative)", -lo, -1, d_lo, 1, key=f"ew_before_{interval}")
    after = cw[2].number_input(f"End ({unit} after, positive)", 1, hi, d_hi, 1, key=f"ew_after_{interval}")
    r_ser = port if ser.startswith("Equal") else px_all[ser].pct_change().dropna()
    win, day0, notes = es.event_window(r_ser, ev_dates[chosen], before, after, interval)
    for n_ in notes:
        st.caption("ℹ️ " + n_)
    if len(win) < 2 or day0 is None:
        st.warning("Not enough price data around this event for the chosen window. " + " ".join(notes))
    else:
        tv, tt = es.tick_labels(win, day0, interval)
        u = es.UNITS[interval]
        colr = BANK_COLORS.get(ser, "#e5484d")
        pre_w, post_w = win[win["Offset"] < 0], win[win["Offset"] >= 0]
        fig = go.Figure()
        if len(pre_w):
            fig.add_vrect(x0=win["Offset"].iloc[0], x1=0, fillcolor="rgba(148,163,184,.08)", line_width=0,
                          annotation_text="before", annotation_position="top left")
        fig.add_scatter(x=win["Offset"], y=win["Return"], mode="lines+markers", name=ser, line=dict(color=colr, width=2.5),
                        marker=dict(size=6 if len(win) <= 80 else 3),
                        customdata=np.stack([win["Date"].dt.strftime("%d %b %Y"), win["Offset"].map(lambda k: f"{k:+d}") + u], axis=-1),
                        hovertemplate="%{customdata[0]} (%{customdata[1]})<br>%{y:+.2%} vs day before event<extra></extra>")
        fig.add_vline(x=0, line=dict(color="#f1f5f9", width=2, dash="dash"))
        fig.add_annotation(x=0, y=1.06, yref="paper", text=f"<b>Event: {day0:%d %b %Y}</b>", showarrow=False,
                           font=dict(color="#0b1220", size=12), bgcolor="#e5484d", borderpad=4)
        fig.add_hline(y=0, line_color=GREY, line_width=1)
        fig.update_layout(title=f"{chosen}: {ser if not ser.startswith('Equal') else 'bank portfolio'} relative to the close before the event",
                          xaxis=dict(tickmode="array", tickvals=tv, ticktext=tt, tickangle=0, showgrid=True, gridcolor="#1c2840",
                                     title=f"Calendar date and offset ({'trading days' if interval == 'Days' else interval.lower()} from the event)"),
                          yaxis_title="Cumulative return vs day before event", yaxis_tickformat=".1%", height=540, showlegend=False,
                          margin=dict(t=80, b=120))
        ev_ret = float(win.loc[win["Offset"] == 0, "Return"].iloc[0]) if (win["Offset"] == 0).any() else np.nan
        pre_move = (1 / (1 + pre_w["Return"].iloc[0]) - 1) if len(pre_w) else np.nan
        end = post_w.iloc[-1]
        pk, tr = post_w.loc[post_w["Return"].idxmax()], post_w.loc[post_w["Return"].idxmin()]
        pts = [f"Event day ({day0:%d %b %Y}): {ev_ret:+.1%} vs the previous close." if np.isfinite(ev_ret) else "",
               (f"Before the event ({int(pre_w['Offset'].iloc[0])}{u} → day before, from {pre_w['Date'].iloc[0]:%d %b %Y}): {pre_move:+.1%}"
                + (" — the move started before the news, so it was partly anticipated." if abs(pre_move) > max(0.02, abs(ev_ret)) else ".")
                if len(pre_w) else "No pre-event points in this window."),
               f"By {end['Date']:%d %b %Y} ({int(end['Offset']):+d}{u}): {end['Return']:+.1%}. Peak {pk['Return']:+.1%} on {pk['Date']:%d %b %Y}; "
               f"low {tr['Return']:+.1%} on {tr['Date']:%d %b %Y}.",
               ("The initial move reversed later in the window (over-reaction)." if np.isfinite(ev_ret) and ev_ret * end["Return"] < 0 else
                "The direction of the event-day move persisted to the end of the window." if np.isfinite(ev_ret) else "")]
        chart(fig, [p for p in pts if p])
        with st.expander("Window data"):
            st.dataframe(win.assign(Date=win["Date"].dt.date, Offset=win["Offset"].astype(str) + u)
                         .style.format({"Return": "{:+.2%}"}), width="stretch", hide_index=True)
    st.subheader("Bank price chart with event annotations")
    cc = st.columns([2, 3])
    bank_e = cc[0].selectbox("Bank", BANKS, key="ev_bank")
    cats = cc[1].multiselect("Event categories", sorted(EVENTS["Category"].unique()), default=sorted(EVENTS["Category"].unique()))
    pb = px_all[bank_e]
    fig = go.Figure(go.Scatter(x=pb.index, y=pb, name=bank_e, line=dict(color=BANK_COLORS.get(bank_e, "#e5484d"))))
    fig.update_layout(title=f"{bank_e}: price with events relevant to this bank", yaxis_title="Price (₹)", height=540, showlegend=False)
    add_events(fig, EVENTS[EVENTS["Category"].isin(cats)], pb.index[0], pb.index[-1], bank=bank_e)
    rb = pb.pct_change()
    erows = []
    for _, e in getattr(fig, "_event_legend", pd.DataFrame()).iterrows():
        i0 = rb.index.searchsorted(e["Reaction date"])
        if 1 <= i0 < len(rb) - 5:
            erows.append({"Event": e["Event"], "Date": rb.index[i0].date(), "Category": e["Category"],
                          "Day-0 return": rb.iloc[i0], "Next 5 days": (1 + rb.iloc[i0:i0 + 6]).prod() - 1})
    ebt = pd.DataFrame(erows)
    pts = []
    if len(ebt):
        w_ = ebt.loc[ebt["Day-0 return"].idxmin()]
        b_ = ebt.loc[ebt["Day-0 return"].idxmax()]
        pts = [f"Biggest fall: **{w_['Event']}** ({w_['Day-0 return']:+.1%} on {w_['Date']}); biggest gain: **{b_['Event']}** "
               f"({b_['Day-0 return']:+.1%}).",
               f"Bank-specific events for {bank_e}: " + (", ".join(f"{r_['Event']} ({r_['Day-0 return']:+.1%})" for _, r_ in ebt[ebt['Category'] == 'Bank-specific'].iterrows())
                                                       or "none in this window") + "."]
    chart(fig, pts)
    event_legend(fig)
    if len(ebt):
        st.dataframe(ebt.set_index("Event").style.format({"Day-0 return": "{:+.2%}", "Next 5 days": "{:+.2%}"}), width="stretch")

# ==============================================================================================
# 5. Econometrics (new) and lag model
# ==============================================================================================
elif page == "Econometric analysis (ADF & ARDL)":
    views_econ.render(CTX)

elif page == "Lag model (short vs long run)":
    page_header("Distributed lag model: short-run and long-run dependence")
    dlm, kk, lags, exact = load_dlm()
    new_model = "Horizon (lags)" in dlm.columns
    if not exact:
        st.warning("Lag-model results for the full history have not been added yet, so this page shows the **Jan 2021 onward** results.")
    if new_model:
        h = int(dlm["Horizon (lags)"].iloc[0])
        st.markdown(
            f"Daily bank return regressed on **lags 0 to {h}** of USD/INR, crude oil and India VIX (all LN changes), with the same-day Nifty Bank "
            f"return as a market control. Newey-West standard errors. **Short-run effect** = lag-0 coefficient; **long-run effect** = sum of lags 0 to {h}. "
            f"A joint test checks whether lags 1 to {h} matter at all. The Koyck model gives lambda and the mean lag.")
    else:
        st.markdown(
            "Daily bank return regressed on lags of Nifty Bank, USD/INR, crude and India VIX (all LN changes). "
            "Lag length chosen by BIC, Newey-West standard errors. **Short-run effect** = lag-0 coefficient; "
            "**long-run effect** = sum of all lag coefficients. The Koyck model gives lambda and the mean lag.")
    st.caption(f"Estimation period: {'Jul 2017 onward' if FULL and exact else 'Jan 2021 onward'}. Results exported from the Part B "
               "notebook (the macro series are not stored in the repository). For ADF stationarity and ARDL bounds testing see "
               "the Econometric analysis page.")
    var = st.selectbox("Variable", ["NiftyBank", "USDINR", "Crude", "IndiaVIX"])
    banks_sel = st.multiselect("Banks to show", list(dlm.index), default=list(dlm.index)) or list(dlm.index)
    dlm_v = dlm.loc[banks_sel]
    sr, lr, pv = f"{var} short-run", f"{var} long-run", f"{var} LR p"
    jp = [c for c in dlm.columns if c.startswith(f"{var} lags") and c.endswith("joint p")]
    base_cols = [c for c in ["Best lag (BIC)", "Best lag (AIC)", "Adj R2"] if c in dlm.columns]
    show = dlm_v[base_cols + [sr, lr, pv] + jp].copy()
    show["Long-run significant (5%)"] = np.where(show[pv] < 0.05, "Yes", "No")
    if jp:
        show["Lagged effects (1+) significant"] = np.where(show[jp[0]] < 0.05, "Yes", "No")
    fmt = {"Adj R2": "{:.3f}", sr: "{:.3f}", lr: "{:.3f}", pv: "{:.4f}", **{c: "{:.4f}" for c in jp}}
    st.dataframe(show.style.format(fmt), width="stretch")
    fig = go.Figure()
    same_day_only = new_model and var == "NiftyBank"
    if same_day_only:
        fig.add_bar(x=dlm_v.index, y=dlm_v[sr], name="Same-day beta (lag 0 only)", marker_color="#338ced",
                    text=[f"{v:.2f}" for v in dlm_v[sr]], textposition="outside", cliponaxis=False)
        st.caption("Nifty Bank enters the model only as a same-day market control (lag 0), so its short-run and long-run "
                   "effects are the same number by construction; one bar is shown.")
    else:
        fig.add_bar(x=dlm_v.index, y=dlm_v[sr], name="Short-run", marker_color="#338ced")
        fig.add_bar(x=dlm_v.index, y=dlm_v[lr], name="Long-run", marker_color="#e5484d")
    fig.update_layout(barmode="group", title=f"Sensitivity of each bank to {var}", yaxis_title="Coefficient")
    nsig = int((dlm_v[pv] < 0.05).sum())
    diff = (dlm_v[lr] - dlm_v[sr]).abs().max()
    chart(fig, [f"Long-run effect of {var} is significant at 5% for {nsig} of {len(dlm_v)} banks.",
                ("Nifty Bank is a same-day control, so there is no separate long-run effect to compare." if same_day_only else
                 f"Largest gap between short-run and long-run effect: {diff:.3f}. "
                 + ("Short-run ≈ long-run: the effect is felt on the same day." if diff < 0.1 else
                    "Part of the effect builds up over the following days.")),
                (f"Highest long-run sensitivity: {dlm_v[lr].idxmax()} ({dlm_v[lr].max():.2f}); lowest: {dlm_v[lr].idxmin()} ({dlm_v[lr].min():.2f})."
                 if var == "NiftyBank" else f"Most positive: {dlm_v[lr].idxmax()} ({dlm_v[lr].max():+.3f}); most negative: {dlm_v[lr].idxmin()} ({dlm_v[lr].min():+.3f}).")])
    if lags is not None and var != "NiftyBank":
        bank_sel = st.selectbox("Bank for lag structure", banks_sel)
        ls = lags[(lags["Bank"] == bank_sel) & (lags["Variable"] == var)]
        fig2 = px.bar(ls, x="Lag", y="Coef", title=f"{bank_sel}: effect of {var} by lag (days)",
                      color=np.where(ls["p-value"] < 0.05, "Significant (5%)", "Not significant"),
                      color_discrete_map={"Significant (5%)": "#e5484d", "Not significant": "#64748b"})
        fig2.update_layout(legend_title="")
        chart(fig2, [f"{int((ls['p-value'] < 0.05).sum())} of {len(ls)} lag coefficients are significant at 5%. With "
                     f"{len(ls)} tests about {len(ls) * 0.05:.1f} would be significant by chance alone."])
    if new_model:
        with st.expander("Key findings (auto-written from the results for this period)", expanded=True):
            n, h = len(dlm), int(dlm["Horizon (lags)"].iloc[0])
            nb = dlm["NiftyBank long-run"]
            pts = [f"**Market control:** Nifty Bank dominates. Long-run beta runs from {nb.min():.2f} ({nb.idxmin()}) to {nb.max():.2f} "
                   f"({nb.idxmax()}), significant for {int((dlm['NiftyBank LR p'] < 0.05).sum())} of {n} banks."]
            pts.append(f"**Lag length:** BIC picks lag 0 for {int((dlm['Best lag (BIC)'] == 0).sum())} of {n} banks; "
                       f"AIC picks a lag above 0 for {int((dlm['Best lag (AIC)'] > 0).sum())}. Once the same-day index move is controlled, "
                       "little extra lagged information is needed.")
            joint_hits = []
            for v_, nm_ in [("USDINR", "USD/INR"), ("Crude", "Crude"), ("IndiaVIX", "India VIX")]:
                sig = dlm.index[dlm[f"{v_} LR p"] < 0.05]
                if len(sig):
                    txt = ", ".join(f"{b} ({'+' if dlm.loc[b, f'{v_} long-run'] > 0 else '-'})" for b in sig)
                    pts.append(f"**{nm_}:** significant long-run effect for {txt}.")
                else:
                    pts.append(f"**{nm_}:** no bank shows a significant long-run effect.")
                jc = f"{v_} lags 1-{h} joint p"
                if jc in dlm.columns:
                    joint_hits += [f"{b} / {nm_} (p={dlm.loc[b, jc]:.3f})" for b in dlm.index[dlm[jc] < 0.05]]
            pairs = n * 3
            pts.append(f"**Do lags 1-{h} matter?** {len(joint_hits)} of {pairs} bank-variable pairs pass the joint test at 5%"
                       f"{': ' + '; '.join(joint_hits) if joint_hits else ''}. About {pairs * 0.05:.1f} would pass by chance alone, "
                       "so the evidence for delayed effects is weak.")
            kn = kk[kk["Variable"] == "NiftyBank"].set_index("Bank")
            pos = kn[(kn["lambda"] > 0) & (kn["lambda"] < 1)]
            pts.append(f"**Koyck:** lambda is between 0 and 1 for {len(pos)} of {n} banks"
                       f"{' (mean lag ' + ', '.join(f'{b}: {m:.2f} d' for b, m in pos['Mean lag (days)'].items()) + ')' if len(pos) else ''}; "
                       "for the rest it is zero or negative, so there is no meaningful carry-over.")
            pts.append("**Reading:** news in USD/INR, crude and volatility is priced into these bank stocks the same day. "
                       "Short-run and long-run effects are therefore close, which is consistent with efficient daily pricing.")
            for t_ in pts:
                st.markdown("- " + t_)
    st.subheader(f"Koyck model ({var})")
    k = kk[(kk["Variable"] == var) & (kk["Bank"].isin(banks_sel))].set_index("Bank").drop(columns="Variable")
    st.dataframe(k.style.format("{:.3f}"), width="stretch")
    st.caption("Lambda is the weight on yesterday's return. A mean lag exists only when 0 < lambda < 1; "
               "a lambda near zero (or negative) means the effect is felt on the same day. "
               "A beta above 1 on Nifty Bank would mean the bank amplifies index moves.")
    pcols = [c for c in dlm.columns if c.endswith("LR p")]
    st.subheader("Significance of long-run effects (p-values)")
    st.dataframe(dlm_v[pcols].style.format("{:.4f}").map(lambda v: "background-color: rgba(34,197,94,0.30)" if v < 0.05 else ""), width="stretch")

elif page == "Profitability drivers (ROA / ROE / NIM)":
    views_profit.render(CTX)

elif page == "Goal programming":
    views_gp.render(CTX)

elif page == "All class banks (14): peer comparison":
    views_allbanks.render(CTX)

# ==============================================================================================
# 8. Fundamentals & ML
# ==============================================================================================
elif page == "Machine learning & fundamentals":
    page_header("Machine learning and fundamentals",
                "Logistic regression, decision tree and random forest classify bank-years as above or below the average "
                "profitability outcome built in Part A.")
    ann = load_csv("bank_annual_with_outcomes.csv")
    ml_res = load_csv("ml_results_ln_vs_avg.csv")
    tab0, tab1, tab2 = st.tabs(["Model comparison: LR · DT · RF", "Annual fundamentals", "Notebook results: LN vs Average"])
    with tab0:
        views_ml.render_model_comparison(ann, BANKS)
    with tab1:
        metric = st.selectbox("Metric", ["Comp_Z", "ROA", "ROE", "NIM", "GNPA", "NNPA", "CRAR", "Cost-to-Income", "P/B"])
        fig = go.Figure()
        for b in BANKS:
            s_ = ann[ann.Bank == b]
            fig.add_scatter(x=s_["FY_End"], y=s_[metric], name=b, mode="lines+markers", line=dict(color=BANK_COLORS.get(b)), marker=dict(size=7))
        fig.update_layout(title=f"{metric} by bank and year", xaxis_title="Financial year ending (March)", hovermode="x unified")
        lat = ann[ann.FY_End == ann.FY_End.max()].set_index("Bank")[metric]
        first = ann[ann.FY_End == ann.FY_End.min()].set_index("Bank")[metric]
        chart(fig, [f"Latest year: highest {metric} {lat.idxmax()} ({lat.max():.3f}), lowest {lat.idxmin()} ({lat.min():.3f}).",
                    f"Cross-bank average moved from {first.mean():.3f} (FY{int(ann.FY_End.min())}) to {lat.mean():.3f} (FY{int(ann.FY_End.max())})."])
        hm = ann.pivot(index="Bank", columns="Fiscal Year", values="Target")
        fig = px.imshow(hm, text_auto=".0f", color_continuous_scale="RdYlGn", zmin=0, zmax=1,
                        title="Outcome flag: 1 = above average, 0 = below", aspect="auto").update_coloraxes(showscale=False)
        early = hm.iloc[:, :3].mean().mean()
        late = hm.iloc[:, -3:].mean().mean()
        chart(fig.update_layout(height=380), [f"Share of above-average bank-years: {early:.0%} in the first three years vs {late:.0%} in the last three.",
                                             ("Because the threshold is the pooled average of all years, improving profitability shows up as green "
                                              "spreading to the right." if late > early else "The share has not risen over time.")])
        latest = ann[ann["Fiscal Year"] == ann["Fiscal Year"].max()].set_index("Bank")
        st.subheader(f"Latest year ({ann['Fiscal Year'].max()})")
        st.dataframe(latest[["Total Assets", "Net Profit", "ROA", "ROE", "NIM", "GNPA", "CRAR", "P/B", "Comp_Z", "Target"]].round(3),
                     width="stretch")
    with tab2:
        tgt = st.radio("Target", sorted(ml_res["Target"].unique()), horizontal=True)
        m = ml_res[ml_res["Target"] == tgt]
        st.dataframe(m.set_index(["Method", "Model"]).style.format("{:.3f}", subset=["CV Accuracy", "CV AUC", "Unseen-bank Accuracy", "Baseline"]),
                     width="stretch")
        fig = px.bar(m, x="Model", y="CV AUC", color="Method", barmode="group", title="Cross-validated AUC (notebook)",
                     color_discrete_map={"LN": "#e5484d", "Avg": "#338ced"}).update_yaxes(range=[0, 1])
        chart(fig, [f"Best notebook CV AUC: {m.loc[m['CV AUC'].idxmax(), 'Model']} ({m['CV AUC'].max():.3f}, {m.loc[m['CV AUC'].idxmax(), 'Method']} method)."])
        fig = px.bar(m, x="Model", y="Unseen-bank Accuracy", color="Method", barmode="group", title="Accuracy on a bank the model never saw",
                     color_discrete_map={"LN": "#e5484d", "Avg": "#338ced"}).add_hline(y=float(m["Baseline"].iloc[0]), line_dash="dash").update_yaxes(range=[0, 1])
        chart(fig, [f"Dashed line = accuracy from always guessing the majority class ({float(m['Baseline'].iloc[0]):.0%}). All models beat it."
                    if (m["Unseen-bank Accuracy"] > m["Baseline"]).all() else "Dashed line = majority-class accuracy; not every model beats it.",
                    "LN and Average methods give almost the same results, so the choice of return method does not change the conclusion."])

# ==============================================================================================
# 6. Algo trading
# ==============================================================================================
elif page == "Algorithmic trading":
    page_header("Algorithmic trading: signals, back-test and benchmark comparison")
    st.markdown(
        "Long-only, one position per bank, cash earns 0. Signals are applied the **next day** (no look-ahead) and each position change "
        "costs the transaction cost. **Strategies:** MA crossover, RSI(14) 30/70, MACD(12,26,9), MA + RSI, MA + Volume "
        "(trend up and 5-day average volume above 20-day average). **Buy & hold** is the benchmark."
    )
    universe = st.radio("Stocks to trade", ["🏦 Project banks (6)", "🧺 Your own stocks (live from Yahoo Finance)"], horizontal=True,
                        key="algo_universe")
    U_px, U_vol, U_tick = px_all, vol_all, {b: live.BANK_TICKERS.get(b) for b in BANKS}
    if universe.startswith("🧺"):
        a_t = views_custom.stock_picker("algo", default=["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "FEDERALBNK.NS", "TCS.NS", "RELIANCE.NS"],
                                        max_n=10)
        if not a_t:
            st.warning("Select at least one stock.")
            st.stop()
        with st.spinner("Downloading prices from Yahoo Finance..."):
            c_, v_, m_, _ = live.fetch(tuple(a_t), "2019-01-01")
        if m_:
            st.warning(m_)
        c_ = live.clean(c_, min_obs=400)
        if c_.shape[1] == 0 or len(c_) < 400:
            st.error("Not enough price history could be downloaded from Yahoo Finance for these tickers (Yahoo may be unreachable "
                     "or rate-limiting this server). Showing the project banks instead.")
        else:
            nm = {t: live.label(t) for t in c_.columns}
            U_tick = {nm[t]: t for t in c_.columns}
            U_px = c_.rename(columns=nm)
            U_vol = v_.reindex(c_.index)[c_.columns].rename(columns=nm).ffill().fillna(0)
    U = list(U_px.columns)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    cost = st.sidebar.number_input("Transaction cost per trade", 0.0, 0.01, 0.001, 0.0005, format="%.4f")
    short_ma = st.sidebar.slider("Short MA", 5, 30, 10)
    long_ma = st.sidebar.slider("Long MA", 15, 100, 26)
    _opts = list(U_px.index.date[250:-120])
    _dflt = pd.Timestamp("2023-12-29").date()
    train_end = st.sidebar.select_slider("Train / test split", options=_opts, value=_dflt if _dflt in _opts else _opts[int(len(_opts) * 0.6)])
    if short_ma >= long_ma:
        st.warning("The short moving average should be shorter than the long one.")
    res, net = backtest(short_ma, long_ma, cost, str(train_end), rf, FULL, U_px, U_vol)
    net.index = pd.to_datetime(net.index)
    rows = []
    for b in U:
        tr = res[(res.Bank == b) & (res.Period == "Train") & (res.Strategy != "Buy & hold")].sort_values("Sharpe", ascending=False)
        pick = tr.iloc[0]["Strategy"]
        te = res[(res.Bank == b) & (res.Period == "Test")].set_index("Strategy")
        rows.append({"Bank": b, "Best on train": pick, "Train Sharpe": tr.iloc[0]["Sharpe"],
                     "Test Sharpe (strategy)": te.loc[pick, "Sharpe"], "Test Sharpe (buy & hold)": te.loc["Buy & hold", "Sharpe"],
                     "Test CAGR (strategy)": te.loc[pick, "CAGR"], "Test CAGR (buy & hold)": te.loc["Buy & hold", "CAGR"],
                     "Test trades": te.loc[pick, "Trades"],
                     "Beats buy & hold?": "Yes" if te.loc[pick, "Sharpe"] > te.loc["Buy & hold", "Sharpe"] else "No"})
    sel_tbl = pd.DataFrame(rows).set_index("Bank")
    test_net = net.loc[net.index > pd.Timestamp(train_end)]
    tabs = st.tabs(["📡 Live price monitor", "1 · Strategy selection (train → test)", "2 · Trading signals", "3 · Portfolio vs benchmark",
                    "4 · Notebook results"])
    with tabs[0]:
        views_custom.render_monitor(U_px, U_vol, U_tick, short_ma, long_ma, signals, rsi, macd, sel_tbl)
    tabs = tabs[1:]

    with tabs[0]:
        st.subheader("Choose the strategy on TRAIN data only, then judge it on TEST data")
        st.dataframe(sel_tbl.style.format({"Train Sharpe": "{:.2f}", "Test Sharpe (strategy)": "{:.2f}", "Test Sharpe (buy & hold)": "{:.2f}",
                                           "Test CAGR (strategy)": "{:.1%}", "Test CAGR (buy & hold)": "{:.1%}", "Test trades": "{:.0f}"}),
                     width="stretch")
        fig = go.Figure()
        fig.add_bar(x=sel_tbl.index, y=sel_tbl["Test Sharpe (strategy)"], name="Strategy picked on train", marker_color="#e5484d",
                    text=sel_tbl["Best on train"], textposition="outside")
        fig.add_bar(x=sel_tbl.index, y=sel_tbl["Test Sharpe (buy & hold)"], name="Buy & hold", marker_color="#338ced")
        fig.update_layout(barmode="group", title="Test-period Sharpe: selected rule vs buy & hold", yaxis_title="Sharpe ratio", height=500)
        nb = int((sel_tbl["Beats buy & hold?"] == "Yes").sum())
        chart(fig, [f"The rule picked on training data beats buy & hold out of sample for **{nb} of {len(sel_tbl)} banks**"
                    + (": " + ", ".join(sel_tbl.index[sel_tbl['Beats buy & hold?'] == 'Yes']) if nb else "") + ".",
                    f"Average test Sharpe: rules {sel_tbl['Test Sharpe (strategy)'].mean():.2f} vs buy & hold {sel_tbl['Test Sharpe (buy & hold)'].mean():.2f}.",
                    "A strategy that wins only in the training years is over-fitted; few test trades is weak evidence either way."])
        st.subheader("One bank in detail")
        bank = st.selectbox("Stock", U, key="algo_detail")
        detail = res[res.Bank == bank].pivot(index="Strategy", columns="Period", values=["Sharpe", "CAGR", "MaxDD", "Trades", "Win rate"])
        detail.columns = [f"{b} {a}" for a, b in detail.columns]
        cols = ["Train Sharpe", "Test Sharpe", "Test CAGR", "Test MaxDD", "Test Trades", "Test Win rate"]
        st.dataframe(detail[cols].style.format({"Train Sharpe": "{:.2f}", "Test Sharpe": "{:.2f}", "Test CAGR": "{:.1%}", "Test MaxDD": "{:.1%}",
                                                "Test Trades": "{:.0f}", "Test Win rate": "{:.0%}"}), width="stretch")
        strategies = [s for s in detail.index]
        pick = st.multiselect("Strategies to plot", strategies, default=[sel_tbl.loc[bank, "Best on train"], "Buy & hold"])
        curves = pd.DataFrame({s: (1 + test_net[f"{bank}|{s}"]).cumprod() for s in pick})
        if len(curves.columns):
            fig = go.Figure()
            _pal = iter(["#e5484d", "#00a888", "#d28e05", "#9887ef", "#e24d8b", "#e76624", "#0aac23"])
            for s_ in curves.columns:
                fig.add_scatter(x=curves.index, y=curves[s_], name=s_, line=dict(width=3 if s_ == "Buy & hold" else 2,
                                                                                 color="#338ced" if s_ == "Buy & hold" else next(_pal)))
            fig.update_layout(title=f"{bank}: test-period equity curves (start = 1)", yaxis_title="Growth of ₹1", hovermode="x unified")
            endv = curves.iloc[-1].sort_values(ascending=False)
            mdd_ = {s_: float((curves[s_] / curves[s_].cummax() - 1).min()) for s_ in curves.columns}
            chart(fig, [f"Growth of ₹1 over the test period: {', '.join(f'{k} ₹{v:.2f}' for k, v in endv.items())}.",
                        f"Maximum drawdown in the test period: {', '.join(f'{k} {v:.1%}' for k, v in mdd_.items())}. Rules move to cash "
                        "when their condition fails, so they can cut drawdowns but also miss part of strong rallies."])
        p, v = U_px[bank], U_vol[bank]
        sma_s, sma_l = p.rolling(short_ma).mean(), p.rolling(long_ma).mean()
        fig = go.Figure()
        fig.add_scatter(x=p.index, y=p, name="Close", line=dict(color=BANK_COLORS.get(bank, "#e5484d")))
        fig.add_scatter(x=sma_s.index, y=sma_s, name=f"MA{short_ma}", line=dict(color="#cbd5e1", width=1.2))
        fig.add_scatter(x=sma_l.index, y=sma_l, name=f"MA{long_ma}", line=dict(color="#94a3b8", width=1.2, dash="dot"))
        fig.add_vline(x=pd.Timestamp(train_end), line_dash="dash", annotation_text="train | test")
        add_events(fig, EVENTS, p.index[0], p.index[-1], bank=bank)
        fig.update_layout(title=f"{bank}: price, moving averages and events", height=520, hovermode="x unified")
        chart(fig, [f"Latest: MA{short_ma} is {'above' if sma_s.iloc[-1] > sma_l.iloc[-1] else 'below'} MA{long_ma}, so the MA-crossover "
                    f"rule is {'long' if sma_s.iloc[-1] > sma_l.iloc[-1] else 'in cash'}.",
                    "Compare crossover points with the event lines: a sharp news-driven reversal can trigger a crossover that is "
                    "quickly undone (a whipsaw), which costs transaction fees without adding return."])
        event_legend(fig)

    with tabs[1]:
        st.subheader("Current signals and signal history")
        latest_rows = []
        for b in U:
            sg = signals(U_px[b], U_vol[b], short_ma, long_ma)
            row = {"Bank": b}
            for nm, pos in sg.items():
                if nm == "Buy & hold":
                    continue
                chg = pos.diff().fillna(0)
                last_chg = chg[chg != 0].index.max() if (chg != 0).any() else pd.NaT
                row[nm] = ("🟢 LONG" if pos.iloc[-1] == 1 else "⚪ CASH") + (f" since {last_chg:%d-%b-%y}" if pd.notna(last_chg) else "")
            latest_rows.append(row)
        lt = pd.DataFrame(latest_rows).set_index("Bank")
        st.dataframe(lt, width="stretch")
        nlong = lt.apply(lambda c: c.str.startswith("🟢")).sum(axis=1)
        insight([f"Signals as of the last close ({U_px.index[-1]:%d %b %Y}); a position is executed at the next close.",
                 f"Most rules long: {nlong.idxmax()} ({int(nlong.max())} of {lt.shape[1]}); fewest: {nlong.idxmin()} ({int(nlong.min())}).",
                 "Agreement across rules (several 🟢 for the same bank) is a stronger trend signal than any single rule."],
                title="Reading the signal board")
        c = st.columns(2)
        bank_s = c[0].selectbox("Stock", U, key="sig_bank")
        strat = c[1].selectbox("Strategy", ["MA crossover", "RSI (30/70)", "MACD", "MA + RSI", "MA + Volume"], key="sig_strat")
        window = st.select_slider("Window", options=list(U_px.index.date),
                                  value=(U_px.index[max(0, len(U_px) - 500)].date(), U_px.index[-1].date()), key="sig_win")
        p = U_px[bank_s]
        sg = signals(p, U_vol[bank_s], short_ma, long_ma)[strat]
        ex = sg.shift(1).fillna(0)                               # executed position (next day)
        buys = ex[(ex.diff() == 1)].index
        sells = ex[(ex.diff() == -1)].index
        w0_, w1_ = pd.Timestamp(window[0]), pd.Timestamp(window[1])
        pw = p.loc[w0_:w1_]
        buys, sells = buys[(buys >= w0_) & (buys <= w1_)], sells[(sells >= w0_) & (sells <= w1_)]
        r_i, (m_line, m_sig) = rsi(p), macd(p)
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.55, 0.22, 0.23], vertical_spacing=0.08,
                            subplot_titles=(f"{bank_s}: {strat} trades (executed next day)", "RSI(14)", "MACD(12,26,9)"))
        fig.add_scatter(x=pw.index, y=pw, name="Close", line=dict(color=BANK_COLORS.get(bank_s, "#e5484d")), row=1, col=1)
        if "MA" in strat:
            fig.add_scatter(x=pw.index, y=p.rolling(short_ma).mean().loc[w0_:w1_], name=f"MA{short_ma}", line=dict(color="#cbd5e1", width=1), row=1, col=1)
            fig.add_scatter(x=pw.index, y=p.rolling(long_ma).mean().loc[w0_:w1_], name=f"MA{long_ma}", line=dict(color="#94a3b8", width=1, dash="dot"), row=1, col=1)
        fig.add_scatter(x=buys, y=p.loc[buys], mode="markers", name="Buy", marker=dict(symbol="triangle-up", size=12, color="#22c55e",
                                                                                         line=dict(color="#111b2e", width=1)), row=1, col=1)
        fig.add_scatter(x=sells, y=p.loc[sells], mode="markers", name="Sell", marker=dict(symbol="triangle-down", size=12, color="#ef4444",
                                                                                            line=dict(color="#111b2e", width=1)), row=1, col=1)
        fig.add_scatter(x=pw.index, y=r_i.loc[w0_:w1_], name="RSI", line=dict(color="#9887ef", width=1.3), row=2, col=1)
        for lvl in (30, 70):
            fig.add_hline(y=lvl, line_dash="dot", line_color=GREY, row=2, col=1)
        fig.add_scatter(x=pw.index, y=m_line.loc[w0_:w1_], name="MACD", line=dict(color="#338ced", width=1.3), row=3, col=1)
        fig.add_scatter(x=pw.index, y=m_sig.loc[w0_:w1_], name="Signal", line=dict(color="#e76624", width=1.3), row=3, col=1)
        fig.update_layout(height=760, hovermode="x unified")
        fig.update_yaxes(range=[0, 100], row=2, col=1)
        pos_net = (ex * p.pct_change()).loc[w0_:w1_]
        chart(fig, [f"{len(buys)} buys and {len(sells)} sells in the window; the rule was invested {ex.loc[w0_:w1_].mean():.0%} of the days.",
                    f"Strategy return in the window (before costs) {(1 + pos_net).prod() - 1:+.1%} vs buy & hold {pw.iloc[-1] / pw.iloc[0] - 1:+.1%}.",
                    f"Current RSI {r_i.iloc[-1]:.0f} ({'overbought' if r_i.iloc[-1] > 70 else 'oversold' if r_i.iloc[-1] < 30 else 'neutral zone'}); "
                    f"MACD is {'above' if m_line.iloc[-1] > m_sig.iloc[-1] else 'below'} its signal line."])

    with tabs[2]:
        st.subheader("Strategy portfolio vs equal-weight buy & hold benchmark (test period)")
        st.caption("Each stock's rule is the one chosen on training data. Portfolios hold the selected stocks in equal weight, rebalanced daily; "
                   "the benchmark holds the same banks with buy & hold (the Nifty Bank index is not in the project data).")
        port_r = {"Selected rules (chosen on train)": pd.concat([test_net[f"{b}|{sel_tbl.loc[b, 'Best on train']}"] for b in U], axis=1).mean(axis=1)}
        for s_ in ["MA crossover", "RSI (30/70)", "MACD", "MA + RSI", "MA + Volume"]:
            port_r[f"{s_} on all banks"] = pd.concat([test_net[f"{b}|{s_}"] for b in U], axis=1).mean(axis=1)
        bench = pd.concat([test_net[f"{b}|Buy & hold"] for b in U], axis=1).mean(axis=1)
        port_r["Benchmark: equal-weight buy & hold"] = bench
        mt = metrics_table(port_r, rf, bench=bench)
        show_k = st.multiselect("Portfolios to plot", list(port_r), default=["Selected rules (chosen on train)", "MA crossover on all banks",
                                                                              "Benchmark: equal-weight buy & hold"])
        eqp = pd.DataFrame({k: (1 + port_r[k]).cumprod() for k in show_k})
        pal = colors_for(list(port_r))
        fig = go.Figure()
        for k in eqp.columns:
            fig.add_scatter(x=eqp.index, y=eqp[k], name=k, line=dict(width=3 if k.startswith("Bench") else 2,
                                                                     color="#f1f5f9" if k.startswith("Bench") else pal[k]))
        add_events(fig, EVENTS, eqp.index[0], eqp.index[-1])
        fig.update_layout(title=f"Growth of ₹1 after {train_end}", yaxis_title="Value of ₹1", hovermode="x unified", height=520)
        sel_k = "Selected rules (chosen on train)"
        chart(fig, [f"Selected-rule portfolio: total return {mt.loc[sel_k, 'Total return']:.1%}, CAGR {mt.loc[sel_k, 'CAGR']:.1%}, Sharpe "
                    f"{mt.loc[sel_k, 'Sharpe']:.2f}; benchmark: {mt.loc['Benchmark: equal-weight buy & hold', 'Total return']:.1%}, CAGR "
                    f"{mt.loc['Benchmark: equal-weight buy & hold', 'CAGR']:.1%}, Sharpe {mt.loc['Benchmark: equal-weight buy & hold', 'Sharpe']:.2f}.",
                    f"Beta to the benchmark {mt.loc[sel_k, 'Beta']:.2f}: the rules carry {'less' if mt.loc[sel_k, 'Beta'] < 1 else 'more'} market exposure, "
                    f"with down-capture {mt.loc[sel_k, 'Down capture']:.2f} and up-capture {mt.loc[sel_k, 'Up capture']:.2f}.",
                    f"Jensen alpha {mt.loc[sel_k, 'Jensen alpha']:+.1%} and information ratio {mt.loc[sel_k, 'Information ratio']:.2f}: "
                    + ("the rules added risk-adjusted value after costs." if mt.loc[sel_k, "Jensen alpha"] > 0 else
                       "after costs the rules did not add risk-adjusted value over simply holding the banks.")])
        event_legend(fig)
        dd = pd.DataFrame({k: drawdown_series(port_r[k]) for k in show_k})
        fig = go.Figure()
        for k in dd.columns:
            fig.add_scatter(x=dd.index, y=dd[k], name=k, line=dict(color="#f1f5f9" if k.startswith("Bench") else pal[k], width=1.6))
        fig.update_layout(title="Drawdown of each portfolio", yaxis_tickformat=".0%", hovermode="x unified")
        chart(fig, [f"Maximum drawdown: {fmt_list(mt.loc[show_k, 'Max drawdown'].sort_values())}.",
                    "Timing rules earn their keep by cutting drawdowns; if they also trail in total return, the trade-off is lower "
                    "pain for lower gain."])
        st.markdown("**Risk-return metrics (test period, net of costs)**")
        st.dataframe(style_metrics(mt[["Total return", "CAGR", "Volatility", "Sharpe", "Sortino", "Max drawdown", "Calmar", "VaR 95% (1d)",
                                       "CVaR 95% (1d)", "Hit ratio", "Beta", "Jensen alpha", "Tracking error", "Information ratio",
                                       "Up capture", "Down capture"]]), width="stretch")
        st.caption("Hit ratio = share of days with a positive return. Up/down capture = average portfolio return on benchmark up/down days "
                   "divided by the benchmark's.")

    with tabs[3]:
        if universe.startswith("🧺"):
            st.info("Notebook results exist only for the six project banks.")
        elif (DATA / "algo_backtest_results.csv").exists():
            ab = load_csv("algo_backtest_results.csv", index_col=0)
            per = st.radio("Period", ["Out-of-sample", "Full"], horizontal=True, key="nb_period")
            piv = ab[ab.Period == per].pivot(index="Bank", columns="Strategy", values="Sharpe")
            piv = piv[[c for c in ["MA crossover", "RSI", "MACD", "MA + RSI", "Buy & hold"] if c in piv.columns]]
            st.markdown(f"**Sharpe ratio, {per.lower()} period (Part B notebook)**")
            st.dataframe(piv.style.format("{:.2f}").highlight_max(axis=1, color="rgba(34,197,94,0.30)"), width="stretch")
            long_ = piv.reset_index().melt(id_vars="Bank", var_name="Strategy", value_name="Sharpe")
            fig = px.bar(long_, x="Bank", y="Sharpe", color="Strategy", barmode="group",
                         title=f"Notebook back-test: Sharpe by strategy ({per.lower()})")
            rule = piv.drop(columns="Buy & hold")
            beat = pd.DataFrame({"Best rule": rule.idxmax(axis=1), "Rule Sharpe": rule.max(axis=1),
                                 "Buy & hold Sharpe": piv["Buy & hold"]})
            beat["Beats buy & hold?"] = np.where(beat["Rule Sharpe"] > beat["Buy & hold Sharpe"], "Yes", "No")
            chart(fig.update_layout(legend_title=""),
                  [f"Picking the best rule after seeing the {per.lower()} results, a rule beats buy & hold for "
                   f"{int((beat['Beats buy & hold?'] == 'Yes').sum())} of {len(beat)} banks — an optimistic count, because the choice "
                   "uses the same data it is judged on. The live table in tab 1 picks on train data only."])
            st.dataframe(beat.style.format({"Rule Sharpe": "{:.2f}", "Buy & hold Sharpe": "{:.2f}"}), width="stretch")
            st.dataframe(ab[ab.Period == per].drop(columns="Period").set_index(["Bank", "Strategy"])
                         .style.format({"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "Max DD": "{:.1%}",
                                        "Trades": "{:.0f}", "Win rate": "{:.0%}"}), width="stretch")
    st.caption("Limits: long-only, fixed parameters, no slippage or market-impact model, one market regime. "
               "Try setting the transaction cost to 0 in the sidebar to see how much costs matter.")

# ==============================================================================================
# 7. Scorecard
# ==============================================================================================
elif page == "Scorecard & recommendation":
    page_header("Scorecard: which bank to recommend?")
    sc = load_csv("scorecard.csv", index_col=0).copy()   # Nifty Bank beta and fundamentals come from the notebooks (fixed)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    r_sm = px_all.pct_change().dropna()
    live = pd.DataFrame(index=BANKS)
    live["Sharpe (buy&hold)"] = [(r_sm[b].mean() * TD - rf) / (r_sm[b].std() * np.sqrt(TD)) for b in BANKS]
    live["Max drawdown"] = [max_drawdown(r_sm[b]) for b in BANKS]
    bt, _ = backtest(10, 26, 0.001, "2023-12-29", rf, FULL, px_all, vol_all)
    oos = []
    for b in BANKS:   # strategy is picked on TRAIN data (up to 2023), its TEST Sharpe is used
        tr = bt[(bt.Bank == b) & (bt.Period == "Train") & (bt.Strategy != "Buy & hold")].sort_values("Sharpe", ascending=False)
        te = bt[(bt.Bank == b) & (bt.Period == "Test")].set_index("Strategy")
        oos.append(te.loc[tr.iloc[0]["Strategy"], "Sharpe"])
    live["Best-strategy OOS Sharpe"] = oos
    live["Max-Sharpe weight"] = optimise(r_sm.mean().values * TD, r_sm.cov().values * TD, rf, 1.0)[2]
    for c in live.columns:
        sc[c] = live[c]
    dlm_s, _, _, beta_exact = load_dlm()
    if beta_exact and "NiftyBank long-run" in dlm_s.columns:
        sc["Nifty Bank beta (long-run)"] = dlm_s["NiftyBank long-run"]
    beta_txt = ("Nifty Bank beta comes from the lag model for this period" if beta_exact
                else "Nifty Bank beta is the fixed Jan 2021 onward lag-model result")
    st.info(f"Price history in use: **{px_all.index[0].date()} to {px_all.index[-1].date()}**. Sharpe, max drawdown, strategy out-of-sample Sharpe "
            f"(strategy chosen on data up to 2023, judged after) and max-Sharpe weight are recomputed for this period. {beta_txt}; "
            "fundamentals are annual notebook results.")
    crit = [c for c in sc.columns if not c.startswith("Overall")]
    lower_better = ["Nifty Bank beta (long-run)"]
    st.caption("Each criterion is ranked 1 (best) to 6 and the ranks are averaged using the weights below. Set a weight to 0 to drop a "
               "criterion. 'Max-Sharpe weight' is derived from the same Sharpe ratios, so it double-counts risk-adjusted return.")
    wts = {}
    cols = st.columns(len(crit))
    for c, col in zip(crit, cols):
        wts[c] = col.number_input(c, 0.0, 5.0, 1.0, 0.5, key=c)
    if sum(wts.values()) == 0:
        st.warning("Give at least one criterion a weight above 0.")
        st.stop()
    ranks = pd.DataFrame({c: sc[c].rank(ascending=(c in lower_better)) for c in crit})
    score = sum(ranks[c] * w for c, w in wts.items()) / sum(wts.values())
    out = sc[crit].copy()
    out["Overall rank score (lower = better)"] = score
    out = out.sort_values("Overall rank score (lower = better)")
    st.dataframe(out.style.format("{:.3f}").highlight_min(subset=["Overall rank score (lower = better)"], color="rgba(34,197,94,0.30)"),
                 width="stretch")
    st.success(f"Top of this scorecard: **{out.index[0]}** (score {out.iloc[0, -1]:.2f}); runner-up: {out.index[1]} ({out.iloc[1, -1]:.2f}).")
    s_ = out["Overall rank score (lower = better)"]
    fig = go.Figure(go.Bar(x=s_.values, y=s_.index, orientation="h", marker_color=[BANK_COLORS.get(b, GREY) for b in s_.index],
                           text=[f"{v:.2f}" for v in s_.values], textposition="outside"))
    fig.update_layout(title="Overall rank score (lower = better)", yaxis=dict(autorange="reversed"), height=380, xaxis_title="Weighted average rank")
    rk = ranks.loc[out.index[0]]
    chart(fig, [f"**{out.index[0]}** leads, ranking best on: " + ", ".join(rk[rk == rk.min()].index) + ".",
                f"Gap to runner-up: {s_.iloc[1] - s_.iloc[0]:.2f} rank points — " +
                ("a near tie; test how the order changes with the weights." if s_.iloc[1] - s_.iloc[0] < 0.3 else "a clear lead."),
                f"Weakest overall: {out.index[-1]} ({s_.iloc[-1]:.2f})."])
    heat = ranks.loc[out.index]
    fig = px.imshow(heat, text_auto=".0f", color_continuous_scale="RdYlGn_r", zmin=1, zmax=6, aspect="auto",
                    title="Rank by criterion (1 = best)")
    chart(fig.update_layout(height=420, coloraxis_showscale=False),
          ["Green cells show where each bank is strongest. A bank that is green across market and fundamental columns is a robust "
           "recommendation; mixed colours mean the answer depends on what the investor values."])
    with st.expander("Notebook scorecard (Colab) for comparison"):
        nbsc = load_csv("scorecard.csv", index_col=0).sort_values("Overall rank score (lower = better)")
        st.dataframe(nbsc.style.format("{:.3f}"), width="stretch")
        st.caption("The notebook picks each bank's best strategy by its test-period Sharpe and includes the circular 'Max-Sharpe weight' criterion, "
                   "so it is slightly flattering to the rules.")
    st.caption("Treat a gap of less than about 0.3 between banks as a near tie and check how the order changes when you change the weights.")

elif page == "Portfolio analytics (stocks)":
    page_header("Portfolio analytics: choose your stocks", "Build a portfolio from any banks and other NSE companies with live prices, "
                "or review the course portfolio of 10 large-cap stocks.")
    pf_mode = st.radio("Portfolio", ["🧺 Build your own portfolio (live prices)", "📘 Course portfolio: 10 large-cap stocks (Excel data)"],
                       horizontal=True, index=1, key="pf_mode")
    if pf_mode.startswith("🧺"):
        views_custom.render_portfolio()
        st.stop()
    st.subheader("Course portfolio: 10 large-cap stocks")
    st.caption("Monthly closing prices, Aug 2021 to Jul 2026 (59 monthly returns). Simple monthly returns; annual return = monthly mean x 12, "
               "annual SD = monthly SD x sqrt(12). Risk-free rate is set in the sidebar. Risk, return and optimisation tabs are computed live "
               "from the prices (same method as the Colab notebook); the model and strategy tabs show results from the Excel workbook.")
    rf_a = st.sidebar.number_input("Risk-free rate (annual)", 0.0, 0.15, 0.058, 0.002, format="%.3f")
    rf_m = rf_a / 12
    IA = "iapm/"
    pm = load_csv(IA + "prices_monthly.csv", index_col=0, parse_dates=True)
    R = pm.pct_change().dropna()
    STK = list(R.columns)
    mu_m, cov_m = R.mean().values, R.cov().values
    t1, t2, t3, t4, t5 = st.tabs(["Risk & return", "Optimisation", "CAPM & factor models", "Strategies & rebalancing", "Report & code"])

    with t1:
        summ = pd.DataFrame({"Monthly mean": R.mean(), "Monthly SD": R.std(), "Annual return": R.mean() * 12,
                             "Annual SD": R.std() * np.sqrt(12)})
        summ["Sharpe (annual)"] = (summ["Annual return"] - rf_a) / summ["Annual SD"]
        st.subheader("Individual stocks")
        st.dataframe(summ.style.format("{:.4f}", subset=["Monthly mean", "Monthly SD"]).format("{:.2%}", subset=["Annual return", "Annual SD"])
                     .format("{:.2f}", subset=["Sharpe (annual)"]), width="stretch")
        best, worst = summ["Sharpe (annual)"].idxmax(), summ["Sharpe (annual)"].idxmin()
        st.caption(f"{int((summ['Annual return'] > 0).sum())} of {len(STK)} stocks have a positive annual return. Best risk-adjusted: "
                   f"**{best}** (Sharpe {summ.loc[best, 'Sharpe (annual)']:.2f}); weakest: **{worst}** ({summ.loc[worst, 'Sharpe (annual)']:.2f}).")
        cum = (1 + R).cumprod() - 1
        chart(px.line(cum, title="Cumulative returns (monthly compounding)").update_layout(legend_title="", yaxis_title="Cumulative return", yaxis_tickformat=".0%", hovermode="x unified"),
              [f"Best cumulative return: {cum.iloc[-1].idxmax()} ({cum.iloc[-1].max():+.0%}); worst: {cum.iloc[-1].idxmin()} ({cum.iloc[-1].min():+.0%}).",
               f"{int((cum.iloc[-1] > 0).sum())} of {len(STK)} stocks ended above their starting value."])
        wi = (1 + R).cumprod()
        dd = wi / wi.cummax() - 1
        chart(px.line(dd, title="Drawdown from previous peak").update_layout(legend_title="", yaxis_title="Drawdown", yaxis_tickformat=".0%", hovermode="x unified"),
              [f"Deepest drawdowns: {fmt_list(dd.min().sort_values().head(3))}.",
               f"Shallowest: {fmt_list(dd.min().sort_values(ascending=False).head(2))}."])
        st.subheader("Downside risk (95%, monthly)")
        alpha = 0.05
        down = pd.DataFrame(index=STK)
        down["Semi-deviation"] = R[R < 0].std()
        down["Historical VaR 95%"] = R.quantile(alpha)
        down["CVaR 95%"] = [R[c][R[c] <= R[c].quantile(alpha)].mean() for c in STK]
        down["Max drawdown"] = dd.min()
        st.dataframe(down.style.format("{:.2%}"), width="stretch")
        st.caption("CVaR is always worse than VaR; a big gap between them signals fat-tailed, crash-prone behaviour.")
        corr = R.corr().where(np.triu(np.ones((len(STK), len(STK)), dtype=bool), 1))
        pairs = corr.stack()
        chart(px.imshow(R.corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation of monthly returns",
                        aspect="auto").update_layout(height=560),
              [f"Average pairwise correlation {pairs.mean():.2f}. Most correlated pair: {pairs.idxmax()[0]} & {pairs.idxmax()[1]} ({pairs.max():.2f}); "
               f"least correlated: {pairs.idxmin()[0]} & {pairs.idxmin()[1]} ({pairs.min():.2f}).",
               "Low correlations across sectors are what make a 10-stock portfolio much less risky than its average member."])
        chart(px.box(R.melt(var_name="Stock", value_name="Monthly return"), x="Stock", y="Monthly return", title="Distribution of monthly returns")
              .update_layout(yaxis_tickformat=".0%"),
              [f"Widest spread (most volatile): {R.std().idxmax()} (monthly SD {R.std().max():.1%}); narrowest: {R.std().idxmin()} ({R.std().min():.1%}).",
               "Points beyond the whiskers are outlier months; stocks with many of them carry tail risk that SD alone understates."])
        dist = pd.DataFrame({"Mean": R.mean(), "SD": R.std(), "Variance": R.var(), "Skewness": R.skew(), "Excess kurtosis": R.kurt()})
        st.subheader("Distribution statistics (monthly)")
        st.dataframe(dist.style.format("{:.4f}"), width="stretch")

    with t2:
        n = len(STK)
        w0 = np.repeat(1 / n, n)
        bnds, cons = [(0, 1)] * n, [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        def _stats(w):
            r_, s_ = float(w @ mu_m), float(np.sqrt(w @ cov_m @ w))
            return r_, s_, (r_ - rf_m) / s_
        w_max = np.clip(minimize(lambda w: -_stats(w)[2], w0, bounds=bnds, constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500}).x, 0, 1)
        w_min = np.clip(minimize(lambda w: w @ cov_m @ w, w0, bounds=bnds, constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500}).x, 0, 1)
        w_max, w_min = w_max / w_max.sum(), w_min / w_min.sum()
        # random long-only portfolios (seed 42, as in the notebook)
        rw = np.random.RandomState(42).random_sample((10000, n))      # same draws as np.random.seed(42) + np.random.random() in the notebook
        rw /= rw.sum(axis=1, keepdims=True)
        rr, rs = rw @ mu_m, np.sqrt(np.einsum("ij,jk,ik->i", rw, cov_m, rw))
        rsh = (rr - rf_m) / rs
        bi = int(np.argmax(rsh))
        # efficient frontier
        tmin = float(w_min @ mu_m)
        targets = np.linspace(tmin, mu_m.max(), 40)
        fr, fw = [], []
        for t in targets:
            c2 = cons + [{"type": "eq", "fun": lambda w, t=t: w @ mu_m - t}]
            res = minimize(lambda w: w @ cov_m @ w, w_min, bounds=bnds, constraints=c2, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
            if res.success:
                fr.append((np.sqrt(res.x @ cov_m @ res.x), t)); fw.append(np.clip(res.x, 0, 1))
        fr = np.array(fr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rs, y=rr, mode="markers", name="10,000 random portfolios", opacity=0.45,
                                 marker=dict(size=4, color=rsh, colorscale="Viridis", showscale=True, colorbar=dict(title="Sharpe"))))
        fig.add_trace(go.Scatter(x=fr[:, 0], y=fr[:, 1], mode="lines", name="Efficient frontier", line=dict(color="red", width=3)))
        fig.add_trace(go.Scatter(x=[rs[bi]], y=[rr[bi]], mode="markers", name="Best random", marker=dict(size=13, symbol="triangle-up", color="#9887ef", line=dict(width=1, color="#f1f5f9"))))
        for nm, w, sym, col_ in [("Max Sharpe", w_max, "star", "#e5484d"), ("Min variance", w_min, "diamond", "#338ced")]:
            r_, s_, _ = _stats(w)
            fig.add_trace(go.Scatter(x=[s_], y=[r_], mode="markers", name=nm, marker=dict(size=15, symbol=sym, color=col_, line=dict(width=1, color="#f1f5f9"))))
        fig.add_trace(go.Scatter(x=R.std(), y=R.mean(), mode="markers+text", text=STK, textposition="top center", name="Single stocks", marker=dict(size=7, color="grey")))
        fig.update_layout(title="Risk vs return (monthly)", xaxis_title="Monthly SD", yaxis_title="Monthly return", xaxis_tickformat=".1%", yaxis_tickformat=".1%", height=560,
                          legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
        chart(fig, [f"Best random portfolio reaches a monthly Sharpe of {rsh[bi]:.3f}; the exact optimiser reaches {_stats(w_max)[2]:.3f}. "
                    "Random search shows the opportunity set; the exact optimiser gives the true efficient portfolios.",
                    "Single stocks (grey) sit inside the frontier: every one of them can be beaten on risk-return by a combination."])
        opt = pd.DataFrame({"Max Sharpe": w_max, "Min variance": w_min}, index=STK)
        ost = pd.DataFrame({nm: {"Annual return": _stats(w)[0] * 12, "Annual SD": _stats(w)[1] * np.sqrt(12),
                                 "Sharpe (annual)": (_stats(w)[0] * 12 - rf_a) / (_stats(w)[1] * np.sqrt(12))} for nm, w in [("Max Sharpe", w_max), ("Min variance", w_min)]}).T
        top = opt["Max Sharpe"].sort_values(ascending=False)
        chart(px.bar(opt[["Min variance", "Max Sharpe"]], barmode="group", title="Optimal portfolio weights",
                     color_discrete_map={"Min variance": "#338ced", "Max Sharpe": "#e5484d"})
              .update_layout(yaxis_tickformat=".0%", yaxis_title="Weight", legend_title="", xaxis_title=""),
              ["Max Sharpe concentrates in " + ", ".join(f"{k} ({v:.1%})" for k, v in top[top > 0.01].items()) +
               "; stocks with about 0 weight add little return per unit of risk. Min variance spreads across low-volatility, low-correlation stocks."])
        st.subheader("Statistics (annualised)")
        st.dataframe(ost.style.format("{:.2%}", subset=["Annual return", "Annual SD"]).format("{:.2f}", subset=["Sharpe (annual)"]), width="stretch")
        st.dataframe(opt.style.format("{:.1%}"), width="stretch")
        fwdf = pd.DataFrame(np.array(fw), columns=STK, index=np.round(fr[:, 0] * 100, 2))
        fwdf.index.name = "Monthly risk (%)"
        chart(px.area(fwdf, title="Efficient frontier: weight transition (low risk to high return)").update_layout(legend_title="", yaxis_title="Weight", yaxis_tickformat=".0%"),
              [f"Moving right along the frontier, weight shifts towards {fwdf.iloc[-1].idxmax()} (the highest-return stock); the low-risk end "
               f"is led by {fwdf.iloc[0].idxmax()}.",
               f"On average {float((fwdf > 0.01).sum(axis=1).mean()):.1f} of {len(STK)} stocks hold more than 1% along the frontier: "
               "mean-variance optimisation concentrates weight."])

    with t3:
        st.caption("Results from the Excel workbook (CAPM, Fama-French 3-factor and 5-factor regressions on monthly excess returns).")
        capm = load_csv(IA + "capm.csv")
        st.subheader("CAPM")
        st.dataframe(capm.set_index("Stock").style.format({c: "{:.3f}" for c in ["Beta"]}).format("{:.2%}", subset=["Actual return", "Risk-free", "Market return", "CAPM expected return", "Excess return", "Alpha"]), width="stretch")
        chart(px.bar(capm, x="Stock", y="Alpha", color="Verdict", title="CAPM alpha (annual): positive = underpriced",
                     color_discrete_map={"Underpriced": "#22c55e", "Overpriced": "#e5484d"}).update_layout(yaxis_tickformat=".0%"),
              [f"{int((capm['Verdict'] == 'Underpriced').sum())} of {len(capm)} stocks earned more than CAPM predicts (positive alpha). "
               f"Largest alpha: {capm.loc[capm['Alpha'].idxmax(), 'Stock']} ({capm['Alpha'].max():+.1%}); most negative: "
               f"{capm.loc[capm['Alpha'].idxmin(), 'Stock']} ({capm['Alpha'].min():+.1%})."])
        st.subheader("Fama-French 3-factor")
        st.dataframe(load_csv(IA + "ff3.csv").set_index("Stock").style.format("{:.3f}", subset=["RF", "Mkt-Rf beta", "SMB beta", "HML beta"])
                    .format("{:.2%}", subset=["Annual expected return", "Actual return", "Alpha"]).format("{:.4f}", subset=["Monthly expected"]), width="stretch")
        st.subheader("Fama-French 5-factor")
        st.dataframe(load_csv(IA + "ff5.csv").set_index("Stock").drop(columns=["Error"]).style.format("{:.3f}", subset=["Intercept", "Mkt-Rf beta", "SMB beta", "HML beta", "RMW beta", "CMA beta"])
                    .format("{:.2%}", subset=["Annual expected return", "Actual return", "Alpha"]).format("{:.4f}", subset=["Monthly expected"]), width="stretch")
        emh = load_csv(IA + "s3_emh.csv")
        chart(px.bar(emh.melt(id_vars="Stock", value_vars=["CAPM alpha", "FF3 alpha", "FF5 alpha"], var_name="Model", value_name="Alpha"),
                     x="Stock", y="Alpha", color="Model", barmode="group", title="Annual alpha by model").update_layout(yaxis_tickformat=".0%"),
              [f"Alpha changes sign across models for {int((np.sign(emh[['CAPM alpha', 'FF3 alpha', 'FF5 alpha']]).nunique(axis=1) > 1).sum())} of {len(emh)} stocks: "
               "'mispricing' depends on which risk factors are priced, so a single-model alpha is weak evidence."])
        st.subheader("Efficient-market check (|alpha| above 5% = anomaly)")
        st.dataframe(emh.set_index("Stock").style.format("{:.2%}", subset=["CAPM alpha", "FF3 alpha", "FF5 alpha", "Avg |alpha|"]), width="stretch")

    with t4:
        st.caption("Results from the Excel workbook: model-based keep/drop decision, rebalanced portfolios and strategy screens.")
        reb = load_csv(IA + "rebalance_decision.csv").set_index("Stock")
        st.subheader("Rebalancing decision")
        st.dataframe(reb.style.format("{:.2%}", subset=[c for c in reb.columns if c not in ("Undervalued votes", "Overvalued votes", "Decision")])
                     .map(lambda v: "background-color: rgba(34,197,94,0.30)" if v == "Keep" else ("background-color: rgba(239,68,68,0.30)" if v == "Drop" else "")), width="stretch")
        rp = load_csv(IA + "rebalance_portfolios.csv").set_index("Portfolio")
        st.dataframe(rp.style.format({"Return": "{:.2%}", "Rf": "{:.2%}", "SD": "{:.2%}", "Sharpe": "{:.2f}"}), width="stretch")
        st.subheader("Strategy screens")
        pa = load_csv(IA + "s3_passive_active.csv").set_index("Strategy")
        st.dataframe(pa.style.format({"Return": "{:.2%}", "Risk (SD)": "{:.2%}", "Sharpe": "{:.2f}"}), width="stretch")
        sty, fac = load_csv(IA + "s3_style.csv"), load_csv(IA + "s3_factor.csv")
        lv, mo, esg = load_csv(IA + "s3_lowvol.csv"), load_csv(IA + "s3_momentum.csv"), load_csv(IA + "s3_esg.csv")
        s_tabs = st.tabs(["Value / growth", "Factor", "Low volatility", "Momentum", "ESG", "Composite"])
        with s_tabs[0]:
            st.dataframe(sty.set_index("Stock").style.format({"HML beta (FF5)": "{:.3f}", "Actual return": "{:.2%}"}), width="stretch")
        with s_tabs[1]:
            st.dataframe(fac.set_index("Stock").style.format("{:.3f}", subset=["Size beta (SMB)", "Value beta (HML)", "Quality beta (RMW)", "Composite factor score"]), width="stretch")
        with s_tabs[2]:
            st.dataframe(lv.set_index("Stock").style.format({"Annual SD": "{:.2%}", "Annual return": "{:.2%}"}), width="stretch")
            sm_ = load_csv(IA + "s3_summary.csv").set_index("Item")
            st.caption("Low-vol group average return: " + str(sm_.loc["Avg. Return — Low-Vol group", "Value"])[:6] + "; high-vol group: " + str(sm_.loc["Avg. Return — High-Vol group", "Value"])[:7])
        with s_tabs[3]:
            st.dataframe(mo.set_index("Stock").style.format({"Trailing 6M return": "{:.2%}"}), width="stretch")
        with s_tabs[4]:
            st.dataframe(esg.set_index("Stock"), width="stretch")
            st.caption("ESG scores are an assumption made in the workbook, not data from a rating agency.")
        with s_tabs[5]:
            comp = load_csv(IA + "s3_composite.csv").set_index("Stock")
            st.dataframe(comp.style.format("{:.3f}", subset=["Factor score", "Low-vol score", "Momentum score", "Composite score"]).format("{:.1%}", subset=["Strategy weight"]), width="stretch")
            chart(px.bar(comp["Strategy weight"], title="Strategy-aligned portfolio weights").update_layout(yaxis_tickformat=".0%", yaxis_title="Weight", showlegend=False),
                  [f"Largest strategy weights: {fmt_list(comp['Strategy weight'].sort_values(ascending=False).head(3))}; the composite score "
                   "blends factor, low-volatility and momentum screens, so weights are far more even than max-Sharpe."])
            cmp_ = load_csv(IA + "s3_compare.csv").set_index("Metric")
            st.dataframe(cmp_.style.format("{:.3f}"), width="stretch")

    with t5:
        st.subheader("Report and code")
        st.write("The Word report has every chart with its interpretation (sections 1 to 15). The notebook is in the `notebooks` folder of the repository.")
        _doc = DATA / "iapm" / "Himesh_FA_Portfolio_Analysis.docx"
        if _doc.exists():
            st.download_button("Download the Word report", _doc.read_bytes(), file_name="Himesh_FA_Portfolio_Analysis.docx",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        st.download_button("Download monthly prices (CSV)", pm.to_csv().encode(), file_name="prices_monthly.csv", mime="text/csv")
        st.markdown("**Method:** simple monthly returns; historical mean and covariance; long-only, fully-invested portfolios; "
                    "max-Sharpe and minimum-variance solved with a constrained optimiser; 10,000 random portfolios (seed 42) for the opportunity set.")
