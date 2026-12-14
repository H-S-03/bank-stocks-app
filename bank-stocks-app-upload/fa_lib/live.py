"""Live market data from Yahoo Finance (via yfinance), cached so each ticker is refreshed at most every few hours.

Every function fails soft: if Yahoo cannot be reached (no internet, rate limit, delisted ticker) it returns an empty
frame and an error message, and the caller falls back to the project CSV files.
"""
import datetime as dt

import pandas as pd
import streamlit as st

TTL = 6 * 3600   # seconds: prices are refreshed at most four times a day, so they update automatically every day

# The six project banks: NSE tickers used in the Part B notebook
BANK_TICKERS = {
    "Bank of Maharashtra": "MAHABANK.NS", "South Indian Bank": "SOUTHBANK.NS", "Punjab and Sindh Bank": "PSB.NS",
    "Federal Bank": "FEDERALBNK.NS", "IDBI Bank": "IDBI.NS", "AU Small Finance Bank": "AUBANK.NS",
}

# Selectable universe (NSE symbols). Users can also type any other Yahoo Finance ticker.
UNIVERSE = {
    "Banks": {
        "HDFC Bank": "HDFCBANK.NS", "ICICI Bank": "ICICIBANK.NS", "State Bank of India": "SBIN.NS",
        "Kotak Mahindra Bank": "KOTAKBANK.NS", "Axis Bank": "AXISBANK.NS", "IndusInd Bank": "INDUSINDBK.NS",
        "Bank of Baroda": "BANKBARODA.NS", "Punjab National Bank": "PNB.NS", "Canara Bank": "CANBK.NS",
        "Union Bank of India": "UNIONBANK.NS", "Indian Bank": "INDIANB.NS", "Bank of India": "BANKINDIA.NS",
        "IDFC First Bank": "IDFCFIRSTB.NS", "Bandhan Bank": "BANDHANBNK.NS", "Yes Bank": "YESBANK.NS",
        "RBL Bank": "RBLBANK.NS", "City Union Bank": "CUB.NS", "Karur Vysya Bank": "KARURVYSYA.NS",
        "Jammu & Kashmir Bank": "J&KBANK.NS", "Karnataka Bank": "KTKBANK.NS", "Dhanlaxmi Bank": "DHANBANK.NS",
        "Equitas Small Finance Bank": "EQUITASBNK.NS", "Ujjivan Small Finance Bank": "UJJIVANSFB.NS",
        **BANK_TICKERS,
    },
    "IT": {"TCS": "TCS.NS", "Infosys": "INFY.NS", "HCL Technologies": "HCLTECH.NS", "Wipro": "WIPRO.NS",
           "Tech Mahindra": "TECHM.NS"},
    "Energy & utilities": {"Reliance Industries": "RELIANCE.NS", "ONGC": "ONGC.NS", "NTPC": "NTPC.NS",
                           "Power Grid": "POWERGRID.NS", "Coal India": "COALINDIA.NS"},
    "Consumer": {"Hindustan Unilever": "HINDUNILVR.NS", "ITC": "ITC.NS", "Nestle India": "NESTLEIND.NS",
                 "Asian Paints": "ASIANPAINT.NS", "Titan": "TITAN.NS"},
    "Auto": {"Maruti Suzuki": "MARUTI.NS", "Mahindra & Mahindra": "M&M.NS", "Bajaj Auto": "BAJAJ-AUTO.NS",
             "Eicher Motors": "EICHERMOT.NS", "Hero MotoCorp": "HEROMOTOCO.NS"},
    "Financial services": {"Bajaj Finance": "BAJFINANCE.NS", "Bajaj Finserv": "BAJAJFINSV.NS",
                           "HDFC Life": "HDFCLIFE.NS", "SBI Life": "SBILIFE.NS"},
    "Industrials & materials": {"Larsen & Toubro": "LT.NS", "UltraTech Cement": "ULTRACEMCO.NS",
                                "Tata Steel": "TATASTEEL.NS", "JSW Steel": "JSWSTEEL.NS", "Adani Enterprises": "ADANIENT.NS"},
    "Healthcare & telecom": {"Sun Pharma": "SUNPHARMA.NS", "Apollo Hospitals": "APOLLOHOSP.NS",
                             "Dr Reddy's": "DRREDDY.NS", "Bharti Airtel": "BHARTIARTL.NS"},
}
NAME_OF = {t: n for grp in UNIVERSE.values() for n, t in grp.items()}
INDICES = {"Nifty 50": "^NSEI", "Nifty Bank": "^NSEBANK"}


def label(ticker):
    return NAME_OF.get(ticker, ticker)


def _download(tickers, start):
    """Raises on any failure, so failures are never cached (the next rerun tries again)."""
    import yfinance as yf
    raw = yf.download(list(tickers), start=start, auto_adjust=True, progress=False, threads=True, group_by="column")
    if raw is None or len(raw) == 0:
        raise RuntimeError("Yahoo Finance returned no data (it may be rate-limiting this server)")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
        vol = raw["Volume"].copy() if "Volume" in raw.columns.get_level_values(0) else None
    else:  # single ticker
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
        vol = raw[["Volume"]].rename(columns={"Volume": tickers[0]}) if "Volume" in raw.columns else None
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = close.dropna(how="all")
    if close.empty:
        raise RuntimeError("Yahoo Finance returned no prices")
    if vol is not None:
        vol.index = pd.to_datetime(vol.index).tz_localize(None)
        vol = vol.reindex(close.index)
    else:
        vol = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    return close, vol, dt.datetime.now(dt.timezone.utc)


@st.cache_data(ttl=TTL, show_spinner=False)
def _cached_daily(tickers, start):
    return _download(tickers, start)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_recent(tickers, start):
    return _download(tickers, start)


def _finish(tickers, res):
    close, vol, when = res
    missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
    close = close.drop(columns=[t for t in missing if t in close.columns])
    vol = vol.reindex(columns=close.columns)
    msg = f"No data for: {', '.join(missing)} (check the ticker)." if missing else None
    return close, vol, msg, when


def fetch(tickers, start="2021-01-01"):
    """Daily adjusted close and volume, cached for 6 hours. Returns (close, volume, message or None, fetched_at)."""
    tickers = tuple(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
    now = dt.datetime.now(dt.timezone.utc)
    if not tickers:
        return pd.DataFrame(), pd.DataFrame(), "No tickers selected.", now
    try:
        return _finish(tickers, _cached_daily(tickers, str(start)))
    except Exception as e:  # import error, network error, rate limit: not cached
        return pd.DataFrame(), pd.DataFrame(), f"Yahoo Finance could not be reached ({type(e).__name__}: {e}).", now


def fetch_monitor(tickers):
    """Last ~15 months of daily prices for the price monitor, refreshed every 15 minutes (the latest bar is the
    current session's price while the market is open)."""
    tickers = tuple(dict.fromkeys(tickers))
    start = (dt.date.today() - dt.timedelta(days=460)).isoformat()
    try:
        return _finish(tickers, _cached_recent(tickers, start))
    except Exception as e:
        return pd.DataFrame(), pd.DataFrame(), f"Yahoo Finance could not be reached ({type(e).__name__}: {e}).", dt.datetime.now(dt.timezone.utc)


def fetch_banks(start="2021-01-01"):
    """Six project banks from Yahoo, columns renamed to the bank names used everywhere in the app."""
    close, vol, msg, when = fetch(tuple(BANK_TICKERS.values()), start)
    inv = {v: k for k, v in BANK_TICKERS.items()}
    close, vol = close.rename(columns=inv), vol.rename(columns=inv)
    order = [b for b in BANK_TICKERS if b in close.columns]
    return close[order] if len(order) else close, vol[order] if len(order) else vol, msg, when


def clean(close, min_obs=120):
    """Keep tickers with enough history, align on common dates, forward-fill short gaps."""
    ok = [c for c in close.columns if close[c].count() >= min_obs]
    c = close[ok].ffill(limit=3)
    return c.dropna(how="any")


def refresh():
    _cached_daily.clear()
    _cached_recent.clear()
