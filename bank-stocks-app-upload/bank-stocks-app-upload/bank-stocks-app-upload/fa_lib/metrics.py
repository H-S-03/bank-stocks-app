"""Risk-return metrics for daily return series (simple returns)."""
import numpy as np
import pandas as pd

TD = 252


def max_drawdown(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def drawdown_series(r):
    eq = (1 + r).cumprod()
    return eq / eq.cummax() - 1


def full_metrics(r, rf=0.065, bench=None):
    """r, bench: daily simple returns. Returns a dict of annualised risk-return metrics.
    Beta / alpha / tracking error / information ratio / capture ratios need a benchmark."""
    r = r.dropna()
    if len(r) < 30:
        return {}
    n = len(r)
    cagr = (1 + r).prod() ** (TD / n) - 1
    vol = r.std() * np.sqrt(TD)
    rf_d = (1 + rf) ** (1 / TD) - 1
    downside = np.sqrt(np.mean(np.minimum(r - rf_d, 0) ** 2)) * np.sqrt(TD)
    mdd = max_drawdown(r)
    q = r.quantile(0.05)
    out = {"CAGR": cagr, "Volatility": vol, "Sharpe": (cagr - rf) / vol if vol > 0 else np.nan,
           "Sortino": (cagr - rf) / downside if downside > 0 else np.nan,
           "Max drawdown": mdd, "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
           "VaR 95% (1d)": -q, "CVaR 95% (1d)": -r[r <= q].mean(),
           "Hit ratio": float((r > 0).mean()), "Total return": float((1 + r).prod() - 1)}
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        rr = r.loc[b.index]
        if len(b) > 30 and b.var() > 0:
            beta = np.cov(rr, b)[0, 1] / b.var()
            b_cagr = (1 + b).prod() ** (TD / len(b)) - 1
            active = rr - b
            te = active.std() * np.sqrt(TD)
            up, dn = b > 0, b < 0
            out.update({
                "Beta": beta,
                "Jensen alpha": cagr - (rf + beta * (b_cagr - rf)),
                "Tracking error": te,
                "Information ratio": (cagr - b_cagr) / te if te > 0 else np.nan,
                "Up capture": rr[up].mean() / b[up].mean() if up.any() else np.nan,
                "Down capture": rr[dn].mean() / b[dn].mean() if dn.any() else np.nan,
                "Correlation": float(np.corrcoef(rr, b)[0, 1]),
            })
    return out


PCT = ["CAGR", "Volatility", "Max drawdown", "VaR 95% (1d)", "CVaR 95% (1d)", "Hit ratio", "Total return",
       "Jensen alpha", "Tracking error"]
RATIO = ["Sharpe", "Sortino", "Calmar", "Beta", "Information ratio", "Up capture", "Down capture", "Correlation"]


def metrics_table(series_dict, rf, bench=None):
    df = pd.DataFrame({k: full_metrics(v, rf, bench) for k, v in series_dict.items()}).T
    return df


def style_metrics(df):
    fmt = {c: "{:.2%}" for c in df.columns if c in PCT}
    fmt.update({c: "{:.2f}" for c in df.columns if c in RATIO})
    return df.style.format(fmt, na_rep="-")
