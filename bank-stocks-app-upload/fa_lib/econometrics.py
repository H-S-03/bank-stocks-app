"""Unit-root tests and ARDL bounds testing (Pesaran, Shin & Smith 2001) on series that exist in the project data.

No external macro series are used: the macro file (Nifty Bank, USD/INR, crude, VIX) used in the Part B notebook is not
part of the repository, so the ARDL page works with bank log prices, a peer-bank index built from the other banks'
prices, and log trading volume."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.ardl import UECM, ardl_select_order
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore", message=".*date index.*")
warnings.filterwarnings("ignore", category=FutureWarning)


def peer_index(prices, bank, peers=None):
    """Equal-weighted, daily rebalanced index (start 100) of the other banks' simple returns."""
    peers = peers or [c for c in prices.columns if c != bank]
    r = prices[peers].pct_change().mean(axis=1).fillna(0)
    return 100 * (1 + r).cumprod()


def resample(df, freq):
    if freq == "Weekly":
        return df.resample("W-FRI").last().dropna()
    if freq == "Monthly":
        return df.resample("ME").last().dropna()
    return df.dropna()


def unit_root(s, alpha=0.05):
    """ADF (H0 unit root, lag by AIC, constant) and KPSS (H0 level-stationary)."""
    s = s.dropna()
    adf_stat, adf_p, lag, *_ = adfuller(s, autolag="AIC", regression="c")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k_stat, k_p, *_ = kpss(s, regression="c", nlags="auto")
    return {"ADF stat": adf_stat, "ADF p-value": adf_p, "ADF lags": lag, "KPSS stat": k_stat, "KPSS p-value": k_p,
            "ADF says": "Stationary" if adf_p < alpha else "Unit root",
            "KPSS says": "Stationary" if k_p >= alpha else "Non-stationary"}


def integration_order(s, alpha=0.05):
    """I(0), I(1) or I(2+) from ADF on level, first and second difference."""
    s = s.dropna()
    if adfuller(s, autolag="AIC")[1] < alpha:
        return "I(0)"
    if adfuller(s.diff().dropna(), autolag="AIC")[1] < alpha:
        return "I(1)"
    return "I(2) or higher"


def adf_table(series_dict, alpha=0.05):
    rows = []
    for name, s in series_dict.items():
        lv, d1 = unit_root(s, alpha), unit_root(s.diff(), alpha)
        rows.append({"Series": name, "Level ADF p": lv["ADF p-value"], "Level KPSS p": lv["KPSS p-value"],
                     "1st diff ADF p": d1["ADF p-value"], "1st diff KPSS p": d1["KPSS p-value"],
                     "Order of integration": integration_order(s, alpha)})
    return pd.DataFrame(rows).set_index("Series")


def _crit(bt, level):
    cv = bt.critical_values  # index = percentile (90, 95, 99, 99.9), columns lower / upper
    row = cv.loc[100 * (1 - level)]
    return float(row["lower"]), float(row["upper"])


def ardl_analysis(y, X, maxlag=6, ic="bic", trend="c", alpha=0.05):
    """Select ARDL(p, q1..qk) by information criterion, run the bounds F-test on the UECM and return short-run and
    long-run results. y: Series, X: DataFrame (levels, same index)."""
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    df.index = pd.RangeIndex(len(df))  # integer index avoids frequency warnings for trading-day data
    yy, XX = df["y"], df.drop(columns="y")
    sel = ardl_select_order(yy, maxlag, XX, maxlag, trend=trend, ic=ic)
    ar = sel.model.ar_lags or []
    p = int(max(ar)) if len(ar) else 0
    dl = sel.model.dl_lags or {}
    # a regressor the criterion leaves out entirely is reported as lag order 0 and kept in the ECM with one lag
    q = [int(max(dl[c])) if c in dl and len(dl[c]) else 0 for c in XX.columns]
    # the conditional ECM needs at least one lag of y and of each regressor
    p_u, q_u = max(1, p), [max(1, v) for v in q]
    uecm = UECM(yy, p_u, XX, dict(zip(XX.columns, q_u)), trend=trend).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    case = 3 if trend == "c" else 5
    bt = uecm.bounds_test(case=case)
    lo, hi = _crit(bt, alpha)
    F = float(bt.statistic)
    if F > hi:
        decision = "Cointegrated"
    elif F < lo:
        decision = "No level relationship"
    else:
        decision = "Inconclusive"
    # long-run coefficients: -beta_x / phi_y with delta-method standard errors
    prm, cov = uecm.params, uecm.cov_params()
    phi = prm["y.L1"]
    lr_rows = []
    for c in XX.columns:
        b = prm[f"{c}.L1"]
        theta = -b / phi
        g = np.zeros(len(prm))
        idx = list(prm.index)
        g[idx.index(f"{c}.L1")] = -1 / phi
        g[idx.index("y.L1")] = b / phi ** 2
        se = float(np.sqrt(g @ cov.values @ g))
        z = theta / se if se > 0 else np.nan
        from scipy.stats import norm
        lr_rows.append({"Regressor": c, "Long-run coefficient": theta, "Std. error": se, "z": z,
                        "p-value": 2 * (1 - norm.cdf(abs(z)))})
    lr = pd.DataFrame(lr_rows).set_index("Regressor")
    # short-run dynamics (differenced terms of the UECM)
    sr = pd.DataFrame({"Coefficient": prm, "Std. error": uecm.bse, "p-value": uecm.pvalues})
    sr = sr[[i.startswith("D.") for i in sr.index]]
    ect = {"coef": phi, "se": float(uecm.bse["y.L1"]), "p": float(uecm.pvalues["y.L1"])}
    ect["half_life"] = np.log(0.5) / np.log(1 + phi) if -1 < phi < 0 else np.nan
    # diagnostics on the UECM residuals (OLS refit for the LM tests)
    # uecm.model._x / _y are the aligned regression design (same params as the UECM fit)
    ols = sm.OLS(np.asarray(uecm.model._y), np.asarray(uecm.model._x)).fit()
    bg = acorr_breusch_godfrey(ols, nlags=5)
    bp = het_breuschpagan(ols.resid, ols.model.exog)
    jb = jarque_bera(ols.resid)
    diag = pd.DataFrame({"Test": ["Breusch-Godfrey LM (5 lags)", "Breusch-Pagan", "Jarque-Bera"],
                         "Null hypothesis": ["No serial correlation", "Homoskedastic errors", "Normal errors"],
                         "p-value": [bg[1], bp[1], jb[1]]})
    diag["Result (5%)"] = np.where(diag["p-value"] < 0.05, "Rejected", "Not rejected")
    sd = {"Selected order": f"ARDL({p}, {', '.join(map(str, q))})", "UECM order": f"ARDL({p_u}, {', '.join(map(str, q_u))})",
          "F-statistic": F, "I(0) bound": lo, "I(1) bound": hi, "Decision": decision,
          "p-value I(0)": float(bt.pvalue["lower"]), "p-value I(1)": float(bt.pvalue["upper"]),
          "Case": case, "n": int(uecm.nobs), "Adj R2": float(uecm.rsquared_adj) if hasattr(uecm, "rsquared_adj") else np.nan,
          "crit": bt.critical_values}
    return {"summary": sd, "long_run": lr, "short_run": sr, "ect": ect, "diag": diag, "uecm": uecm}


def short_run_only(y, X, lags=2):
    """When there is no level relationship: regression in first differences (short-run elasticities only)."""
    d = pd.concat([y.diff().rename("dy"), X.diff()], axis=1)
    cols = {}
    for c in X.columns:
        for k in range(lags + 1):
            cols[f"D.{c}.L{k}"] = d[c].shift(k)
    cols["D.y.L1"] = d["dy"].shift(1)
    Z = sm.add_constant(pd.DataFrame(cols)).dropna()
    res = sm.OLS(d["dy"].loc[Z.index], Z).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    out = pd.DataFrame({"Coefficient": res.params, "Std. error": res.bse, "p-value": res.pvalues}).drop(index="const")
    return out, res
