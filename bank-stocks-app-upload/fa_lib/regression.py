"""Variable selection for three profitability models: ROA, ROE and NIM as separate dependent variables.

Panel of 6 banks x FY2016-17..FY2025-26. AU's FY2016-17 (NBFC year) is excluded because its ROA/ROE/NIM are not
bank-comparable (Part A data note). ROA, ROE and NIM are never used to explain each other (ROE = ROA x leverage is
an identity), and market variables (P/B, market cap, stock return) are excluded because they respond to profits.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

CANDIDATES = {
    "GNPA": "Gross NPA ratio (asset quality)",
    "NNPA": "Net NPA ratio (asset quality after provisions)",
    "CRAR": "Capital to risk-weighted assets",
    "CET1": "Common equity tier-1 ratio",
    "Cost-to-Income": "Operating efficiency (lower = more efficient)",
    "Loan-to-Deposit": "Credit deployment",
    "LCR": "Liquidity coverage ratio",
    "ln(Total Assets)": "Bank size",
    "Advances growth": "YoY growth in gross advances",
    "Deposit growth": "YoY growth in total deposits",
    "Fraud amount / assets": "Fraud amount as a share of total assets",
}
DEPENDENTS = ["ROA", "ROE", "NIM"]


def prepare(ann, winsor_roe=True):
    d = ann.copy().sort_values(["Bank", "FY_End"])
    d["ln(Total Assets)"] = np.log(d["Total Assets"])
    d["Advances growth"] = d.groupby("Bank")["Gross Advances"].pct_change()
    d["Deposit growth"] = d.groupby("Bank")["Total Deposits"].pct_change()
    d["Fraud amount / assets"] = d["Fraud Amount"] / d["Total Assets"]
    if "Exclude from models" in d.columns:     # 14-bank file: NBFC / SFB transition years flagged at build time
        d["NBFC year"] = d["Exclude from models"].astype(bool)
    else:
        d["NBFC year"] = (d["Bank"] == "AU Small Finance Bank") & (d["FY_End"] == 2017)
    d["ROE_raw"] = d["ROE"]
    if winsor_roe:
        lo, hi = d["ROE"].quantile(0.05), d["ROE"].quantile(0.95)
        d["ROE"] = d["ROE"].clip(lo, hi)
    d["NIM"] = d["NIM_valid"]
    return d[~d["NBFC year"]].reset_index(drop=True)


def design(d, dep, cands, lag=False, fe=False):
    x = d.copy()
    if lag:
        x[cands] = x.groupby("Bank")[cands].shift(1)
    x = x.dropna(subset=[dep] + cands)
    X = x[cands].astype(float)
    if fe:
        X = pd.concat([X, pd.get_dummies(x["Bank"], prefix="FE", drop_first=True, dtype=float)], axis=1)
    return x, X, x[dep].astype(float)


def vif(X):
    Xc = sm.add_constant(X)
    return pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=X.columns)


def vif_screen(X, limit=10.0):
    """Drop the variable with the largest VIF until all are below the limit. Returns kept columns and a log."""
    cols, log = list(X.columns), []
    while len(cols) > 2:
        v = vif(X[cols])
        if v.max() <= limit:
            break
        drop = v.idxmax()
        log.append(f"Dropped **{drop}** (VIF {v.max():.1f})")
        cols.remove(drop)
    return cols, log


def fit(y, X, cov="HC3", groups=None):
    Xc = sm.add_constant(X)
    if cov == "Cluster (bank)" and groups is not None:
        return sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    return sm.OLS(y, Xc).fit(cov_type="HC3")


def backward(y, X, alpha=0.10, keep=(), cov="HC3", groups=None):
    cols, log = list(X.columns), []
    while True:
        res = fit(y, X[cols], cov, groups)
        p = res.pvalues.drop("const").drop([k for k in keep if k in res.pvalues], errors="ignore")
        if len(p) == 0 or p.max() <= alpha or len(cols) <= 1:
            return cols, log
        worst = p.idxmax()
        log.append(f"Removed **{worst}** (p = {p.max():.3f})")
        cols.remove(worst)


def stepwise_aic(y, X, keep=()):
    cols, log = list(keep), []
    remaining = [c for c in X.columns if c not in cols]
    best = sm.OLS(y, sm.add_constant(X[cols]) if cols else np.ones((len(y), 1))).fit().aic
    improved = True
    while improved:
        improved = False
        trials = []
        for c in remaining:                      # forward step
            trials.append((sm.OLS(y, sm.add_constant(X[cols + [c]])).fit().aic, "add", c))
        for c in [c for c in cols if c not in keep]:   # backward step
            rest = [k for k in cols if k != c]
            a = sm.OLS(y, sm.add_constant(X[rest]) if rest else np.ones((len(y), 1))).fit().aic
            trials.append((a, "drop", c))
        if trials:
            a, act, c = min(trials)
            if a < best - 1e-9:
                best, improved = a, True
                if act == "add":
                    cols.append(c); remaining.remove(c)
                else:
                    cols.remove(c); remaining.append(c)
                log.append(f"{'Added' if act == 'add' else 'Dropped'} **{c}** (AIC {a:.1f})")
    return cols, log


def lasso_select(y, X, seed=0):
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X)
    m = LassoCV(cv=KFold(5, shuffle=True, random_state=seed), random_state=seed, max_iter=50000).fit(Z, y)
    coef = pd.Series(m.coef_, index=X.columns)
    cols = list(coef[coef.abs() > 1e-10].index)
    return cols, [f"LASSO penalty chosen by 5-fold CV: alpha = {m.alpha_:.5f}; kept {len(cols)} of {X.shape[1]}"], coef


def diagnostics(res, X):
    bp = het_breuschpagan(res.resid, sm.add_constant(X))
    jb = jarque_bera(res.resid)
    rows = [("Breusch-Pagan (heteroskedasticity)", bp[1]), ("Jarque-Bera (normal residuals)", jb[1])]
    try:
        ols = sm.OLS(res.model.endog, res.model.exog).fit()
        rows.append(("Ramsey RESET (functional form)", float(linear_reset(ols, power=2, use_f=True).pvalue)))
    except Exception:
        pass
    t = pd.DataFrame(rows, columns=["Test", "p-value"])
    t["Result (5%)"] = np.where(t["p-value"] < 0.05, "Problem flagged", "OK")
    return t


def lobo_rmse(d, dep, cols, fe=False, lag=False, rows=None):
    """Leave-one-bank-out prediction error vs a mean-only baseline (bank FE cannot be used for an unseen bank).
    rows: optional index of the estimation sample, so the check uses the same observations as the model."""
    x, X, y = design(d, dep, cols, lag=lag, fe=False)
    if rows is not None:
        m = x.index.isin(rows)
        x, X, y = x[m], X[m], y[m]
    err, base = [], []
    for b in x["Bank"].unique():
        tr, te = x["Bank"] != b, x["Bank"] == b
        if tr.sum() <= len(cols) + 2:
            continue
        m = sm.OLS(y[tr], sm.add_constant(X[tr], has_constant="add")).fit()
        pred = m.predict(sm.add_constant(X[te], has_constant="add"))
        err.append((y[te] - pred) ** 2); base.append((y[te] - y[tr].mean()) ** 2)
    return float(np.sqrt(pd.concat(err).mean())), float(np.sqrt(pd.concat(base).mean()))


def standardised(res, X, y):
    sd_x, sd_y = X.std(), y.std()
    b = res.params.drop("const")
    ci = res.conf_int().drop("const")
    cols = [c for c in b.index if not c.startswith("FE_")]
    return pd.DataFrame({"Std. beta": b[cols] * sd_x[cols] / sd_y, "lo": ci.loc[cols, 0] * sd_x[cols] / sd_y,
                         "hi": ci.loc[cols, 1] * sd_x[cols] / sd_y, "p-value": res.pvalues[cols]})
