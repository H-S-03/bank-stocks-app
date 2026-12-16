"""Goal programming, solved as linear programmes with scipy's HiGHS solver.

Predictive GP (Charnes, Cooper & Ferguson 1955): fit a forecasting equation by minimising weighted deviations
    a + sum_j b_j x_ij + n_i - p_i = y_i,  n_i, p_i >= 0,  minimise sum(w_under * n_i + w_over * p_i)
With equal weights this is least-absolute-deviation regression; a larger over-prediction weight gives a deliberately
conservative forecast (useful when over-estimating profitability is the costlier mistake).

Prescriptive GP: choose long-only weights for the six banks that come as close as possible to several goals
(return, risk measured by mean absolute deviation, asset quality, capital, forecast profitability) subject to hard
constraints (fully invested, weight cap). Weighted or pre-emptive (lexicographic) priorities.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

TD = 252


# ----------------------------------------------------------------------------------------------
# Predictive goal programming
# ----------------------------------------------------------------------------------------------
def gp_regression(X, y, w_under=1.0, w_over=1.0):
    """Returns intercept and coefficients (on the columns of X as given)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    # variables: a+, a-, b+ (k), b- (k), n (n), p (n)   (free coefficients split into +/- parts)
    nv = 2 + 2 * k + 2 * n
    c = np.zeros(nv)
    c[2 + 2 * k: 2 + 2 * k + n] = w_under
    c[2 + 2 * k + n:] = w_over
    A = np.zeros((n, nv))
    A[:, 0], A[:, 1] = 1, -1
    A[:, 2:2 + k], A[:, 2 + k:2 + 2 * k] = X, -X
    A[:, 2 + 2 * k: 2 + 2 * k + n] = np.eye(n)
    A[:, 2 + 2 * k + n:] = -np.eye(n)
    res = linprog(c, A_eq=A, b_eq=y, bounds=[(0, None)] * nv, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    v = res.x
    return v[0] - v[1], v[2:2 + k] - v[2 + k:2 + 2 * k]


class GPForecaster:
    def __init__(self, w_under=1.0, w_over=1.0):
        self.w_under, self.w_over = w_under, w_over

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.cols, self.mu, self.sd = list(X.columns), X.mean(), X.std().replace(0, 1)
        self.a, self.b = gp_regression((X - self.mu) / self.sd, y, self.w_under, self.w_over)
        return self

    def predict(self, X):
        Z = (pd.DataFrame(X)[self.cols] - self.mu) / self.sd
        return self.a + Z.values @ self.b

    def coef_table(self):
        return pd.DataFrame({"Coefficient (per 1 SD)": self.b,
                             "Coefficient (per unit)": self.b / self.sd.values}, index=self.cols)


def next_year_panel(ann, feats, target="ROA"):
    """Rows: bank-year t with features at t and target at t+1 (next financial year)."""
    d = ann.sort_values(["Bank", "FY_End"]).copy()
    d = d[~((d["Bank"] == "AU Small Finance Bank") & (d["FY_End"] == 2017))]   # NBFC year, not comparable
    d[f"{target} next year"] = d.groupby("Bank")[target].shift(-1)
    d["Target year"] = d["FY_End"] + 1
    return d


# ----------------------------------------------------------------------------------------------
# Prescriptive goal programming (portfolio of the six banks)
# ----------------------------------------------------------------------------------------------
GOALS = {
    "Return": {"sense": ">=", "label": "Expected annual return"},
    "Risk (MAD)": {"sense": "<=", "label": "Annualised mean absolute deviation"},
    "GNPA": {"sense": "<=", "label": "Weighted gross NPA"},
    "CRAR": {"sense": ">=", "label": "Weighted capital adequacy (CRAR)"},
    "Forecast ROA": {"sense": ">=", "label": "Weighted forecast ROA (predictive GP)"},
}


def _build(R, attrs, targets, cap):
    """Common LP structure. Variables: w (n), u_t (T, MAD auxiliaries), then (neg, pos) deviation per goal."""
    T, n = R.shape
    mu = R.mean(axis=0)
    D = R - mu
    goals = list(targets)
    nv = n + T + 2 * len(goals)
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    # |D w| <= u_t  ->  D w - u <= 0 ; -D w - u <= 0
    for sgn in (1, -1):
        blk = np.zeros((T, nv))
        blk[:, :n] = sgn * D
        blk[:, n:n + T] = -np.eye(T)
        A_ub.append(blk); b_ub.append(np.zeros(T))
    row = np.zeros(nv); row[:n] = 1
    A_eq.append(row[None]); b_eq.append([1.0])
    gidx = {}
    for j, g in enumerate(goals):
        ineg, ipos = n + T + 2 * j, n + T + 2 * j + 1
        gidx[g] = (ineg, ipos)
        tgt = targets[g]
        scale = abs(tgt) if abs(tgt) > 1e-9 else 1.0     # normalised (percentage) deviations
        row = np.zeros(nv)
        if g == "Return":
            row[:n] = mu * TD / scale
        elif g == "Risk (MAD)":
            row[n:n + T] = np.sqrt(TD) / T / scale     # annualised MAD = mean|D w| * sqrt(252)
        else:
            row[:n] = attrs[g] / scale
        row[ineg], row[ipos] = 1, -1
        A_eq.append(row[None]); b_eq.append([tgt / scale])
    bounds = [(0, cap)] * n + [(0, None)] * T + [(0, None)] * (2 * len(goals))
    return (np.vstack(A_ub), np.concatenate(b_ub), np.vstack(A_eq), np.concatenate(b_eq), bounds, gidx, nv)


def _unwanted(g):
    """Index 0 = under-achievement (neg), 1 = over-achievement (pos). Penalise the side that misses the goal."""
    return 0 if GOALS[g]["sense"] == ">=" else 1


def solve_gp(R, attrs, targets, weights=None, priorities=None, cap=1.0):
    """R: T x n daily simple returns (numpy); attrs: dict goal -> n-vector; targets: dict goal -> value.
    weights: dict goal -> weight (weighted GP). priorities: dict goal -> level 1, 2, ... (pre-emptive GP)."""
    A_ub, b_ub, A_eq, b_eq, bounds, gidx, nv = _build(R, attrs, targets, cap)
    n = R.shape[1]
    if priorities:
        levels = sorted(set(priorities.values()))
        extra_A, extra_b = [], []
        x = None
        for lv in levels:
            c = np.zeros(nv)
            for g, p in priorities.items():
                if p == lv:
                    c[gidx[g][_unwanted(g)]] = 1.0
            res = linprog(c, A_ub=np.vstack([A_ub] + extra_A) if extra_A else A_ub,
                          b_ub=np.concatenate([b_ub] + extra_b) if extra_b else b_ub,
                          A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
            if not res.success:
                raise RuntimeError(res.message)
            x = res.x
            extra_A.append(c[None]); extra_b.append([res.fun + 1e-9])
    else:
        c = np.zeros(nv)
        for g, wgt in (weights or {}).items():
            c[gidx[g][_unwanted(g)]] = wgt
        c[n:n + R.shape[0]] += 1e-9   # tie-breaker: lower risk when goals are met
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(res.message)
        x = res.x
    w = np.clip(x[:n], 0, None)
    return w / w.sum()


def achieved(w, R, attrs):
    mu = R.mean(axis=0)
    out = {"Return": float(w @ mu * TD), "Risk (MAD)": float(np.abs((R - mu) @ w).mean() * np.sqrt(TD))}
    for g, a in attrs.items():
        out[g] = float(w @ a)
    return out
