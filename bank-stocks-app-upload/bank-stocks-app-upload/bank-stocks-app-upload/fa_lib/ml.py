"""Logistic regression vs decision tree vs random forest on the Part A annual bank data (0/1 outcome).

Leakage controls
* Scaling sits inside the sklearn pipeline, so it is fitted on training folds only.
* ROA, ROE, NIM build the target and are never features; market cap (and P/B for the MCap target) are excluded.
* The Youden threshold is chosen INSIDE each training fold (inner CV) and only then applied to the held-out fold,
  so sensitivity / specificity at the Youden cut-off are honest out-of-sample numbers.
* Temporal hold-out rebuilds the Z-composite target with training-year statistics only.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = ["Cost-to-Income", "GNPA", "NNPA", "CRAR", "CET1", "Loan-to-Deposit", "LCR", "P/B", "Fraud Cases",
        "Customer Complaints"]
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest"]


def models(n_trees=300, impute=False):
    """Same specifications as the Part A notebook (RF trees reduced from 400 to keep the app responsive).
    impute=True (14-bank sample) adds a median imputer as the first pipeline step, so missing feature values are
    filled with training-fold medians only (no leakage)."""
    from sklearn.impute import SimpleImputer
    pre = [SimpleImputer(strategy="median")] if impute else []
    return {
        "Logistic Regression": make_pipeline(*pre, StandardScaler(), LogisticRegression(max_iter=3000)),
        "Decision Tree": make_pipeline(*pre, DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=123)),
        "Random Forest": make_pipeline(*pre, RandomForestClassifier(n_estimators=n_trees, max_depth=4, min_samples_leaf=3,
                                                                    random_state=123, n_jobs=-1)),
    }


def features(target, method):
    return [f for f in BASE if not (target == "MCap" and f == "P/B")] + [f"Return_{method}", f"Vol_{method}"]


def build(df, target, method, impute=False):
    feats = features(target, method)
    if "Exclude from models" in df.columns:
        df = df[~df["Exclude from models"].astype(bool)]
    if impute:   # keep rows with some missing features; drop rows where more than a third of features are missing
        x = df.dropna(subset=[f"Outcome_{target}"])
        x = x[x[feats].isna().mean(axis=1) <= 1 / 3].copy()
    else:
        x = df.dropna(subset=feats + [f"Outcome_{target}"]).copy()
    return x, feats


def z_target(df, train_mask):
    """Rebuild the Z composite (ROA, winsorised ROE, NIM) with training-period statistics only."""
    tr = df[train_mask]
    lo, hi = tr["ROE"].quantile(0.05), tr["ROE"].quantile(0.95)
    roe = df["ROE"].clip(lo, hi)
    parts = []
    for s, ref in [(df["ROA"], tr["ROA"]), (roe, roe[train_mask]), (df["NIM_valid"], tr["NIM_valid"])]:
        parts.append((s - ref.mean()) / ref.std())
    comp = pd.concat(parts, axis=1).mean(axis=1)
    return (comp > comp[train_mask].mean()).astype(int)


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(min(max(thr[k], 0.0), 1.0))


def _inner_threshold(model, X, y, seed):
    k = int(min(3, np.bincount(y).min()))
    if k < 2:
        return 0.5
    inner = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    p = np.zeros(len(y))
    for a, b in inner.split(X, y):
        m = clone(model).fit(X[a], y[a])
        p[b] = m.predict_proba(X[b])[:, 1]
    return youden_threshold(y, p)


def _fold_loop(model, X, y, splits, seed):
    """Out-of-fold probabilities and Youden-threshold predictions for one set of splits."""
    prob = np.full(len(y), np.nan)
    pred_y = np.full(len(y), -1)
    thr_used = []
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            continue
        m = clone(model).fit(X[tr], y[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
        t = _inner_threshold(model, X[tr], y[tr], seed)
        thr_used.append(t)
        pred_y[te] = (prob[te] >= t).astype(int)
    return prob, pred_y, thr_used


def evaluate(df, target="Z", method="LN", scheme="Repeated stratified 5-fold CV", repeats=3, n_trees=300,
             test_from=2024, impute=False, model_set=None):
    """Returns dict with per-model out-of-sample probabilities, Youden predictions and the evaluation frame."""
    data, feats = build(df, target, method, impute)
    data = data.reset_index(drop=True)
    X = data[feats].values.astype(float)
    if scheme.startswith("Temporal"):
        train_mask = data["FY_End"] < test_from
        y = z_target(data, train_mask).values if target == "Z" else data[f"Outcome_{target}"].astype(int).values
    else:
        y = data[f"Outcome_{target}"].astype(int).values
    out = {"data": data, "feats": feats, "y": y, "models": {}}
    for name, mdl in (model_set if model_set is not None else models(n_trees, impute)).items():
        if scheme.startswith("Repeated"):
            probs, preds, thrs = [], [], []
            for rep in range(repeats):
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=88 + rep)
                p_, d_, t_ = _fold_loop(mdl, X, y, list(skf.split(X, y)), 88 + rep)
                probs.append(p_); preds.append(d_); thrs += t_
            prob = np.mean(probs, axis=0)
            rep_preds = preds
        elif scheme.startswith("Leave-one-bank"):
            groups = data["Bank"].values
            prob, d_, thrs = _fold_loop(mdl, X, y, list(LeaveOneGroupOut().split(X, y, groups)), 88)
            rep_preds = [d_]
        else:  # temporal hold-out
            tr = np.where(data["FY_End"] < test_from)[0]
            te = np.where(data["FY_End"] >= test_from)[0]
            prob, d_, thrs = _fold_loop(mdl, X, y, [(tr, te)], 88)
            rep_preds = [d_]
        out["models"][name] = {"prob": prob, "rep_preds": rep_preds, "thresholds": thrs}
    out["eval_mask"] = ~np.isnan(next(iter(out["models"].values()))["prob"])
    return out


def cls_metrics(y, pred, prob=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    m = {"Accuracy": (tp + tn) / len(y), "Balanced accuracy": np.nanmean([sens, spec]),
         "Sensitivity (TPR)": sens, "Specificity (TNR)": spec,
         "Precision (PPV)": tp / (tp + fp) if tp + fp else np.nan, "NPV": tn / (tn + fn) if tn + fn else np.nan,
         "F1": f1_score(y, pred, zero_division=0), "Youden's J": sens + spec - 1, "MCC": matthews_corrcoef(y, pred),
         "TP": tp, "FP": fp, "TN": tn, "FN": fn}
    if prob is not None and len(np.unique(y)) == 2:
        m.update({"ROC-AUC": roc_auc_score(y, prob), "PR-AUC (avg precision)": average_precision_score(y, prob),
                  "Brier score": brier_score_loss(y, prob)})
    return m


def summary_table(res, threshold_mode="Youden (chosen inside training folds)"):
    rows = {}
    mask = res["eval_mask"]
    y = res["y"][mask]
    for name, r in res["models"].items():
        prob = r["prob"][mask]
        if threshold_mode.startswith("Youden"):
            ms = []
            for pr in r["rep_preds"]:
                ok = pr[mask] >= 0
                ms.append(cls_metrics(y[ok], pr[mask][ok]))
            m = pd.DataFrame(ms).mean().to_dict()
            m.update({k: v for k, v in cls_metrics(y, (prob >= 0.5).astype(int), prob).items()
                      if k in ("ROC-AUC", "PR-AUC (avg precision)", "Brier score")})
            m["Threshold"] = float(np.mean(r["thresholds"])) if r["thresholds"] else np.nan
        else:
            m = cls_metrics(y, (prob >= 0.5).astype(int), prob)
            m["Threshold"] = 0.5
        rows[name] = m
    cols = ["ROC-AUC", "PR-AUC (avg precision)", "Accuracy", "Balanced accuracy", "Sensitivity (TPR)",
            "Specificity (TNR)", "Precision (PPV)", "NPV", "F1", "Youden's J", "MCC", "Brier score", "Threshold",
            "TP", "FP", "TN", "FN"]
    t = pd.DataFrame(rows).T
    return t[[c for c in cols if c in t.columns]]


def curves(res):
    mask = res["eval_mask"]
    y = res["y"][mask]
    out = {}
    for name, r in res["models"].items():
        p = r["prob"][mask]
        fpr, tpr, thr = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        k = int(np.argmax(tpr - fpr))
        out[name] = {"fpr": fpr, "tpr": tpr, "thr": thr, "precision": pr, "recall": rc, "youden_k": k,
                     "auc": roc_auc_score(y, p), "ap": average_precision_score(y, p)}
    return out, y.mean()


def threshold_sweep(y, prob, grid=None):
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2) if grid is None else grid
    rows = []
    for t in grid:
        m = cls_metrics(y, (prob >= t).astype(int))
        rows.append({"Threshold": t, **{k: m[k] for k in ["Sensitivity (TPR)", "Specificity (TNR)", "Youden's J",
                                                          "Accuracy", "Precision (PPV)"]}})
    return pd.DataFrame(rows)


def interpret_fit(df, target, method, n_trees=300, impute=False):
    """Fit each model on all rows for interpretation only (coefficients, importances, tree rules)."""
    from sklearn.tree import export_text
    data, feats = build(df, target, method, impute)
    X, y = data[feats].astype(float), data[f"Outcome_{target}"].astype(int)
    ms = models(n_trees, impute)
    lr = ms["Logistic Regression"].fit(X, y)
    coef = pd.Series(lr[-1].coef_[0], index=feats)
    lr_tab = pd.DataFrame({"Std. coefficient": coef, "Odds ratio per 1 SD": np.exp(coef)}).sort_values("Std. coefficient")
    dt = ms["Decision Tree"].fit(X, y)[-1]
    rf = ms["Random Forest"].fit(X, y)[-1]
    imp = pd.DataFrame({"Decision Tree": dt.feature_importances_, "Random Forest": rf.feature_importances_}, index=feats)
    rules = export_text(dt, feature_names=feats, decimals=3)
    return lr_tab, imp, rules


def vif_table(df, target, method, impute=False):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import statsmodels.api as sm
    data, feats = build(df, target, method, impute)
    X = sm.add_constant(data[feats].astype(float).fillna(data[feats].median()))
    return pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=feats, name="VIF")
