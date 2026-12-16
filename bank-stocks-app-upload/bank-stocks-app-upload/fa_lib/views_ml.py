"""Page section: Logistic Regression vs Decision Tree vs Random Forest with ROC, PR, sensitivity, specificity, Youden."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import io

from sklearn.tree import DecisionTreeClassifier, export_text

from . import ml, trees
from .ui import BANK_COLORS, GREY, chart, insight
from .views_allbanks import sample_picker

MCOL = {"Logistic Regression": "#338ced", "Decision Tree": "#e76624", "Random Forest": "#0aac23"}


@st.cache_data(show_spinner=False)
def _evaluate(ann, target, method, scheme, repeats, test_from, impute=False):
    return ml.evaluate(ann, target, method, scheme, repeats=repeats, n_trees=200, test_from=test_from, impute=impute)


@st.cache_data(show_spinner=False)
def _interp(ann, target, method, impute=False):
    return ml.interpret_fit(ann, target, method, n_trees=200, impute=impute) + (ml.vif_table(ann, target, method, impute),)


def render_model_comparison(ann, BANKS):
    ann, sample_lbl, impute = sample_picker("ml")
    if impute:
        st.caption("14-bank sample: missing feature values are filled with the training-fold median inside each model pipeline "
                   "(no leakage); rows missing more than a third of the features are dropped, which removes Citibank (unlisted, "
                   "no stock data). The 0/1 outcome is rebuilt on the pooled class sample with the Part A method.")
    st.markdown("Predicts the Part A **0/1 outcome** (1 = composite of ROA, ROE and NIM above the pooled average) from "
                "asset-quality, capital, efficiency, liquidity, valuation, conduct and stock-market features. ROA, ROE and NIM "
                "build the target, so they are never features (no target leakage). Model settings are those of the Part A notebook.")
    c = st.columns(4)
    target = c[0].selectbox("Target", ["Z", "LN", "MCap"], help="Z = z-score composite (main); LN = ln(1+x) composite; MCap = market cap")
    method = c[1].selectbox("Return method for features", ["LN", "Avg"])
    scheme = c[2].selectbox("Validation", ["Repeated stratified 5-fold CV", "Leave-one-bank-out", "Temporal hold-out"],
                            help="Every number below is out-of-sample under this scheme.")
    if scheme.startswith("Repeated"):
        repeats = c[3].slider("CV repeats", 1, 5, 3)
        test_from = 2024
    elif scheme.startswith("Temporal"):
        test_from = c[3].select_slider("Test years from FY", [2022, 2023, 2024, 2025], value=2023)
        repeats = 1
    else:
        repeats, test_from = 1, 2024
        c[3].caption("Each bank is predicted by a model trained on the other five.")
    thr_mode = st.radio("Classification threshold", ["Youden (chosen inside training folds)", "Fixed 0.5"], horizontal=True,
                        help="Youden's J = sensitivity + specificity − 1. The cut-off maximising J is found on the training "
                             "folds only and then applied to the test fold, so the reported metrics are not optimistic.")
    with st.spinner("Training and validating the three models (first run takes ~20 s, then it is cached)..."):
        res = _evaluate(ann, target, method, scheme, repeats, test_from, impute)
    mask = res["eval_mask"]
    y = res["y"][mask]
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    st.caption(f"Sample: {sample_lbl}. Evaluated rows: {mask.sum()} ({n1} above-average = 1, {n0} below = 0). Features: {', '.join(res['feats'])}.")
    if min(n1, n0) < 3:
        st.warning(f"The test set has only {min(n1, n0)} row(s) of one class, so specificity / sensitivity and ROC-AUC are "
                   "based on almost no cases. Use an earlier start year for the test period or switch to cross-validation.")
    tab = ml.summary_table(res, thr_mode)
    if min(n1, n0) == 0 or "ROC-AUC" not in tab.columns:
        st.error(f"Every evaluated row belongs to one class ({'above' if n0 == 0 else 'below'} average), so ROC-AUC, precision-recall, "
                 "specificity and Youden's J cannot be computed for this temporal split.")
        insight([f"With the outcome rebuilt from training-year statistics only, {n1} of {len(y)} test bank-years are above the "
                 "training-period average: Indian bank profitability improved structurally after the NPA clean-up, so a label "
                 "defined on older years is almost always 1 in recent years.",
                 "This is a regime shift, not a model failure. Use repeated cross-validation or leave-one-bank-out to compare the "
                 "models; a time-based test needs a label that is re-defined each year (for example, above that year's peer median)."],
                title="Why the temporal test is uninformative", kind="warn")
        st.dataframe(tab[["Accuracy", "Sensitivity (TPR)", "Threshold"]].style.format("{:.3f}"), width="stretch")
        return
    best = tab["ROC-AUC"].idxmax()
    k = st.columns(3)
    for i, m in enumerate(ml.MODEL_NAMES):
        k[i].metric(m, f"AUC {tab.loc[m, 'ROC-AUC']:.3f}",
                    f"Sens {tab.loc[m, 'Sensitivity (TPR)']:.0%} · Spec {tab.loc[m, 'Specificity (TNR)']:.0%}", delta_color="off")
    fmt = {c: "{:.3f}" for c in tab.columns}
    fmt.update({c: "{:.0f}" for c in ["TP", "FP", "TN", "FN"]})
    st.dataframe(tab.style.format(fmt).highlight_max(subset=["ROC-AUC", "PR-AUC (avg precision)", "Balanced accuracy", "Youden's J", "F1", "MCC"],
                                                     color="rgba(34,197,94,0.30)").highlight_min(subset=["Brier score"], color="rgba(34,197,94,0.30)"), width="stretch")
    st.caption("Sensitivity = share of above-average bank-years correctly flagged; specificity = share of below-average years correctly "
               "flagged; Youden's J = sensitivity + specificity − 1 (0 = no skill, 1 = perfect). Brier score = mean squared error "
               "of the probability (lower is better). With Youden thresholds the counts are averaged over CV repeats.")

    cv, base = ml.curves(res)
    fig = go.Figure()
    for m, cvv in cv.items():
        k_ = cvv["youden_k"]
        fig.add_scatter(x=cvv["fpr"], y=cvv["tpr"], mode="lines", name=f"{m} (AUC {cvv['auc']:.3f})",
                        line=dict(color=MCOL[m], width=2.5, shape="hv"))
        fig.add_scatter(x=[cvv["fpr"][k_]], y=[cvv["tpr"][k_]], mode="markers", showlegend=False,
                        marker=dict(size=11, color=MCOL[m], line=dict(color="#111b2e", width=2)),
                        hovertemplate=f"{m}<br>Youden point<br>FPR %{{x:.2f}} · TPR %{{y:.2f}}<br>J = {cvv['tpr'][k_] - cvv['fpr'][k_]:.2f}")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="No skill (AUC 0.5)", line=dict(dash="dash", color=GREY))
    fig.update_layout(title="ROC curves (out-of-sample probabilities); dots = Youden-optimal point", height=540,
                      xaxis_title="False positive rate (1 − specificity)", yaxis_title="True positive rate (sensitivity)",
                      xaxis=dict(range=[-0.01, 1.01]), yaxis=dict(range=[-0.01, 1.02]))
    chart(fig, [f"**{best}** separates above- and below-average bank-years best (AUC {cv[best]['auc']:.3f}): pick a random "
                f"above-average year and a random below-average year, and the model ranks the better one higher "
                f"{cv[best]['auc']:.0%} of the time.",
                (f"All three models have AUC above 0.80 (lowest {min(v['auc'] for v in cv.values()):.3f}), so the financial ratios carry real "
                 "information about profitability class." if min(v["auc"] for v in cv.values()) > 0.8 else
                 f"The weakest model reaches AUC {min(v['auc'] for v in cv.values()):.3f}; values near 0.5 mean no skill.")
                + " The dots mark the cut-off that maximises Youden's J on these pooled probabilities.",
                "The step shape reflects the small sample (≈58 bank-years): one misranked year moves the curve visibly, so "
                "differences of a few AUC points between models are within noise."])

    fig = go.Figure()
    for m, cvv in cv.items():
        fig.add_scatter(x=cvv["recall"], y=cvv["precision"], mode="lines", name=f"{m} (AP {cvv['ap']:.3f})",
                        line=dict(color=MCOL[m], width=2.5, shape="hv"))
    fig.add_hline(y=base, line_dash="dash", line_color=GREY, annotation_text=f"No-skill precision = {base:.2f}")
    fig.update_layout(title="Precision-recall curves (out-of-sample)", xaxis_title="Recall (sensitivity)",
                      yaxis_title="Precision", height=500, yaxis=dict(range=[0, 1.05]))
    bap = max(cv, key=lambda m: cv[m]["ap"])
    chart(fig, [f"Precision-recall focuses on the positive class (above-average banks). **{bap}** keeps precision highest as "
                f"recall rises (average precision {cv[bap]['ap']:.3f} vs {base:.2f} for a random guess).",
                "For an investor screening for strong banks, high precision means few weak banks slip into the shortlist; "
                "the curve shows how much precision is given up to catch more of the strong ones."])

    sel = st.selectbox("Threshold analysis for", ml.MODEL_NAMES, index=ml.MODEL_NAMES.index(best))
    sw = ml.threshold_sweep(y, res["models"][sel]["prob"][mask])
    fig = go.Figure()
    for col, colr in [("Sensitivity (TPR)", "#338ced"), ("Specificity (TNR)", "#e76624"), ("Youden's J", "#e5484d")]:
        fig.add_scatter(x=sw["Threshold"], y=sw[col], mode="lines+markers", name=col, line=dict(color=colr),
                        marker=dict(size=8))
    jt = sw.loc[sw["Youden's J"].idxmax(), "Threshold"]
    fig.add_vline(x=jt, line_dash="dot", annotation_text=f"max J at {jt:.2f}")
    fig.add_vline(x=0.5, line_dash="dash", line_color=GREY, annotation_text="0.5", annotation_position="bottom right")
    fig.update_layout(title=f"{sel}: sensitivity, specificity and Youden's J by probability threshold", xaxis_title="Threshold",
                      yaxis_tickformat=".0%", height=470)
    chart(fig, [f"Raising the cut-off makes {sel} stricter: specificity rises (fewer weak banks called strong) while sensitivity "
                f"falls. Youden's J peaks at {jt:.2f} on the pooled out-of-sample probabilities.",
                "This sweep is descriptive (it looks at all test probabilities at once); the table above uses thresholds chosen "
                "inside each training fold, which is the honest estimate of performance."])

    st.markdown("**Confusion matrices** (" + thr_mode.split(" (")[0].lower() + " threshold)")
    figc = make_subplots(rows=1, cols=3, subplot_titles=ml.MODEL_NAMES, horizontal_spacing=0.08)
    for i, m in enumerate(ml.MODEL_NAMES):
        r = tab.loc[m]
        z = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        figc.add_trace(go.Heatmap(z=z, x=["Pred 0", "Pred 1"], y=["Actual 0", "Actual 1"], colorscale=[[0, "#1a2540"], [1, "#e5484d"]],
                                  showscale=False, text=np.round(z, 1), texttemplate="%{text}", textfont=dict(size=16)), 1, i + 1)
    figc.update_layout(height=330, title="Out-of-sample confusion matrices")
    figc.update_yaxes(autorange="reversed")
    worst_fp = tab["FP"].idxmax()
    chart(figc, [f"Off-diagonal cells are errors. {worst_fp} has the most false positives ({tab.loc[worst_fp, 'FP']:.1f}): weak "
                 "bank-years wrongly flagged as strong, the costlier mistake for a lender or investor.",
                 f"False negatives (strong years missed): " + ", ".join(f"{m} {tab.loc[m, 'FN']:.1f}" for m in ml.MODEL_NAMES) + "."])

    lr_tab, imp, rules, vif = _interp(ann, target, method, impute)
    st.subheader("What drives the predictions")
    fig = go.Figure()
    imp_s = imp.sort_values("Random Forest")
    fig.add_bar(y=imp_s.index, x=imp_s["Random Forest"], orientation="h", name="Random Forest", marker_color=MCOL["Random Forest"])
    fig.add_bar(y=imp_s.index, x=imp_s["Decision Tree"], orientation="h", name="Decision Tree", marker_color=MCOL["Decision Tree"])
    fig.update_layout(barmode="group", title="Feature importance (impurity decrease, fitted on all rows for interpretation)",
                      height=560, xaxis_title="Importance (sums to 1 per model)")
    top = imp["Random Forest"].sort_values(ascending=False).index[:3]
    shares = ", ".join(f"{imp.loc[t, 'Random Forest']:.0%}" for t in top)
    chart(fig, [f"The forest leans most on **{', '.join(top)}** ({shares} of total importance respectively).",
                "The single tree concentrates on very few splits (see the rules below), which is why it is less stable across folds.",
                "These fits use all rows and are for interpretation only; performance figures come from the validation above."])
    fig = go.Figure(go.Bar(y=lr_tab.index, x=lr_tab["Std. coefficient"], orientation="h",
                           marker_color=np.where(lr_tab["Std. coefficient"] > 0, "#22c55e", "#ef4444"),
                           customdata=lr_tab["Odds ratio per 1 SD"], hovertemplate="%{y}<br>coef %{x:.2f}<br>odds ratio %{customdata:.2f}"))
    fig.update_layout(title="Logistic regression: standardised coefficients (log-odds per 1 SD)", height=520, xaxis_title="Coefficient")
    neg, pos = lr_tab.index[0], lr_tab.index[-1]
    chart(fig, [f"A 1-SD rise in **{neg}** multiplies the odds of an above-average year by {lr_tab.loc[neg, 'Odds ratio per 1 SD']:.2f}; "
                f"a 1-SD rise in **{pos}** multiplies them by {lr_tab.loc[pos, 'Odds ratio per 1 SD']:.2f}.",
                f"CRAR and CET1 have VIFs of {vif.get('CRAR', np.nan):.1f} and {vif.get('CET1', np.nan):.1f} (they measure overlapping capital), "
                "so their individual coefficients should not be over-read; the regularised logistic model shares the effect between them."])
    with st.expander("Decision tree rules (depth 3)"):
        st.code(rules)
    render_tree_lab(ann, target, method, scheme, repeats, test_from, impute)
    with st.expander("Variance inflation factors of the features"):
        st.dataframe(vif.to_frame().style.format("{:.2f}").map(lambda v: "background-color:rgba(239,68,68,0.30)" if v > 10 else ""), width="stretch")

    st.subheader("Bank-wise out-of-sample predictions")
    bank = st.selectbox("Bank", sorted(res["data"]["Bank"].unique(), key=lambda b: (b not in BANKS, b)), key="ml_bank")
    data = res["data"]
    sel_rows = (data["Bank"] == bank).values & mask
    if sel_rows.sum() == 0:
        st.info("This bank has no rows in the test set for the chosen validation.")
        return
    fig = go.Figure()
    fy = data.loc[sel_rows, "FY_End"]
    for m in ml.MODEL_NAMES:
        fig.add_scatter(x=fy, y=res["models"][m]["prob"][sel_rows], mode="lines+markers", name=m, line=dict(color=MCOL[m]),
                        marker=dict(size=8))
    fig.add_bar(x=fy, y=res["y"][sel_rows], name="Actual outcome (1 = above average)", marker_color="rgba(255,255,255,0.12)")
    fig.add_hline(y=0.5, line_dash="dash", line_color=GREY)
    fig.update_layout(title=f"{bank}: predicted probability of an above-average year vs actual", yaxis_range=[0, 1.05],
                      xaxis_title="Financial year ending", yaxis_title="Probability")
    acc = {m: float(((res["models"][m]["prob"][sel_rows] >= 0.5) == res["y"][sel_rows]).mean()) for m in ml.MODEL_NAMES}
    chart(fig, [f"Grey bars are the actual class; lines are probabilities from models that did not see that row. At the 0.5 "
                f"cut-off: " + ", ".join(f"{m} {a:.0%}" for m, a in acc.items()) + f" of {bank}'s years are classified correctly.",
                "A probability moving up a year before the bar turns on is an early signal of a turnaround."])


@st.cache_data(show_spinner=False)
def _eval_trees(ann, target, method, scheme, repeats, test_from, impute, depth, leaf):
    return trees.evaluate_trees(ann, target, method, scheme, repeats, test_from, impute, depth, leaf)


def render_tree_lab(ann, target, method, scheme, repeats, test_from, impute):
    """Decision-tree lab: impurity (Gini, entropy), full tree diagram, CHAID, and an out-of-sample comparison of the three trees."""
    st.subheader("Decision tree lab: Gini vs entropy vs CHAID")
    st.markdown("The same 0/1 outcome and the same features as above, now with the tree drawn in full. **Gini** and **entropy** are two "
                "ways of measuring how mixed a node is (both are CART trees with two-way splits); **CHAID** picks the split with a "
                "chi-square test and can split a node into more than two branches.")
    data, feats = ml.build(ann, target, method, impute)
    X = data[feats].astype(float)
    X = X.fillna(X.median())
    y = data[f"Outcome_{target}"].astype(int)

    c = st.columns(4)
    algo = c[0].selectbox("Tree to draw", ["Decision tree: Gini", "Decision tree: Entropy", "CHAID (chi-square)"], key="tl_algo")
    full = c[1].checkbox("Grow the full tree (no depth limit)", value=False, key="tl_full",
                         help="A full tree fits every training row and is shown only to see the structure. It overfits: "
                              "the out-of-sample table below uses the same setting, so the cost of that is visible.")
    depth = c[2].slider("Max depth", 1, 6, 3, disabled=full, key="tl_depth")
    leaf = c[3].slider("Min rows per leaf", 1, 10, 3, key="tl_leaf")
    md = None if full else depth

    imp = trees.impurity_summary(y)
    g_tree = DecisionTreeClassifier(criterion="gini", max_depth=md, min_samples_leaf=leaf, random_state=123).fit(X, y)
    e_tree = DecisionTreeClassifier(criterion="entropy", max_depth=md, min_samples_leaf=leaf, random_state=123).fit(X, y)
    ch = trees.CHAIDClassifier(max_depth=8 if full else depth, min_child=leaf).fit(X.values, y.values)

    st.markdown("**Impurity at the root (before any split)**")
    k = st.columns(4)
    k[0].metric("Rows / above average", f"{imp['n']} / {imp['above']}", f"{imp['p1']:.0%} above", delta_color="off")
    k[1].metric("Gini = 1 − Σp²", f"{imp['gini']:.3f}", "0 = pure, 0.5 = most mixed", delta_color="off")
    k[2].metric("Entropy = −Σp·log₂p", f"{imp['entropy']:.3f} bits", "0 = pure, 1 = most mixed", delta_color="off")
    k[3].metric("Leaves (Gini / Entropy / CHAID)", f"{g_tree.get_n_leaves()} / {e_tree.get_n_leaves()} / {ch.n_leaves()}")

    rs = {"Gini": trees.root_split(g_tree, feats), "Entropy (information gain)": trees.root_split(e_tree, feats)}
    rows = {k_: v for k_, v in rs.items() if v}
    if rows:
        rt = pd.DataFrame(rows).T[["feature", "threshold", "parent impurity", "children (weighted)", "decrease", "left n", "right n"]]
        st.markdown("**First split chosen by each criterion**")
        st.dataframe(rt.style.format({"threshold": "{:.3f}", "parent impurity": "{:.3f}", "children (weighted)": "{:.3f}",
                                      "decrease": "{:.3f}"}), width="stretch")
        same = rt["feature"].nunique() == 1
        st.caption("Decrease = parent impurity minus the weighted impurity of the two children; for entropy this is the information "
                   "gain. " + ("Both criteria pick the same first feature here, which is common: they usually differ only deeper down."
                               if same else "The two criteria pick different first features on this sample."))

    st.markdown("**Tree diagram** (fitted on all rows, for reading the rules)")
    if algo.startswith("CHAID"):
        fig = trees.plot_chaid(ch, feats)
        rules_txt = ch.export_rules(feats)
        if ch.tree_["feat"] is None:
            st.info("CHAID finds no split that is significant at the 5% level (after the Bonferroni adjustment) on this sample, "
                    "so the tree is a single node. With so few bank-years the chi-square test has little power.")
    else:
        crit = "entropy" if "Entropy" in algo else "gini"
        dt = e_tree if crit == "entropy" else g_tree
        fig = trees.plot_sklearn_tree(dt, feats)
        rules_txt = export_text(dt, feature_names=feats, decimals=3)
    st.pyplot(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    st.download_button("Download this diagram (PNG, for the report)", buf.getvalue(), file_name="decision_tree.png", mime="image/png",
                       key="tl_dl")
    import matplotlib.pyplot as plt
    plt.close(fig)
    with st.expander("Rules as text (each leaf is a business rule)"):
        st.code(rules_txt)

    st.markdown("**Out-of-sample comparison of the three trees**")
    st.caption(f"Validation: {scheme.lower()}. Same depth and leaf size as above; the Youden cut-off is chosen inside the training folds.")
    with st.spinner("Validating the three trees..."):
        tab, n_eval = _eval_trees(ann, target, method, scheme, repeats, test_from, impute, md, leaf)
    if tab is None or "ROC-AUC" not in tab.columns:
        st.warning("The evaluated rows contain only one class, so AUC and specificity cannot be computed. Choose cross-validation or "
                   "leave-one-bank-out above.")
        return
    st.dataframe(tab.style.format("{:.3f}").highlight_max(color="rgba(34,197,94,0.30)"), width="stretch")
    best = tab["ROC-AUC"].idxmax()
    spread = tab["ROC-AUC"].max() - tab["ROC-AUC"].min()
    insight([f"**{best}** has the highest out-of-sample AUC ({tab.loc[best, 'ROC-AUC']:.3f}); the gap between the best and worst tree is "
             f"{spread:.3f} on {n_eval} bank-years, which is " + ("small enough to be noise" if spread < 0.05 else "large enough to take seriously")
             + ". Gini and entropy usually give similar trees; CHAID's multiway chi-square splits need larger samples to be significant.",
             "Read the diagram as business rules: each leaf is a combination of ratio ranges and the share of above-average bank-years in it. "
             + ("A full tree has pure leaves on the training rows but is the least reliable out of sample." if full else
                "Raise the depth to see more detail. To see overfitting, grow the full tree and set min rows per leaf to 1.")],
            title="How to read this")
