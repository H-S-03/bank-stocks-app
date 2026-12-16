"""Decision-tree lab: Gini vs entropy vs CHAID, impurity arithmetic and tree diagrams.

* Gini and entropy trees are scikit-learn's DecisionTreeClassifier (CART, binary splits) with criterion="gini" / "entropy".
* CHAID is not in scikit-learn, so it is implemented here: each numeric feature is cut into quantile bins, bins that are not
  significantly different are merged (chi-square), the feature with the smallest Bonferroni-adjusted chi-square p-value is
  chosen, and the node is split into as many children as there are merged groups (multiway split).
"""
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from . import ml

TREE_NAMES = ["Tree (Gini)", "Tree (Entropy)", "CHAID"]
CLASS_NAMES = ["Below average", "Above average"]


def _fmt(v):
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def _chi_p(table):
    t = np.asarray(table, dtype=float)
    t = t[:, t.sum(axis=0) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return 1.0
    try:
        return float(chi2_contingency(t, correction=False)[1])
    except ValueError:
        return 1.0


class CHAIDClassifier(BaseEstimator, ClassifierMixin):
    """Small CHAID tree for a 0/1 target and numeric features (features are binned into quantile classes)."""

    def __init__(self, max_depth=3, min_child=3, alpha_merge=0.05, alpha_split=0.05, n_bins=5):
        self.max_depth = max_depth
        self.min_child = min_child
        self.alpha_merge = alpha_merge
        self.alpha_split = alpha_split
        self.n_bins = n_bins

    # ---- fitting -------------------------------------------------------------------------------------
    def _bins(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([np.searchsorted(self.edges_[j], X[:, j], side="right") for j in range(X.shape[1])])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        self.tree_ = self._grow(self._bins(X), y, 0)
        return self

    def _split_feature(self, b, y):
        """Merge adjacent bins that are not significantly different; return (adjusted p, groups of bin ids) or None."""
        cats = np.unique(b)
        if len(cats) < 2:
            return None
        groups = [[int(c)] for c in cats]

        def cnt(g):
            m = np.isin(b, g)
            return (int((m & (y == 0)).sum()), int((m & (y == 1)).sum()))

        while len(groups) > 2:                      # merge step: least different adjacent pair first
            ps = [_chi_p([cnt(groups[i]), cnt(groups[i + 1])]) for i in range(len(groups) - 1)]
            i = int(np.argmax(ps))
            if ps[i] > self.alpha_merge:
                groups[i:i + 2] = [groups[i] + groups[i + 1]]
            else:
                break
        while len(groups) > 1:                      # every child must hold at least min_child rows
            sizes = [sum(cnt(g)) for g in groups]
            k = int(np.argmin(sizes))
            if sizes[k] >= self.min_child:
                break
            pairs = [i for i in (k - 1, k) if 0 <= i < len(groups) - 1]
            i = max(pairs, key=lambda i: _chi_p([cnt(groups[i]), cnt(groups[i + 1])]))
            groups[i:i + 2] = [groups[i] + groups[i + 1]]
        if len(groups) < 2:
            return None
        p = _chi_p([cnt(g) for g in groups])
        mult = comb(len(cats) - 1, len(groups) - 1)  # Bonferroni multiplier for ordered categories
        return min(1.0, p * mult), groups

    def _grow(self, B, y, depth):
        n, n1 = len(y), int(y.sum())
        node = {"n": n, "n1": n1, "prob": (n1 + 1) / (n + 2), "depth": depth, "feat": None, "groups": [],
                "children": [], "p": np.nan}
        if depth >= self.max_depth or n < 2 * self.min_child or n1 in (0, n):
            return node
        best = None
        for j in range(B.shape[1]):
            cand = self._split_feature(B[:, j], y)
            if cand is not None and (best is None or cand[0] < best[0]):
                best = (cand[0], j, cand[1])
        if best is None or best[0] >= self.alpha_split:
            return node
        p, j, groups = best
        node.update(feat=j, groups=groups, p=p)
        for g in groups:
            m = np.isin(B[:, j], g)
            node["children"].append(self._grow(B[m], y[m], depth + 1))
        return node

    # ---- prediction ----------------------------------------------------------------------------------
    def predict_proba(self, X):
        B = self._bins(X)
        out = np.empty(len(B))
        for i, row in enumerate(B):
            node = self.tree_
            while node["feat"] is not None:
                b = row[node["feat"]]
                k = int(np.argmin([min(abs(b - x) for x in g) for g in node["groups"]]))  # a bin unseen here goes to the nearest group
                node = node["children"][k]
            out[i] = node["prob"]
        return np.column_stack([1 - out, out])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # ---- reading the tree ----------------------------------------------------------------------------
    def condition(self, j, group, name=None):
        e = self.edges_[j]
        lo, hi = min(group), max(group)
        lower = e[lo - 1] if lo > 0 else None
        upper = e[hi] if hi < len(e) else None
        nm = name if name is not None else "x"
        if lower is None and upper is None:
            return f"{nm} (any)"
        if lower is None:
            return f"{nm} <= {_fmt(upper)}"
        if upper is None:
            return f"{nm} > {_fmt(lower)}"
        if nm == "":
            return f"{_fmt(lower)} to {_fmt(upper)}"
        return f"{_fmt(lower)} < {nm} <= {_fmt(upper)}"

    def export_rules(self, names):
        lines = []

        def rec(node, ind):
            if node["feat"] is None:
                return
            for g, ch in zip(node["groups"], node["children"]):
                lines.append(f"{ind}|--- {self.condition(node['feat'], g, names[node['feat']])}   (n = {ch['n']})")
                if ch["feat"] is None:
                    lines.append(f"{ind}|   |--- P(above average) = {ch['prob']:.2f}  [{ch['n1']} of {ch['n']} above]")
                else:
                    rec(ch, ind + "|   ")

        if self.tree_["feat"] is None:
            return f"No split is significant at alpha = {self.alpha_split}: P(above average) = {self.tree_['prob']:.2f} (n = {self.tree_['n']})"
        lines.append(f"Root: n = {self.tree_['n']}, {self.tree_['n1']} above average")
        rec(self.tree_, "")
        return "\n".join(lines)

    def n_leaves(self):
        def c(n):
            return 1 if not n["children"] else sum(c(x) for x in n["children"])
        return c(self.tree_)

    def depth(self):
        def d(n):
            return 0 if not n["children"] else 1 + max(d(x) for x in n["children"])
        return d(self.tree_)


# ---------------------------------------------------------------------------------------------------------------
def tree_models(depth=3, min_leaf=3, impute=False):
    pre = [SimpleImputer(strategy="median")] if impute else []
    chaid_depth = 8 if depth is None else depth
    return {
        "Tree (Gini)": make_pipeline(*pre, DecisionTreeClassifier(criterion="gini", max_depth=depth, min_samples_leaf=min_leaf, random_state=123)),
        "Tree (Entropy)": make_pipeline(*pre, DecisionTreeClassifier(criterion="entropy", max_depth=depth, min_samples_leaf=min_leaf, random_state=123)),
        "CHAID": make_pipeline(*pre, CHAIDClassifier(max_depth=chaid_depth, min_child=min_leaf)),
    }


def evaluate_trees(df, target, method, scheme, repeats, test_from, impute, depth, min_leaf):
    """Same validation (and Youden threshold inside the training folds) as the main model comparison."""
    res = ml.evaluate(df, target, method, scheme, repeats=repeats, test_from=test_from, impute=impute,
                      model_set=tree_models(depth, min_leaf, impute))
    mask = res["eval_mask"]
    y = res["y"][mask]
    if len(np.unique(y)) < 2:
        return None, int(mask.sum())
    tab = ml.summary_table(res)
    cols = ["ROC-AUC", "Balanced accuracy", "Sensitivity (TPR)", "Specificity (TNR)", "F1", "Youden's J"]
    return tab[[c for c in cols if c in tab.columns]], int(mask.sum())


def impurity_summary(y):
    """Class balance and root impurity of the 0/1 target: Gini = 1 - sum p^2, entropy = -sum p log2 p (bits)."""
    y = np.asarray(y)
    p1 = float(y.mean())
    p = np.array([1 - p1, p1])
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    return {"n": int(len(y)), "above": int(y.sum()), "p1": p1, "gini": float(1 - (p ** 2).sum()), "entropy": ent}


def root_split(dt, feature_names):
    """First split of a fitted sklearn tree and the impurity decrease it achieves (information gain for entropy)."""
    t = dt.tree_
    if t.node_count == 1 or t.children_left[0] == -1:
        return None
    l, r = t.children_left[0], t.children_right[0]
    n = t.weighted_n_node_samples
    child = (n[l] * t.impurity[l] + n[r] * t.impurity[r]) / n[0]
    return {"feature": feature_names[t.feature[0]], "threshold": float(t.threshold[0]), "parent impurity": float(t.impurity[0]),
            "children (weighted)": float(child), "decrease": float(t.impurity[0] - child),
            "left n": int(n[l]), "right n": int(n[r])}


# ---------------------------------------------------------------------------------------------------------------
def plot_sklearn_tree(dt, feature_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree
    leaves = int(dt.get_n_leaves())
    depth = int(dt.get_depth())
    fig, ax = plt.subplots(figsize=(min(34, max(10, 2.3 * leaves)), min(24, 2.6 * (depth + 1) + 0.8)), facecolor="white")
    plot_tree(dt, feature_names=list(feature_names), class_names=CLASS_NAMES, filled=True, rounded=True, impurity=True,
              fontsize=9, ax=ax, precision=3)
    return fig


def plot_chaid(model, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos, counter = {}, [0]

    def layout(node, depth):
        if not node["children"]:
            x = float(counter[0])
            counter[0] += 1
        else:
            xs = [layout(c, depth + 1) for c in node["children"]]
            x = (xs[0] + xs[-1]) / 2
        pos[id(node)] = (x, -float(depth))
        return x

    layout(model.tree_, 0)
    leaves, depth = model.n_leaves(), model.depth()
    fig, ax = plt.subplots(figsize=(min(34, max(10, 2.6 * leaves)), min(24, 2.8 * (depth + 1) + 0.8)), facecolor="white")
    cmap = plt.get_cmap("RdYlGn")

    def draw(node):
        x, y = pos[id(node)]
        if node["feat"] is None:
            txt = f"n = {node['n']}\nabove avg: {node['n1']} of {node['n']}\nP(above) = {node['prob']:.2f}"
        else:
            txt = f"{names[node['feat']]}\nchi-square p = {node['p']:.3g}\nn = {node['n']}, P(above) = {node['prob']:.2f}"
        ax.text(x, y, txt, ha="center", va="center", fontsize=9, zorder=3,
                bbox=dict(boxstyle="round,pad=0.4", fc=cmap(0.15 + 0.7 * node["prob"]), ec="#444444", lw=1))
        for g, ch in zip(node["groups"], node["children"]):
            cx, cy = pos[id(ch)]
            ax.annotate("", xy=(cx, cy + 0.17), xytext=(x, y - 0.17), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1), zorder=1)
            lab = model.condition(node["feat"], g, "")
            ax.text(x + 0.62 * (cx - x), y + 0.62 * (cy - y), lab.strip(), ha="center", va="center", fontsize=8, color="#222222",
                    zorder=2, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
            draw(ch)

    draw(model.tree_)
    ax.set_xlim(-0.7, max(leaves - 1, 0) + 0.7)
    ax.set_ylim(-depth - 0.6, 0.6)
    ax.axis("off")
    return fig
