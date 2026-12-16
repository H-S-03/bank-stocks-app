# Banking Stocks Reliability in Trading Application of Analytics

Financial Analytics group project (SBM-NMIMS), Group 3. Daily-price analysis of six Indian banks
(Bank of Maharashtra, South Indian Bank, Punjab & Sind Bank, Federal Bank, IDBI Bank, AU Small Finance Bank)
from January 2021 to December 2026.

## What the app shows
| Page | Content | Computed |
|---|---|---|
| 🏠 Home | Cover page with clickable cards for Portfolio Analysis, Bank Selection, Machine Learning, Econometric Analysis, Goal Programming and Algorithmic Trading | live |
| Overview & data | Coverage, data source, assumptions, rebased prices with event annotations, event list with sources | live |
| Bank selection (pick a bank) | One bank: price + MA with events, drawdown, peer correlation, lag model, algo results, portfolio weight, fundamentals, scorecard rank | live + notebook |
| As-Is market view | Return, volatility, Sharpe, drawdown, skew/kurtosis, correlation, rolling volatility (LN and Average methods) | live |
| Portfolio optimisation | Equal weight, minimum variance, maximum Sharpe, efficient frontier, VaR/CVaR, weight cap, out-of-sample check, benchmark metrics (Sortino, Calmar, beta, alpha, IR) | live |
| Portfolio analytics (stocks) | Build your own portfolio from ~60 NSE stocks or any Yahoo ticker with live prices and Nifty benchmark; or the course 10-stock monthly analysis: risk/return, random portfolios, frontier, CAPM, Fama-French, strategy screens, Word report | live + Excel results |
| Economic events | Event study on 19 verified events (`data/events.csv`, editable), event paths, bank price chart with annotations | live |
| Econometric analysis (ADF & ARDL) | ADF + KPSS stationarity, order of integration, ARDL bounds test (Pesaran-Shin-Smith), long-run coefficients, error-correction speed, short-run model, diagnostics | live |
| Lag model (short vs long run) | Distributed lag (short-run vs long-run) and Koyck lambda / mean lag on Nifty Bank, USD/INR, crude, VIX | from notebook output |
| Profitability drivers (ROA / ROE / NIM) | Three separate models; VIF screening, backward / stepwise AIC / LASSO selection, robust SEs, diagnostics, leave-one-bank-out check | live |
| All class banks (14): peer comparison | Data-quality log, weighted fundamental scorecard, percentile heatmap, trend vs class median, risk-return, shortlist for the 14 class banks | live |
| Machine learning & fundamentals | Logistic regression vs decision tree vs random forest: ROC-AUC, PR curves, sensitivity, specificity, Youden's J (threshold chosen inside training folds), confusion matrices, importances, bank-wise predictions; **decision tree lab** (Gini vs entropy vs CHAID, root impurity and information gain, full tree diagram with PNG download, leaf rules, out-of-sample comparison); notebook LN vs Avg results | live + notebook |
| Goal programming | Predictive GP (next-year ROA, asymmetric LAD via LP) and prescriptive GP (weighted or pre-emptive portfolio goals: return, MAD risk, GNPA, CRAR, forecast ROA) with out-of-sample test | live |
| Algorithmic trading | Live price monitor with BUY/SELL alerts for the banks or your own stocks; MA, RSI, MACD, MA+RSI, MA+Volume: strategy chosen on train data, judged on test; live signal board; buy/sell markers with RSI and MACD panels; strategy portfolio vs equal-weight buy & hold benchmark | live |
| Scorecard & recommendation | Rank-based bank scorecard with adjustable weights | live + notebook |

## Live prices
The sidebar option **Live: Yahoo Finance (updated daily)** replaces the project price file with the latest Yahoo Finance prices (cached 6 hours, so they refresh automatically each day). The default remains the project NSE file so that report figures are reproducible. If Yahoo is unreachable the app falls back to the file.

## Code layout
- `app.py` - data loading, navigation and the original pages (extended).
- `fa_lib/` - analytics and new pages: `econometrics.py` (ADF/KPSS/ARDL), `ml.py` (models, nested Youden), `regression.py`
  (ROA/ROE/NIM variable selection), `goalprog.py` (goal programming LPs), `metrics.py` (risk-return metrics), `ui.py`
  (chart theme, bank colours, interpretation boxes, event annotations) and `views_*.py` (page layouts).
- `data/events.csv` - event dates with the first Indian trading day that could react, a category and a source link.
- `AUDIT_REPORT.md` - audit of the original app, what was added, how it was tested and the remaining limitations.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this folder to a public GitHub repository (keep `app.py`, `fa_lib/` and `data/` together).
2. Go to share.streamlit.io, sign in with GitHub, choose **New app**.
3. Pick the repository, branch `main`, main file path `bank-stocks-analytics/bank-stocks-analytics/app.py` (or `app.py` if this folder is the repository root), then **Deploy**.

## Data
`data/prices_daily.csv` and `data/volume_daily.csv`: NSE daily close and volume (TejHQ / NSE bhavcopy), 1 Jan 2021 to 10 Dec 2026.
Federal Bank (2015) and AU Small Finance Bank (1:1 bonus, 9 Jun 2022) are adjusted for corporate actions.
Other CSVs are exports from the Colab notebooks (`Group3_PartA`, `Group3_PartB`).

## Assumptions
Risk-free rate 6.5%, transaction cost 0.10% per position change, long-only, next-day execution, 252 trading days.
Past performance does not guarantee future results; this is a classroom project, not investment advice.

## 10-stock portfolio analysis
`data/iapm/` holds the monthly prices (Aug 2021 to Jul 2026), tables taken from the Excel workbook (CAPM, Fama-French 3 and 5 factor, rebalancing, strategy screens) and the Word report.
The Colab notebook is `notebooks/Himesh_FA_Portfolio_Analysis.ipynb`. The app recomputes the risk, return and optimisation results from the prices with the same method.

## Colab notebook outputs used by the app

| File in `data/` | Source (Part B notebook) | Used on page |
|---|---|---|
| `dlm_results_project.csv`, `dlm_lags_project.csv`, `koyck_results_project.csv` | Section 4, lag model (Jan 2021 onward) | Lag model, Scorecard (Nifty Bank beta) |
| `dlm_results_full.csv`, `dlm_lags_full.csv`, `koyck_results_full.csv` | Same cell with the Jul 2017 history (add when generated) | Lag model in Full history mode |
| `algo_backtest_results.csv` | Algo section | Algo trading (notebook expander) |
| `portfolio_stats_LN/Avg.csv`, `portfolio_weights_LN/Avg.csv` | Portfolio section | Portfolio optimisation (notebook expander) |
| `scorecard.csv` | Scorecard section | Scorecard (fundamentals column, notebook expander) |

## Bank selection

The **Bank selection (pick a bank)** page shows one bank at a time: price and risk, lag-model coefficients, algo results, portfolio weights, fundamentals and scorecard rank. The Lag model page also has a *Banks to show* filter.
