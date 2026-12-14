# Audit and implementation report: Bank Stocks Analytics app

Group 3, Financial Analytics, SBM-NMIMS. Audit date: 14 Dec 2026.

## 1. Audit of the original app (before changes)

| # | Required feature | Status found | What was done |
|---|---|---|---|
| 1 | Cover page and navigation | **Missing.** There was a sidebar radio list but no landing page. | Added a 🏠 Home cover page with a hero banner, KPIs, six clickable module cards (Portfolio Analysis, Bank Selection, Machine Learning, Econometric Analysis, Goal Programming, Algorithmic Trading), quick links to every other page and an annotated overview chart. |
| 2 | Bank-wise dropdowns | **Partial.** Bank view, the algo detail and the lag model had them. | Added bank dropdowns to ARDL, ML (bank-wise predictions), goal programming (forecast path), the events page (annotated price chart) and the trading-signal panel. Each bank keeps one fixed colour on every chart. |
| 3 | Full-width charts + interpretation | **Partial.** Many charts sat in two columns, with interpretations only in short captions. | Every chart is now full width and followed immediately by an "Interpretation" box. The text is generated from the numbers on screen, so it changes with the filters. A single plotly theme is applied, using a colour-blind-validated palette. |
| 4 | Event annotations on price charts | **Partial.** There was an event-study table, but no annotations. Two labels were imprecise. | Added `data/events.csv` with 19 events, each with its announcement date, the first Indian trading day that could react, a category, the banks affected and a source link. 11 events were verified against RBI, PIB, NSE and news sources (link in the file), 1 comes from the project README (AU bonus) and 7 are carried over from the original table. Events appear on the Home, Overview, Bank selection, As-Is, Algo and Events charts. Corrections: "COVID second wave peak" (12 Apr 2021) is relabelled as a market sell-off day. Adani-Hindenburg, SVB and the US tariffs now react on the next Indian session, because the news came after Indian market hours. |
| 5 | ML: LR vs DT vs RF with ROC-AUC, PR, sensitivity, specificity, Youden | **Partial.** The app showed notebook CV accuracy/AUC only, with no curves, sensitivity, specificity or Youden. | Built a live model comparison with three validation schemes: repeated stratified 5-fold CV, leave-one-bank-out and a temporal hold-out. It shows ROC and PR curves, a full metric table (sensitivity, specificity, PPV, NPV, F1, Youden's J, MCC, Brier), threshold sweeps, confusion matrices, LR odds ratios, tree rules, importances, VIFs and bank-wise predictions. |
| 6 | Goal programming (predictive + prescriptive) | **Missing.** | Predictive GP forecasts next-year ROA as a linear programme with asymmetric over/under-prediction weights; it is compared with LAD, OLS and a naive forecast. Prescriptive GP allocates across the six banks against five goals: return, MAD risk, GNPA, CRAR and forecast ROA. It runs in weighted or pre-emptive (lexicographic) form under a weight cap, and includes an out-of-sample back-test with benchmark metrics. |
| 7 | Portfolio analysis + algo trading (signals, backtest, benchmark, risk-return metrics) | **Partial.** Backtests and an out-of-sample table existed. There were no signal views, no portfolio-level benchmark comparison and only CAGR/vol/Sharpe/MaxDD. | Added a live signal board, a buy/sell marker chart with RSI and MACD panels, and a strategy portfolio vs equal-weight buy & hold benchmark. Metrics now include Sortino, Calmar, VaR/CVaR, hit ratio, beta, Jensen alpha, tracking error, information ratio and up/down capture. The portfolio page gained an out-of-sample equity chart and the same metric set. |
| 8 | ADF, ARDL bounds test, short-run / long-run | **Partial.** The lag-model page shows the notebook's DLM/Koyck results. ADF ran only inside the notebook; there was no ARDL. | New Econometric analysis page: ADF + KPSS on levels and differences, order of integration, an I(2) check, ARDL lag selection (AIC/BIC), the Pesaran-Shin-Smith bounds F-test (case 3 or 5) with critical bounds, long-run coefficients (delta-method SEs), ECT speed and half-life, a short-run model in differences when there is no level relationship, and residual diagnostics. |
| 9 | Three models with ROA, ROE, NIM as dependent variables | **Missing.** | New Profitability drivers page. It fits a separate model for each ratio from 11 banking indicators, screens them by VIF and then selects variables by backward elimination, stepwise AIC or LASSO-CV. Options: HC3 or cluster SEs, bank fixed effects and lagged (t−1) predictors. It shows diagnostics (Breusch-Pagan, Jarque-Bera, RESET), standardised coefficients with CIs and a leave-one-bank-out check. |

All original pages, calculations and notebook-output expanders are kept. Two pages were renamed: "Bank view" became "Bank selection" and "Fundamentals & ML" became "Machine learning & fundamentals".

## 2. Methodology safeguards

- **No fabricated data.** Every live result comes from the repository's CSVs. The Part B macro series (Nifty Bank, USD/INR, crude, VIX) are not in the repository, so the ARDL page uses series that do exist: bank prices, a peer-bank index built from the other five banks, and volume. Model forecasts (FY2027 ROA) are labelled as forecasts.
- **No leakage (ML).** Scaling runs inside the pipeline. ROA, ROE and NIM, which build the target, are never features; market cap is excluded, and so is P/B for the MCap target. The Youden threshold is chosen in an inner CV on each training fold. The temporal hold-out rebuilds the Z target with training-year statistics only.
- **No look-ahead (GP and algo).** Prescriptive GP uses only returns up to the as-of date and the latest annual results assumed public by 1 June of that year. Its ROA forecast is refitted on the data available at that date. Trading signals execute the next day, and rules are chosen on the training period only.
- **Validity checks.** ARDL is run only after confirming no series is I(2). Long-run coefficients are interpreted only when the bounds test rejects "no level relationship". HAC standard errors are used for time series and HC3 for the annual panel.

## 3. Key results (project period, defaults)

- **ML** (repeated 5-fold CV, pooled out-of-sample AUC): logistic regression 0.971, decision tree 0.952, random forest 0.962. Leave-one-bank-out accuracy at the 0.5 cut-off is 0.862 / 0.828 / 0.897, matching the Part A notebook (0.862 / 0.828 / 0.879).
- **ARDL** (weekly, bank vs peer index): no long-run level relationship for 5 banks; IDBI Bank is inconclusive. Bank of Maharashtra vs South Indian Bank is cointegrated (F = 8.16 > 4.81), with ECT −0.077 (p = 0.0002) and a half-life of about 8.6 weeks.
- **Profitability drivers** (backward selection): ROA falls with GNPA, cost-to-income and size and rises with CRAR, with adjusted R² of about 0.81. CRAR is selected in all three models. Leave-one-bank-out fit is close to the in-sample fit.
- **Goal programming:** for next-year ROA, naive persistence (MAE 0.21 pp) beats GP (0.52 pp) and OLS (0.76 pp); this is shown openly. The prescriptive GP (as of 29 Dec 2023, cap 40%) meets 3 of 5 goals and has the smallest average shortfall of the four portfolios. Out of sample it returned 58.9% vs 56.2% for equal weight; min-variance and max-Sharpe did better on Sharpe.
- **Live numbers match the notebook exports exactly**: the As-Is table and the portfolio Sharpe ratios under both LN and Average methods.

## 4. Testing

- Every page was run headlessly (Streamlit AppTest) in both price-history modes, with 0 exceptions.
- 100+ widget paths were exercised: every bank, validation scheme, selection method, GP variant, strategy, event filter and home-page button.
- ARDL was stress-tested on 240 combinations (all bank pairs × daily/weekly × case 3/5 × one or two regressors).
- The pages were rendered in Chrome and checked visually for layout, legends and labels.

## 5. Remaining limitations

1. **No market index or macro data in the repository.** The benchmark is the equal-weight bank portfolio, not Nifty Bank, and ARDL cannot use USD/INR, crude or VIX. Adding `data/macro_daily.csv` (from the notebook's Yahoo download) would allow both.
2. **Small annual sample.** There are 6 banks × 10 years, about 53–59 usable rows. Model differences of a few AUC points are within noise, and cluster-robust SEs with 6 clusters are unreliable (HC3 is the default).
3. **Temporal ML test is uninformative for the Z target.** After FY2022 almost every bank-year beats the historical average, so the test set has only one class. The app explains this rather than reporting meaningless metrics.
4. **ML first-run time.** The nested Youden validation takes about 15–20 s on first load; it is cached afterwards. The random forest uses 200 trees instead of the notebook's 400.
5. **Lag-model, notebook scorecard and the 10-stock CAPM/Fama-French tables** remain notebook/Excel outputs. They are not re-estimated, because their inputs (macro series, factor files) are not in the repository.
6. **Events.** 7 events are carried over from the original app's table and were not re-verified (IL&FS, Yes Bank, COVID crash, Russia-Ukraine, SVB, election result, US tariffs); each has its own row in `events.csv`, so it is easy to correct.
7. **Back-tests** assume no slippage or market impact, long-only positions, fixed parameters and a single train/test split.

## 6. Update (15 Dec 2026): theme, live prices, custom portfolio, homepage

| Request | What was done |
|---|---|
| Colour coding | Dark navy theme with an NMIMS-crimson accent (`.streamlit/config.toml` plus CSS); all charts use a dark plotly template and a colour-blind-validated palette re-stepped for the dark surface; table highlights changed to translucent green/red so text stays readable. |
| Own stock selection | *Portfolio analytics (stocks)* now opens with a switch: **Build your own portfolio (live prices)** (about 60 NSE banks and large caps grouped by sector, plus any Yahoo ticker typed in) or the original **course portfolio of 10 stocks**. The custom view shows latest prices (1-day, 1-month, YTD, 52-week range), risk/return with beta, correlation, efficient frontier, optimal weights and a comparison with Nifty 50 or Nifty Bank. |
| Homepage | Rebuilt to the sample: NMIMS logo card and university header, "FINANCIAL ANALYTICS." hero with the campus photo, live market snapshot strip, six numbered module cards, project-team card and a night-campus "Turning Data Into Decisions" banner. |
| Automatic daily prices | `fa_lib/live.py` downloads prices with yfinance (adjusted for splits, bonuses and dividends) and caches successful downloads for 6 hours, so prices update by themselves every day; a refresh button forces an update. Sidebar option **Live: Yahoo Finance** runs every bank page on live data. If Yahoo cannot be reached, the app falls back to the project file and says so; failures are not cached. |
| Algo trading | Choose **Project banks** or **Your own stocks**. A new **Live price monitor** tab shows the last price, 1-day move, distance from the long MA, RSI, MACD state and every strategy's latest signal (🟢 BUY / 🔴 SELL when the position changed on the last bar, LONG / CASH otherwise), with alert boxes and optional auto-refresh every 15 minutes. All back-test, signal-chart and benchmark tabs work on the chosen stocks. |

Limitation: Yahoo Finance is an unofficial free source and occasionally rate-limits shared cloud servers; the app keeps working on the project data when that happens. The default price option stays on the project NSE file so that report numbers remain reproducible.

## 7. Update: all 14 class banks

- `data/Combined_Data_14_banks_raw.xlsx` (the class file, unchanged) is cleaned by `tools/build_all_banks.py` into
  `data/all_banks_annual.csv`. Every change and flag is listed in `data/all_banks_quality.csv` and on the new page.
- Cleaning rules: the six project banks come from the verified Part A file (the combined file holds the earlier,
  uncorrected rows: IDBI/AU market cap ×10, daily volatility); Citibank and Karur Vysya ratios were in percent and are
  divided by 100; text such as "N/A – unlisted" becomes missing; FY2016-17 of Equitas and Ujjivan (SFB transition years) is
  excluded from models like AU's NBFC year. Values that look wrong are flagged, not edited. Karur Vysya's amounts look about
  10× too small, so it is left out of scores and models by default (one click brings it back).
- New page **All class banks (14): peer comparison**: data-quality log, weighted fundamental scorecard (percentile ranks
  of ROA, ROE, NIM, GNPA, NNPA, cost-to-income, CRAR, CET1, LCR), percentile heatmap, trend against the class median with
  the middle-50% band, stock risk-return from the groups' annual data, and a fundamental shortlist.
- **Sample switch** on Machine learning and Profitability drivers: project banks (6) or all class banks (14). With 14
  banks, missing features are median-imputed inside each training fold, which keeps the validation free of leakage.
  Results with 6 banks are unchanged.
- Five more banks were added to the live-price universe (J&K Bank, Karnataka Bank, Dhanlaxmi, Equitas, Ujjivan).

Limitation: the eight non-project banks' figures were collected by other groups and are not verified by this group; the
stock return and volatility columns were computed by each group in its own way.
