"""Builds data/all_banks_annual.csv (14 banks) from the class-wide file data/Combined_Data_14_banks_raw.xlsx.

Rules (every change is written to data/all_banks_quality.csv):
1. The six project banks are taken from data/bank_annual_with_outcomes.csv (the verified Part A file), because the
   combined file holds the earlier, uncorrected version of those rows (IDBI/AU market cap x10, daily volatility).
2. Banks whose ratio columns are in percent (median ROA > 0.2) are divided by 100 so every ratio is a fraction.
3. Bank names and fiscal-year labels are standardised; text such as "N/A - unlisted" becomes missing.
4. Nothing else is changed. Suspicious values are only FLAGGED (see the quality file), not edited.
5. The 0/1 outcomes are rebuilt on the 14-bank pool exactly as in Part A (z-scores of ROA, ROE winsorised 5/95, NIM).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data"
RAW = ROOT / "Combined_Data_14_banks_raw.xlsx"
PARTA = ROOT / "bank_annual_with_outcomes.csv"

MAP = {"Total Assets (₹ Cr)": "Total Assets", "Total Deposits (₹ Cr)": "Total Deposits", "Gross Advances (₹ Cr)": "Gross Advances",
       "Net Profit (₹ Cr)": "Net Profit", "ROA (%)": "ROA", "ROE (%)": "ROE", "NIM (%)": "NIM", "Cost-to-Income (%)": "Cost-to-Income",
       "GNPA (%)": "GNPA", "NNPA (%)": "NNPA", "CRAR (%)": "CRAR", "CET1 (%)": "CET1", "Loan-to-Deposit (%)": "Loan-to-Deposit",
       "LCR (%)": "LCR", "Market Cap (₹ Cr)": "MarketCap", "Annual Stock Return (%)": "Return_Avg", "Stock Volatility (%)": "Vol_Avg",
       "P/B (x)": "P/B", "Customer Complaints (No.)": "Customer Complaints", "Fraud Cases (No.)": "Fraud Cases",
       "Fraud Amount (₹ Cr)": "Fraud Amount"}
RATIOS = ["ROA", "ROE", "NIM", "Cost-to-Income", "GNPA", "NNPA", "CRAR", "CET1", "Loan-to-Deposit", "LCR", "Return_Avg", "Vol_Avg"]
NAMES = {"Equitas Small Finance Bank Limited": "Equitas Small Finance Bank", "Jammu & Kashmir Bank Limited": "Jammu & Kashmir Bank",
         "Dhanlaxmi Bank Limited": "Dhanlaxmi Bank", "Karur Vyasa": "Karur Vysya Bank", "Citi Bank": "Citibank (India)"}
PROJECT = ["Bank of Maharashtra", "South Indian Bank", "Punjab and Sindh Bank", "Federal Bank", "IDBI Bank", "AU Small Finance Bank"]


def build():
    log = []
    raw = pd.read_excel(RAW, header=1).dropna(axis=1, how="all")
    raw = raw[raw["Bank"].notna()].rename(columns=MAP)
    raw["Bank"] = raw["Bank"].astype(str).str.strip().replace(NAMES)
    raw["Fiscal Year"] = raw["Fiscal Year"].astype(str).str.replace(" ", "", regex=False)
    for c in MAP.values():
        bad = raw[c].notna() & pd.to_numeric(raw[c], errors="coerce").isna()
        for _, r in raw[bad & ~raw["Bank"].astype(str).str.strip().isin(PROJECT)].iterrows():
            log.append((r["Bank"], r["Fiscal Year"], c, "Text value set to missing", str(r[c]).strip() or "(blank)"))
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    for b, g in raw.groupby("Bank"):
        if b not in PROJECT and g["ROA"].abs().median() > 0.2:
            raw.loc[raw["Bank"] == b, RATIOS] = g[RATIOS] / 100
            log.append((b, "all years", ", ".join(RATIOS), "Converted from percent to fraction (divided by 100)",
                        f"median ROA in file {g['ROA'].median():.2f}"))
    other = raw[~raw["Bank"].isin(PROJECT)].copy()
    pa = pd.read_csv(PARTA)
    keep = ["Bank", "Fiscal Year", "FY_End"] + list(MAP.values()) + ["Return_LN", "Vol_LN"]
    pa = pa[keep].copy()
    pa["Group"] = pa["Bank"].map(raw.drop_duplicates("Bank").set_index("Bank")["Group"])
    log.append(("Six project banks", "all years", "all", "Taken from the verified Part A file instead of the combined file",
                "combined file has uncorrected IDBI/AU market cap and daily volatility"))
    other["FY_End"] = other["Fiscal Year"].str[-2:].astype(int) + 2000
    other["Return_LN"] = np.log1p(other["Return_Avg"].where(other["Return_Avg"] > -1))
    other["Vol_LN"] = other["Vol_Avg"]
    d = pd.concat([pa, other[keep + ["Group"]]], ignore_index=True)
    d["Project bank"] = d["Bank"].isin(PROJECT)
    # transition / non-comparable years (like AU's NBFC year in Part A)
    d["Exclude from models"] = False
    for b, fy, why in [("AU Small Finance Bank", 2017, "NBFC year (Part A rule)"),
                       ("Equitas Small Finance Bank", 2017, "SFB transition year (banking operations began in FY2016-17)"),
                       ("Ujjivan Small Finance Bank", 2017, "SFB transition year (deposits Rs 206 cr; loan-to-deposit 30.9x)")]:
        m = (d["Bank"] == b) & (d["FY_End"] == fy)
        d.loc[m, "Exclude from models"] = True
        log.append((b, f"FY{fy - 1}-{str(fy)[-2:]}", "row", "Excluded from models (kept in tables)", why))
    # flags only (values left as supplied)
    flags = [("Karur Vysya Bank", "all years", "Total Assets / Deposits / Net Profit / Market Cap",
              "FLAG: amounts look about 10x smaller than the bank's published balance sheet; verify units with Group 7", ""),
             ("Karur Vysya Bank", "FY2019-21", "Return_Avg / Vol_Avg", "FLAG: very large stock moves (-72%, +175%; volatility 92%)", "verify"),
             ("Jammu & Kashmir Bank", "FY2017-19", "Vol_Avg", "FLAG: volatility above 120% a year", "verify"),
             ("Citibank (India)", "all years", "Market Cap / Return / Volatility / P/B", "Unlisted in India: no stock-market data", ""),
             ("Citibank (India)", "FY2022-23", "ROE", "FLAG: ROE 38.6% (one-year spike)", "verify"),
             ("Ujjivan Small Finance Bank", "FY2017-19", "Loan-to-Deposit", "FLAG: above 1.4x in early SFB years", "early deposit base")]
    log += flags
    # 0/1 outcomes rebuilt on the 14-bank pool (same method as Part A)
    m = ~d["Exclude from models"]
    d["NIM_valid"] = d["NIM"]
    z = lambda s: (s - s[m].mean()) / s[m].std()
    roe_w = d["ROE"].clip(d.loc[m, "ROE"].quantile(0.05), d.loc[m, "ROE"].quantile(0.95))
    d["Comp_Z"] = pd.concat([z(d["ROA"]), z(roe_w), z(d["NIM_valid"])], axis=1).mean(axis=1)
    ln = lambda s: np.log1p(s.where(s > -1))
    d["Comp_LN"] = pd.concat([ln(d["ROA"]), ln(d["ROE"]), ln(d["NIM_valid"])], axis=1).mean(axis=1)
    d["Comp_MCap"] = d["MarketCap"]
    for k in ["Z", "LN", "MCap"]:
        comp = d["Comp_" + k]
        thr = comp[m].mean()
        d["Outcome_" + k] = np.where(comp.isna() | ~m, np.nan, (comp > thr).astype(float))
    d["Target"] = d["Outcome_Z"]
    d = d.sort_values(["Group", "Bank", "FY_End"]).reset_index(drop=True)
    d.to_csv(ROOT / "all_banks_annual.csv", index=False)
    pd.DataFrame(log, columns=["Bank", "Year", "Field", "Action / flag", "Detail"]).to_csv(ROOT / "all_banks_quality.csv", index=False)
    return d


if __name__ == "__main__":
    d = build()
    print(d.shape, d["Bank"].nunique(), "banks")
    print(d.groupby("Bank")[["ROA", "GNPA", "CRAR", "Comp_Z"]].median().round(3))
