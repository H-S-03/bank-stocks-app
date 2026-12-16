"""Event window on a value index, with day / week / month steps and calendar dates for every point."""
import numpy as np
import pandas as pd

UNITS = {"Days": "d", "Weeks": "w", "Months": "m"}
LIMITS = {"Days": (250, 250), "Weeks": (104, 104), "Months": (36, 36)}     # max periods before / after
DEFAULTS = {"Days": (-10, 20), "Weeks": (-8, 12), "Months": (-6, 6)}


def event_window(returns, event_date, before, after, interval="Days"):
    """returns: daily simple returns (DatetimeIndex). before < 0 < after, in units of `interval`.
    Every point is the portfolio value relative to the close on the trading day before the event (day −1 = 0%).
    Days count trading days; weeks and months step in calendar time from the event day and take the last close on or
    before that date. Returns (frame with Offset, Date, Return; event day; list of notes)."""
    r = returns.dropna()
    v = (1 + r).cumprod()
    notes = []
    pos = int(v.index.searchsorted(pd.Timestamp(event_date)))
    if pos >= len(v):
        return pd.DataFrame(columns=["Offset", "Date", "Return"]), None, ["The event is after the last available price."]
    if pos == 0:
        return pd.DataFrame(columns=["Offset", "Date", "Return"]), None, ["No price before the event to measure from."]
    day0 = v.index[pos]
    base = v.iloc[pos - 1]
    rows = []
    for k in range(int(before), int(after) + 1):
        if interval == "Days":
            i = pos + k
            if i < 0 or i >= len(v):
                continue
            d, val = v.index[i], v.iloc[i]
        else:
            target = day0 + (pd.Timedelta(days=7 * k) if interval == "Weeks" else pd.DateOffset(months=k))
            if target < v.index[0] or target > v.index[-1]:
                continue
            j = int(v.index.searchsorted(target, side="right")) - 1   # last close on or before the target date
            if k == 0:
                j = pos
            d, val = v.index[j], v.iloc[j]
        rows.append({"Offset": k, "Date": d, "Return": val / base - 1})
    out = pd.DataFrame(rows).drop_duplicates("Date", keep="last") if rows else pd.DataFrame(columns=["Offset", "Date", "Return"])
    if len(out):
        if out["Offset"].min() > before:
            notes.append(f"Data starts later than requested: window begins at {out['Offset'].min():+d}{UNITS[interval]}.")
        if out["Offset"].max() < after:
            notes.append(f"Data ends earlier than requested: window ends at {out['Offset'].max():+d}{UNITS[interval]}.")
    return out.reset_index(drop=True), day0, notes


def tick_labels(win, day0, interval, max_ticks=9):
    """Tick positions (offsets, evenly spaced) and two-line labels: calendar date + offset; the event tick shows its date."""
    n = len(win)
    step = max(1, int(np.ceil(n / max_ticks)))
    zero = win.index[win["Offset"] == 0]
    priority = ([int(zero[0])] if len(zero) else []) + [0, n - 1] + list(range(0, n, step))
    idx = []
    for i in priority:   # keep a tick only if it is far enough from the ones already kept (event, ends first)
        if all(abs(i - j) >= max(1, 0.8 * step) for j in idx):
            idx.append(i)
    vals, text = [], []
    u = UNITS[interval]
    for i in sorted(idx):
        d, k = win.loc[i, "Date"], int(win.loc[i, "Offset"])
        vals.append(k)
        text.append(f"<b>Event</b><br><b>{d:%d-%b-%y}</b>" if k == 0 else f"{d:%d-%b-%y}<br>{k:+d}{u}")
    return vals, text
