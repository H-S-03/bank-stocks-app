"""Presentation helpers: one plotly theme, fixed bank colours, full-width charts followed by an interpretation box,
and event annotations on price charts."""
import html

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ACCENT = "#e5484d"          # crimson accent (matches the NMIMS red)
NAVY_BG = "#0b1220"         # page background
SURFACE = "#111b2e"         # chart / card surface
INK = "#e5e7eb"             # primary text on dark
MUTED = "#94a3b8"           # secondary text
GRIDC = "#223049"           # grid lines
# Fixed colour per bank (validated categorical palette, dark-surface steps; colour follows the entity, never its rank)
BANK_ORDER = ["Bank of Maharashtra", "South Indian Bank", "Punjab and Sindh Bank", "Federal Bank", "IDBI Bank",
              "AU Small Finance Bank"]
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
BANK_COLORS = dict(zip(BANK_ORDER, SERIES))
# Short codes shown inside charts (full names stay in tables and titles); a key is printed under each chart
SHORT = {"Bank of Maharashtra": "BOM", "South Indian Bank": "SIB", "Punjab and Sindh Bank": "PSB", "Federal Bank": "FB",
         "IDBI Bank": "IDBI", "AU Small Finance Bank": "AU SFB",
         # other class groups (14-bank file)
         "Citibank (India)": "CITI", "City Union Bank": "CUB", "Dhanlaxmi Bank": "DHAN", "Equitas Small Finance Bank": "EQUITAS",
         "Jammu & Kashmir Bank": "J&K", "Karnataka Bank": "KBL", "Karur Vysya Bank": "KVB", "Ujjivan Small Finance Bank": "UJJIVAN"}
GREY = "#7c8799"
GOOD, BAD = "#22c55e", "#ef4444"

EVENT_COLORS = {"Monetary policy": "#9887ef", "Market shock": "#ef4444", "Global": "#e76624",
                "Policy": "#338ced", "Banking sector": "#a1887f", "Bank-specific": "#0aac23",
                "Corporate action": "#78909c"}


def setup_theme():
    t = go.layout.Template(pio.templates["plotly_dark"])
    t.layout.font = dict(family="Source Sans Pro, Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=INK)
    t.layout.title = dict(font=dict(size=17, color="#f8fafc"), x=0, xanchor="left", y=0.97)
    t.layout.colorway = SERIES
    t.layout.paper_bgcolor = SURFACE
    t.layout.plot_bgcolor = SURFACE
    t.layout.margin = dict(l=60, r=30, t=60, b=125)
    t.layout.height = 470
    t.layout.hoverlabel = dict(bgcolor="#1e293b", font_size=12, font_color=INK, bordercolor="#334155")
    t.layout.legend = dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0, title_text="", bgcolor="rgba(0,0,0,0)")
    t.layout.xaxis = dict(automargin=True, showgrid=False, linecolor="#334155", ticks="outside", tickcolor="#334155", zeroline=False,
                          color=MUTED)
    t.layout.yaxis = dict(automargin=True, gridcolor=GRIDC, zeroline=False, linecolor="#334155", color=MUTED)
    t.layout.polar = dict(bgcolor=SURFACE, radialaxis=dict(gridcolor=GRIDC, color=MUTED), angularaxis=dict(gridcolor=GRIDC, color=INK))
    t.data.scatter = [go.Scatter(line=dict(width=2))]
    pio.templates["fa"] = t
    pio.templates.default = "fa"
    import plotly.express as px
    px.defaults.template = "fa"
    px.defaults.color_discrete_sequence = SERIES


def colors_for(cols):
    """Colour map for a list of series names; banks keep their fixed colour, other names get the next free slot."""
    out, free = {}, [c for c in SERIES if c not in [BANK_COLORS.get(x) for x in cols]]
    for c in cols:
        out[c] = BANK_COLORS.get(c) or (free.pop(0) if free else GREY)
    return out


def insight(text, title="Interpretation", kind="info"):
    """Interpretation box shown directly under a chart. `text` is markdown (string or list of bullet strings)."""
    if isinstance(text, (list, tuple)):
        text = "\n".join(f"- {t}" for t in text if t)
    icon = {"info": "💡", "warn": "⚠️", "good": "✅"}[kind]
    with st.container(border=True):
        st.markdown(f"<span class='fa-insight-title'>{icon} {html.escape(title)}</span>", unsafe_allow_html=True)
        st.markdown(text)


def _short(v, used):
    if isinstance(v, str):
        out = v
        for full, code in SHORT.items():
            if full in out:
                out = out.replace(full, code)
                used.add(full)
        return out
    return v


def abbreviate(fig):
    """Replace full bank names with short codes in trace names, category axes, point labels and hover text.
    Returns the set of banks that were shortened (for the key under the chart)."""
    used = set()
    for tr in fig.data:
        if getattr(tr, "name", None):
            tr.name = _short(tr.name, used)
        for attr in ("x", "y", "text", "hovertext", "theta"):
            vals = getattr(tr, attr, None) if attr in tr else None
            if vals is None or isinstance(vals, str):
                if isinstance(vals, str):
                    tr[attr] = _short(vals, used)
                continue
            try:
                vals = list(vals)
            except TypeError:
                continue
            if any(isinstance(v, str) and v in SHORT or (isinstance(v, str) and any(f in v for f in SHORT)) for v in vals):
                tr[attr] = [_short(v, used) for v in vals]
    for ann in fig.layout.annotations or []:
        if ann.text and not ann.text.startswith("E"):
            ann.text = _short(ann.text, used)
    return used


def bank_key(used):
    if used:
        st.caption("Key: " + " · ".join(f"**{SHORT[b]}** = {b}" for b in SHORT if b in used))


def chart(fig, interpretation=None, title="Interpretation", key=None, kind="info", height=None):
    """Full-width chart (bank names shortened to codes, key underneath) immediately followed by its interpretation."""
    if height:
        fig.update_layout(height=height)
    used = abbreviate(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=key)
    bank_key(used)
    if interpretation:
        insight(interpretation, title=title, kind=kind)


def page_header(title, subtitle=None):
    st.title(title)
    if subtitle:
        st.markdown(f"<p class='fa-sub'>{subtitle}</p>", unsafe_allow_html=True)


def add_events(fig, events, start=None, end=None, bank=None, label=True, row=None, col=None):
    """Dashed vertical lines with hover-able markers for events inside the plotted window.
    bank=None shows all events; otherwise only market-wide events and those that name this bank."""
    if events is None or len(events) == 0:
        return fig
    ev = events.copy()
    if bank is not None:
        ev = ev[(ev["Banks"] == "All") | ev["Banks"].str.contains(bank, regex=False)]
    if start is not None:
        ev = ev[ev["Reaction date"] >= pd.Timestamp(start)]
    if end is not None:
        ev = ev[ev["Reaction date"] <= pd.Timestamp(end)]
    for i, (_, e) in enumerate(ev.iterrows()):
        c = EVENT_COLORS.get(e["Category"], GREY)
        kw = dict(row=row, col=col) if row else {}
        fig.add_vline(x=e["Reaction date"], line=dict(color=c, width=1, dash="dot"), opacity=0.7, **kw)
        if label:
            fig.add_annotation(x=e["Reaction date"], y=1.0 - 0.055 * (i % 4), yref="paper", text=f"E{i + 1}",
                               showarrow=False, font=dict(size=10, color="white"), bgcolor=c, borderpad=2,
                               hovertext=f"<b>{e['Event']}</b><br>{e['Reaction date']:%d %b %Y} · {e['Category']}",
                               **({} if not row else dict(row=row, col=col)))
    fig._event_legend = ev.reset_index(drop=True)
    return fig


def event_legend(fig):
    """Compact key (E1, E2, ...) for the events drawn by add_events."""
    ev = getattr(fig, "_event_legend", None)
    if ev is None or len(ev) == 0:
        return
    items = " · ".join(f"<span style='background:{EVENT_COLORS.get(r['Category'], GREY)};color:white;border-radius:3px;"
                       f"padding:0 4px;font-size:11px'>E{i + 1}</span> {html.escape(r['Event'])} "
                       f"({r['Reaction date']:%d-%b-%y})" for i, r in ev.iterrows())
    st.markdown(f"<div style='font-size:12.5px;line-height:1.9'>{items}</div>", unsafe_allow_html=True)


CSS = """
<style>
.fa-sub { color:#94a3b8; font-size:1.02rem; margin-top:-.4rem; }
.fa-insight-title { font-weight:700; font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:#e5484d; }
.fa-card { border-radius:18px; padding:22px 22px 10px 22px; background:linear-gradient(160deg,#16223a 0%,#111b2e 100%);
           border:1px solid rgba(148,163,184,.14); min-height:236px; transition:transform .15s ease, border-color .15s ease; }
.fa-card:hover { transform:translateY(-2px); border-color:rgba(229,72,77,.55); }
.fa-card .fa-kicker { color:#e5484d; font-size:.72rem; font-weight:700; letter-spacing:.22em; text-transform:uppercase; }
.fa-card h4 { margin:.45rem 0 .5rem 0; font-size:1.15rem; color:#f8fafc; }
.fa-card p { color:#94a3b8; font-size:.9rem; line-height:1.55; margin-bottom:.6rem; }
.fa-kicker { color:#e5484d; font-size:.74rem; font-weight:700; letter-spacing:.24em; text-transform:uppercase; }
.fa-pill { display:inline-block; background:rgba(229,72,77,.10); border:1px solid rgba(229,72,77,.45); color:#fca5a5;
           border-radius:999px; padding:4px 14px; margin:6px 6px 0 0; font-size:.78rem; font-weight:600; letter-spacing:.08em; }
.fa-ticker { display:flex; gap:10px; flex-wrap:wrap; }
.fa-tick { background:#111b2e; border:1px solid rgba(148,163,184,.14); border-radius:12px; padding:8px 12px; min-width:150px; }
.fa-tick b { color:#f8fafc; font-size:.86rem; } .fa-tick span { display:block; font-size:1.05rem; color:#e5e7eb; }
.fa-up { color:#22c55e !important; } .fa-dn { color:#ef4444 !important; }
</style>
"""
