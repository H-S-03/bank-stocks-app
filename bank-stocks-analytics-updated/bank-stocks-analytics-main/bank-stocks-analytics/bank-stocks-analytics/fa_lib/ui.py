"""Presentation helpers: one plotly theme, fixed bank colours, full-width charts followed by an interpretation box,
and event annotations on price charts."""
import html

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ACCENT = "#b71c1c"
# Fixed colour per bank (validated categorical palette, colour follows the entity, never its rank)
BANK_ORDER = ["Bank of Maharashtra", "South Indian Bank", "Punjab and Sindh Bank", "Federal Bank", "IDBI Bank",
              "AU Small Finance Bank"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BANK_COLORS = dict(zip(BANK_ORDER, SERIES))
GREY = "#8a8f98"
GOOD, BAD = "#2e7d32", "#c62828"

EVENT_COLORS = {"Monetary policy": "#6a4ce2", "Market shock": "#c62828", "Global": "#f47230",
                "Policy": "#257de0", "Banking sector": "#8d6e63", "Bank-specific": "#008a17",
                "Corporate action": "#607d8b"}


def setup_theme():
    t = go.layout.Template(pio.templates["plotly_white"])
    t.layout.font = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#1f2937")
    t.layout.title = dict(font=dict(size=17, color="#111827"), x=0, xanchor="left", y=0.97)
    t.layout.colorway = SERIES
    t.layout.paper_bgcolor = "#ffffff"
    t.layout.plot_bgcolor = "#ffffff"
    t.layout.margin = dict(l=60, r=30, t=60, b=125)
    t.layout.height = 470
    t.layout.hoverlabel = dict(bgcolor="white", font_size=12)
    t.layout.legend = dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0, title_text="")
    t.layout.xaxis = dict(showgrid=False, linecolor="#c7ccd4", ticks="outside", tickcolor="#c7ccd4", zeroline=False)
    t.layout.yaxis = dict(gridcolor="#eceff3", zeroline=False, linecolor="#c7ccd4")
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


def chart(fig, interpretation=None, title="Interpretation", key=None, kind="info", height=None):
    """Full-width chart immediately followed by its interpretation."""
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None, key=key)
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
.fa-sub { color:#4b5563; font-size:1.02rem; margin-top:-.4rem; }
.fa-insight { border-left:4px solid #b71c1c; padding:2px 0 0 12px; margin-top:-6px; }
.fa-insight-title { font-weight:700; font-size:.82rem; letter-spacing:.06em; text-transform:uppercase; color:#b71c1c; }
.fa-insight-end { height:10px; }
.fa-card { border-radius:16px; padding:18px 18px 8px 18px; background:rgba(255,255,255,.85);
           box-shadow:0 2px 10px rgba(15,23,42,.08); border-top:4px solid #b71c1c; min-height:190px; }
.fa-card h4 { margin:0 0 .35rem 0; font-size:1.08rem; }
.fa-card p { color:#4b5563; font-size:.9rem; margin-bottom:.6rem; }
.fa-hero { padding:34px 36px; border-radius:20px; color:white;
           background:linear-gradient(120deg,#7f1d1d 0%,#b71c1c 45%,#1e3a8a 100%); box-shadow:0 8px 30px rgba(127,29,29,.25); }
.fa-hero h1 { color:white !important; border:none !important; font-size:2.2rem; margin-bottom:.2rem; }
.fa-hero p { color:#fde8e8; font-size:1.05rem; margin:.2rem 0; }
.fa-pill { display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.35);
           border-radius:999px; padding:2px 12px; margin:6px 6px 0 0; font-size:.85rem; }
</style>
"""
