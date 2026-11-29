"""Yelp Sentiment Analytics: Phase 4 dashboard.

Run from the repository root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Yelp Sentiment Analytics",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from core import data  # noqa: E402
from ui import components as ui  # noqa: E402
from ui import nav  # noqa: E402
from views import about, model_results, overview, try_it  # noqa: E402

PAGES = {
    "overview": st.Page(overview.render, title="Overview", url_path="overview", default=True),
    "model-results": st.Page(model_results.render, title="Model Results", url_path="model-results"),
    "try-it": st.Page(try_it.render, title="Try It Yourself", url_path="try-it"),
    "about": st.Page(about.render, title="About", url_path="about"),
}
nav.register(PAGES)
current = st.navigation(list(PAGES.values()), position="hidden")
slug = next(key for key, page in PAGES.items() if page.url_path == current.url_path)

ui.inject_theme()

# data mode shown in the top bar and footer
sources = list(data.sources().values())
live = sum(t.source == "live" for t in sources)
recorded = sum(t.source == "recorded" for t in sources)
if live == len(sources):
    mode, mode_cls = "Live data · Spark exports", "live"
elif live and recorded:
    mode, mode_cls = f"Spark exports · {recorded} recorded table{'s' if recorded > 1 else ''}", "live"
elif recorded:
    mode, mode_cls = "Recorded results", ""
else:
    mode, mode_cls = "No data found", ""

with st.container(key="topbar", horizontal=True, vertical_alignment="center"):
    ui.show(f'<div class="brand"><span class="brand-mark">{ui.svg(ui.MARK)}</span><span>'
            f'<span class="brand-name">Yelp Sentiment Analytics</span><br>'
            f'<span class="brand-sub">6.3M reviews · Apache Spark</span></span></div>')
    with st.container(key="nav", horizontal=True, width="content", gap=None):
        for key, page in PAGES.items():
            state = "on" if key == slug else "off"
            with st.container(key=f"nav-{key}-{state}", width="content"):
                st.page_link(page, label=page.title)
    ui.show(f'<span class="data-pill {mode_cls}" title="Where the numbers on this page come from"><i></i>{mode}</span>')

with st.container(key=f"page-{slug}"):
    current.run()

ui.show(ui.footer(mode))
