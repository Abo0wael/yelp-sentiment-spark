"""Reusable UI building blocks. Each helper returns an HTML string (rendered
with `show()`), so pages compose them freely. All user or model text passes
through `esc()`. Styling lives in dashboard/static/theme.css, motion in
ui/assets/motion.js."""

from __future__ import annotations

import base64
import json
import random
import re
from pathlib import Path

import streamlit as st

from core.data import Table
from core.fmt import esc

ASSETS = Path(__file__).parent / "assets"
STYLESHEET = Path(__file__).parents[1] / "static" / "theme.css"

MARK = ('<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.9" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M4 17V9m5 8V5m5 12v-6m5 6V8"/></svg>')


def _asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def _bootstrap() -> str:
    # st.html sanitizes with DOMPurify, which drops <style> elements, so the stylesheet
    # is served from dashboard/static/ and linked once in <head>; the version stamp
    # (file modification time) makes the browser fetch it again after an edit.
    version = int(STYLESHEET.stat().st_mtime)
    href = json.dumps(f"app/static/theme.css?v={version}")
    install = ("(()=>{let l=document.getElementById('ys-theme');"
               "if(!l){l=document.createElement('link');l.id='ys-theme';l.rel='stylesheet';document.head.appendChild(l);}"
               f"const h={href};if(l.getAttribute('href')!==h)l.setAttribute('href',h);}})();")
    code = f"{install}\n{_asset('motion.js')}"
    # DOMPurify drops a script whose text contains "<" followed by a letter, "/" or "!".
    if re.search(r"<[A-Za-z/!]", code):
        raise ValueError("motion.js must not contain '<' followed by a letter, '/' or '!'")
    return f"<script>{code}</script>"


def inject_theme() -> None:
    """Global CSS and the motion runtime. The string is identical on every rerun,
    so Streamlit keeps the node and the script runs once per browser session."""
    st.html(_bootstrap(), unsafe_allow_javascript=True)


def svg(markup: str, cls: str = "svg-slot") -> str:
    """Streamlit's sanitizer removes <svg>, so SVG travels base64-encoded in a data
    attribute and motion.js decodes it into the page (see hydrateSvg)."""
    encoded = base64.b64encode(markup.encode("utf-8")).decode("ascii")
    return f'<span class="{cls}" data-svg="{encoded}"></span>'


def show(markup: str) -> None:
    """Render trusted template markup. The default sanitizer removes inline SVG,
    so templates are rendered unsanitized; every value that comes from a user,
    a file or a model is escaped with esc() before it reaches a template."""
    st.html(markup, unsafe_allow_javascript=True)


# ---------------------------------------------------------------- type & reveal

def words(text: str, start: int = 0, accent: set[str] | None = None) -> tuple[str, int]:
    """Split text into word masks; returns (html, next_index)."""
    out, i = [], start
    for word in text.split():
        cls = ' class="accent"' if accent and word.strip(".,!?“”") in accent else ""
        out.append(f'<span class="w"><span{cls} style="--i:{i}">{esc(word)}</span></span>')
        i += 1
    return " ".join(out), i


def reveal(lines: list[str], tag: str = "h2", cls: str = "h2", *, accent: set[str] | None = None,
           now: bool = False, delay_ms: int = 0, center: bool = False) -> str:
    """Heading revealed word by word. `now=True` plays on mount (page openers);
    otherwise it plays when the heading scrolls into view."""
    parts, i = [], 0
    for line in lines:
        html, i = words(line, i, accent)
        parts.append(html)
    state = " in" if now else ""
    align = " center" if center else ""
    return (f'<{tag} class="{cls} rv{state}{align}" style="--d:{delay_ms}ms" aria-label="{esc(" ".join(lines))}">'
            + "<br>".join(parts) + f"</{tag}>")


def section_head(title: list[str], lede: str = "", *, center: bool = False, accent: set[str] | None = None) -> str:
    """Heading that reveals word by word, then brightens as it nears the reading line."""
    c = " center" if center else ""
    lede_html = f'<p class="lede reveal" style="--d:260ms">{lede}</p>' if lede else ""
    return f'<div class="section-head{c}" data-bright>{reveal(title, accent=accent, center=center)}{lede_html}</div>'


def opener(kicker: str, title: list[str], lede: str, *, aside: str = "", cls: str = "") -> str:
    """Left-aligned page opening. Each page passes its own `aside` (a ring, a figure),
    so pages do not share one hero template."""
    side = f'<div class="opener-aside">{aside}</div>' if aside else ""
    return (f'<header class="opener {cls}{" has-aside" if aside else ""}">'
            f'<div class="opener-copy"><p class="kicker">{esc(kicker)}</p>'
            + reveal(title, tag="h1", cls="h1", now=True, delay_ms=180)
            + f'<p class="lede opener-lede">{lede}</p></div>{side}</header>')


def ring(parts: list[tuple[float, str]], *, size: int = 220, stroke: float = 3.2, cls: str = "ring",
         gap: float = 0.8, track: bool = True) -> str:
    """SVG ring. parts: (fraction 0..1, CSS colour). Each arc draws with --draw (0..1),
    animated by CSS or driven by scroll; the default is the finished ring."""
    r = 50 - stroke / 2 - 1
    arcs, start = [], 0.0
    for i, (frac, color) in enumerate(parts):
        length = max(frac * 100 - (gap if len(parts) > 1 else 0), 0.1)
        arcs.append(f'<circle class="arc" cx="50" cy="50" r="{r:.2f}" pathLength="100" '
                    f'style="--len:{length:.2f};--off:{-start:.2f};--a0:{start / 100:.4f};--af:{max(frac, 0.0001):.4f};--k:{i};stroke:{color}" />')
        start += frac * 100
    base = f'<circle class="track" cx="50" cy="50" r="{r:.2f}" />' if track else ""
    return svg(f'<svg class="{cls}" viewBox="0 0 100 100" width="{size}" height="{size}" aria-hidden="true" '
               f'style="--sw:{stroke}">{base}{"".join(arcs)}</svg>')


def meridian(points: list[tuple[float, str, str]], *, label_left: str = "Negative", label_right: str = "Positive",
             mid_label: str = "0.5") -> str:
    """The shared Negative ↔ Positive line. points: (position 0..1, short label, tone 'pos'|'neg')."""
    dots = "".join(
        f'<span class="mer-pt {tone}{" up" if i % 2 else ""}" style="--p:{p * 100:.1f}%;--k:{i}" tabindex="0">'
        f'<i></i><b>{esc(text)}</b></span>'
        for i, (p, text, tone) in enumerate(points))
    return (f'<div class="meridian reveal-bars"><div class="mer-line"><span class="mer-mid"></span>{dots}</div>'
            f'<div class="mer-axis"><span>{esc(label_left)}</span><span>{esc(mid_label)}</span>'
            f'<span>{esc(label_right)}</span></div></div>')


# ---------------------------------------------------------------- stage

def particles(count: int = 14, seed: int = 7) -> str:
    rnd = random.Random(seed)
    dots = []
    for _ in range(count):
        dots.append(
            f'<i style="--x:{rnd.uniform(8, 92):.1f}%;--y:{rnd.uniform(18, 92):.1f}%;'
            f'--s:{rnd.choice([1.5, 2, 2, 2.5]):.1f}px;--o:{rnd.uniform(0.14, 0.34):.2f};'
            f'--dur:{rnd.uniform(14, 26):.1f}s;--delay:{rnd.uniform(0.6, 1.8):.2f}s;--dx:{rnd.uniform(-14, 14):.0f}px"></i>')
    return f'<div class="particles" aria-hidden="true">{"".join(dots)}</div>'


def stage(inner: str, *, compact: bool = False, with_particles: bool = False) -> str:
    cls = "stage compact" if compact else "stage"
    extra = particles() if with_particles else ""
    return f'<section class="{cls}"><div class="beam" aria-hidden="true"></div>{extra}{inner}</section>'


def cta_links(primary: tuple, secondary: tuple | None = None, key: str = "cta") -> None:
    """Pill call-to-actions that navigate inside the app (st.page_link keeps the
    session). primary/secondary: (page, label)."""
    with st.container(key=key, horizontal=True, horizontal_alignment="center"):
        with st.container(key=f"{key}-primary", width="content"):
            st.page_link(primary[0], label=primary[1])
        if secondary:
            with st.container(key=f"{key}-ghost", width="content"):
                st.page_link(secondary[0], label=secondary[1])


# ---------------------------------------------------------------- stats

def count(value: float, decimals: int = 0, *, prefix: str = "", suffix: str = "", start: float | None = None,
          dur: int = 1800) -> str:
    """Number that counts up when it enters the view. The final value is the
    server-rendered text, so it is correct without JavaScript."""
    shown = f"{value:,.{decimals}f}"
    frm = f' data-from="{start}"' if start is not None else ""
    unit = f'<span class="unit">{esc(suffix)}</span>' if suffix else ""
    return (f'<span data-count="{value}" data-dec="{decimals}" data-dur="{dur}"{frm}>{esc(prefix)}'
            f'<span class="cnum">{shown}</span>{unit}</span>')


def stat_grid(items: list[tuple[str, str, str]]) -> str:
    """items: (value_html, label, note)."""
    cells = "".join(
        f'<div class="stat lit"><div class="stat-v">{v}</div><div class="stat-k">{esc(k)}</div>'
        f'<div class="stat-n">{n}</div></div>' for v, k, n in items)
    return f'<div class="stat-grid lit-group reveal">{cells}</div>'


# ---------------------------------------------------------------- notes & states

def source_note(table: Table | None = None, text: str = "") -> str:
    if table is not None:
        if table.source == "live":
            return f'<div class="source">Source: {esc(table.detail)}</div>'
        if table.source == "recorded":
            subset = "" if table.complete else " · subset printed in the notebook"
            return f'<div class="source recorded"><span><b>Recorded results</b> {esc(table.detail.replace("Recorded results", "").strip(" ·"))}{subset}</span></div>'
        return ""
    where = text.strip().lstrip("·").strip()
    return f'<div class="source recorded"><span><b>Recorded results</b> from {esc(where)}</span></div>'


def empty_state(title: str, detail: str, fix: str = "") -> str:
    fix_html = f"<p>To fix: <code>{esc(fix)}</code></p>" if fix else ""
    return f'<div class="empty"><h4>{esc(title)}</h4><p>{esc(detail)}</p>{fix_html}</div>'


def missing_table(table: Table) -> str:
    return empty_state("This section has no data",
                       f"{table.detail}. The recorded-results fallback is turned off (YELP_USE_RECORDED=0).",
                       "Copy yelp_project/dashboard_data next to the repo, or set YELP_PROJECT_DIR")


def giant(parts: list[tuple[str, str]]) -> str:
    """Huge type that travels sideways with scroll. parts: (text, 'hi'|'lo'|'')"""
    spans = []
    for idx, (text, tone) in enumerate(parts):
        if idx:
            spans.append('<i class="g-sep"></i>')
        cls = f' class="g-{tone}"' if tone else ""
        spans.append(f"<span{cls}>{esc(text)}</span>")
    label = " ".join(t for t, _ in parts)
    return (f'<div class="giant" data-scrollx role="img" aria-label="{esc(label)}">'
            f'<div class="giant-track" aria-hidden="true">{"".join(spans)}</div></div>')


REPO_URL = "https://github.com/Abo0wael/yelp-sentiment-spark"
LIVE_URL = "https://yelp-sentiment-spark.streamlit.app/"
DATASET_URL = "https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset"


def footer(mode: str) -> str:
    return (f'<footer class="footer"><span>Yelp Sentiment Analytics · Big Data course project · '
            f'Data: <a href="{DATASET_URL}" target="_blank" rel="noopener">Yelp Open Dataset</a> by Yelp Inc. '
            f'(academic, non-commercial use) · <a href="{REPO_URL}" target="_blank" rel="noopener">Code on GitHub</a>'
            f' · <a href="{LIVE_URL}" target="_blank" rel="noopener">Live demo</a></span>'
            f'<span>{esc(mode)} · Apache Spark 4.0.5 · Streamlit</span></footer>')
