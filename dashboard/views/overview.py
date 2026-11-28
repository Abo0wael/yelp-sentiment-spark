"""Overview: the dataset, how it changed over time, and where sentiment differs.

Layout ("The Meridian", design/creative-direction-02.md):
opening → collapse into the 74.4% ring → stars to labels → voices → timeline reel →
paper chapter (review length) → map by year → rankings.
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import streamlit as st

from core import data
from core.facts import DATASET, STARS, TEXT_FINDINGS, TRAINING
from core.fmt import compact, esc, num, pct
from ui import components as ui
from ui import nav

TIMELINE_STEPS = [  # (first year, last year, title)
    (2005, 2009, "A small start"),
    (2010, 2014, "Yelp goes mainstream"),
    (2015, 2019, "The peak"),
    (2020, 2020, "COVID-19"),
    (2021, 2022, "Recovery, and a tougher crowd"),
]

# Approximate tile positions (column, row). The dataset covers the metro areas of these
# states and one Canadian province, so the map shows only them.
STATE_TILES = {
    "AB": ("Alberta (Canada)", 1, 0), "ID": ("Idaho", 1, 1), "IL": ("Illinois", 5, 1), "IN": ("Indiana", 6, 1),
    "PA": ("Pennsylvania", 8, 1), "NJ": ("New Jersey", 9, 1), "CA": ("California", 0, 2), "NV": ("Nevada", 1, 2),
    "MO": ("Missouri", 5, 2), "DE": ("Delaware", 9, 2), "AZ": ("Arizona", 1, 3), "TN": ("Tennessee", 6, 3),
    "LA": ("Louisiana", 5, 4), "FL": ("Florida", 8, 5),
}
MIN_TILE_REVIEWS = 300      # fewer reviews than this in the chosen period: the tile is shown as "too few"
DIVERGING_RANGE = 0.06      # ±6 points from the national share = full colour


def render() -> None:
    _opening()
    _collapse()
    _stars()
    _voices()
    _timeline()
    _paper()
    _geo()
    _explorer()


# ---------------------------------------------------------------- opening + collapse

def _opening() -> None:
    lede = ("We cleaned, labelled and analysed every Yelp review written between 2005 and 2022 with PySpark, "
            "then trained a model that reads a review and decides whether it is positive or negative.")
    ui.show(ui.opener("Yelp Open Dataset, 2005 to 2022", ["Every Yelp review,", "read by Apache Spark"], lede,
                      cls="ov-open"))
    ui.cta_links((nav.page("try-it"), "Try the classifier"), (nav.page("model-results"), "See model results"))


def _collapse() -> None:
    d = DATASET
    total = d["clean_reviews"]
    pos, neg = d["positive"] / total, d["negative"] / total
    ring = ui.ring([(pos, "var(--pos)"), (neg, "var(--neg)")], size=420, stroke=2.4, cls="ring collapse-ring")
    ratio = d["positive"] / d["negative"]
    ui.show(f"""
    <section class="collapse" data-scrub aria-label="Sentiment split of the labelled reviews">
      <p class="sr-only">{num(total)} labelled reviews: {pct(pos)} positive ({num(d["positive"])}),
        {pct(neg)} negative ({num(d["negative"])}).</p>
      <div class="collapse-stage" aria-hidden="true">
        <div class="collapse-core">
          <div class="echo"><i></i><i></i><i></i></div>
          {ring}
        </div>
        <div class="collapse-num"><span>{num(total)}</span></div>
        <div class="collapse-unit">labelled reviews</div>
        <div class="collapse-side l"><b><span class="dotk" style="--c:var(--pos)"></span>{pct(pos)}</b>
          <span>Positive</span><small>{num(d["positive"])} reviews with 4 or 5 stars</small></div>
        <div class="collapse-side r"><b><span class="dotk" style="--c:var(--neg)"></span>{pct(neg)}</b>
          <span>Negative</span><small>{num(d["negative"])} reviews with 1 or 2 stars</small></div>
        <p class="collapse-cap">About {ratio:.1f} positive reviews for every negative one.
          {num(d["removed_neutral"])} three-star reviews were set aside as neutral.</p>
      </div>
    </section>""")


def _stars() -> None:
    d = DATASET
    rows = [(s, lab, n) for s, lab, n, _ in STARS] + [(3, None, d["removed_neutral"])]
    rows.sort(key=lambda r: -r[0])
    top = max(n for _, _, n in rows)
    raw = d["raw_reviews"]
    ladder = "".join(
        f'<div class="ladder-row{" off" if lab is None else ""}" style="--k:{i}">'
        f'<span class="lbl">{"★" * s}<span class="lbl-n">{s} star{"s" if s > 1 else ""}</span></span>'
        f'<span class="hbar"><i style="--w:{n / top * 100:.1f}%;--c:{"var(--pos)" if lab == 1 else "var(--neg)" if lab == 0 else "transparent"}"></i></span>'
        f'<span class="v">{compact(n)}<small>{pct(n / raw)}</small></span>'
        f'<span class="tag">{"Positive" if lab == 1 else "Negative" if lab == 0 else "Removed"}</span></div>'
        for i, (s, lab, n) in enumerate(rows))
    head = ui.section_head(["The stars", "became the labels"],
                           "Reviews with 4 or 5 stars are Positive, 1 or 2 stars Negative. Three-star reviews are "
                           "mixed, so they were removed to give the model a clear two-class task.")
    note = (f'<p class="small">The classes are unbalanced, so Phase 3 trains with class weights: each negative '
            f'review counts {TRAINING["weight_negative"]} and each positive review {TRAINING["weight_positive"]}. '
            f'Models are judged on F1 and on how many negative reviews they find, not on accuracy.</p>')
    ui.show(f'<div class="section split-2"><div>{head}{note}</div>'
            f'<div class="ladder reveal-bars" role="img" aria-label="Reviews per star rating">{ladder}'
            f'<p class="ladder-foot">Share of all {num(raw)} raw reviews</p></div></div>'
            + ui.source_note(text="02_spark_processing.ipynb"))


# ---------------------------------------------------------------- voices (depth sandwich)

# (left %, top %, depth plane 1 = front .. 3 = back, rotation deg)
_VOICE_SLOTS = [  # the centre (the giant type) stays clear except where a front card overlaps its edge
    (3, 6, 2, -3), (37, 1, 1, -2), (70, 8, 3, 4), (78, 42, 1, 3), (1, 44, 3, -4),
    (14, 70, 1, 2), (46, 77, 2, -3), (80, 79, 3, 2), (21, 25, 3, 2),
]


def _pick_voices(df: pd.DataFrame, n: int = 9) -> pd.DataFrame:
    """Short real reviews, in the dataset's own proportion (about 3 positive : 1 negative).
    The order is a stable hash of the review id, so the same reviews appear on every run."""
    df = df[(df.text.str.len().between(40, 165)) & (df.stars != 3)].copy()
    df["h"] = df.review_id.map(lambda r: hashlib.md5(str(r).encode()).hexdigest())
    df = df.sort_values("h")
    n_neg = max(1, round(n * DATASET["negative"] / DATASET["clean_reviews"]))
    pick = pd.concat([df[df.label == 0].head(n_neg), df[df.label == 1].head(n - n_neg)])
    return pick.sort_values("h").head(n)


def _voices() -> None:
    table = data.load_v2("example_reviews")
    if not table.ok:
        return
    pick = _pick_voices(table.df)
    cards = []
    for (left, top, depth, rot), r in zip(_VOICE_SLOTS, pick.itertuples()):
        tone = "pos" if int(r.label) == 1 else "neg"
        stars = int(r.stars)
        where = f"{esc(str(r.city))}, {esc(str(r.state))} · {int(r.year)}"
        cards.append(
            f'<figure class="vc d{depth} {tone}" style="--x:{left}%;--y:{top}%;--rot:{rot}deg" data-depth="{depth}">'
            f'<div class="vc-top"><span class="vc-stars" aria-label="{stars} stars">{"★" * stars}'
            f'<span class="dim">{"★" * (5 - stars)}</span></span><span class="vc-tag">{"Positive" if tone == "pos" else "Negative"}</span></div>'
            f'<blockquote dir="auto">{esc(r.text.strip())}</blockquote><figcaption>{where}</figcaption></figure>')
    ui.show(f"""
    <section class="voices reveal" data-depth-scene aria-label="Nine real reviews from the dataset">
      <div class="voices-type" aria-hidden="true"><span>6.3 million</span><span>opinions</span></div>
      <div class="voices-field">{''.join(cards)}</div>
    </section>
    <div class="source">Real reviews, unedited: {len(pick)} of the {num(len(table.df))} sample reviews in
      dashboard_data/v2/example_reviews</div>""")


# ---------------------------------------------------------------- timeline reel

def _timeline() -> None:
    table = data.load("yearly_stats")
    head = ui.section_head(["How Yelp grew,", "and grew harder to please"],
                           "Scroll through 2005–2022. Each era lights up its years: stems show reviews per year, "
                           "the teal line the share that were positive.")
    if not table.ok:
        ui.show('<div class="section">' + head + ui.missing_table(table) + "</div>")
        return

    df = table.df.sort_values("year").reset_index(drop=True)
    df["year"] = df["year"].astype(int)
    by_year = df.set_index("year")

    def n(year):
        return num(by_year.loc[year, "n_reviews"]) if year in by_year.index else "n/a"

    def share(year):
        return pct(by_year.loc[year, "positive_share"]) if year in by_year.index else "n/a"

    def period(y0, y1):
        part = df[(df.year >= y0) & (df.year <= y1)]
        total = part.n_reviews.sum()
        return total, (part.n_reviews * part.positive_share).sum() / total if total else 0, len(part)

    texts = []
    years = set(by_year.index)
    if {2005, 2009} <= years:
        texts.append(f"In 2005 only <b>{n(2005)}</b> reviews were written, and <b>{share(2005)}</b> of them were "
                     f"positive. By 2009 the yearly volume had reached <b>{n(2009)}</b>.")
    if {2010, 2014} <= years:
        growth = by_year.loc[2014, "n_reviews"] / by_year.loc[2010, "n_reviews"]
        texts.append(f"Volume grows <b>{growth:.1f}×</b>, from <b>{n(2010)}</b> reviews in 2010 to <b>{n(2014)}</b> "
                     f"in 2014, while the positive share drifts down to <b>{share(2014)}</b>.")
    if {2015, 2019} <= years:
        total, s, count = period(2015, 2019)
        texts.append(f"Reviews peak at <b>{n(2019)}</b> in 2019. Across these {count} years Yelp averaged "
                     f"<b>{num(total / count)}</b> reviews a year, <b>{pct(s, 2)}</b> of them positive.")
    if {2019, 2020} <= years:
        drop = 1 - by_year.loc[2020, "n_reviews"] / by_year.loc[2019, "n_reviews"]
        texts.append(f"The pandemic cuts volume by <b>{pct(drop)}</b> to <b>{n(2020)}</b>. "
                     f"The people who still wrote were slightly less positive: <b>{share(2020)}</b>.")
    if {2021, 2022} <= years:
        full = df[df.year < 2022]
        lowest = full.loc[full.positive_share.idxmin(), "year"] == 2021
        tail = ", the lowest of any full year" if lowest else ""
        texts.append(f"2021 recovers to <b>{n(2021)}</b> reviews, but only <b>{share(2021)}</b> are positive{tail}. "
                     f"2022 holds just <b>{n(2022)}</b> reviews because the data ends in January.")
    if len(texts) != len(TIMELINE_STEPS):  # unexpected year range: one generic line per period
        texts = [f"{num(period(a, b)[0])} reviews, {pct(period(a, b)[1])} positive." for a, b, _ in TIMELINE_STEPS]

    dash = "–"
    reel = "".join(
        f'<div class="reel-item" data-s="{k}"><span class="yr">{a if a == b else f"{a}{dash}{b}"}</span>'
        f'<span class="t">{esc(title)}</span></div>'
        for k, (a, b, title) in enumerate(TIMELINE_STEPS))
    bodies = "".join(f'<p class="reel-p" data-s="{k}">{text}</p>' for k, text in enumerate(texts))
    triggers = "".join(f'<div class="reel-trigger" data-step="{k}"></div>' for k in range(len(TIMELINE_STEPS)))
    chart = _timeline_svg(df)
    ui.show(f"""<div class="section">{head}</div>
      <div class="reel" data-steps data-reel style="--n:{len(TIMELINE_STEPS)}">
        <div class="reel-stage">
          <div class="reel-left"><div class="reel-window"><div class="reel-list">{reel}</div></div>
            <div class="reel-bodies">{bodies}</div></div>
          <div class="reel-chart">
            <div class="tl-legend"><span class="h3">Reviews per year</span>
              <span class="legend" style="margin:0"><span><i style="--c:var(--pos)"></i>Positive share</span></span></div>
            {chart}{ui.source_note(table)}</div>
        </div>
        <div class="reel-triggers" aria-hidden="true">{triggers}</div>
      </div>""")
    with st.expander("Show the yearly table"):
        st.dataframe(_pretty_yearly(df), hide_index=True, width="stretch")


def _step_of(year: int) -> int:
    for k, (a, b, _) in enumerate(TIMELINE_STEPS):
        if a <= year <= b:
            return k
    return len(TIMELINE_STEPS) - 1


def _timeline_svg(df: pd.DataFrame) -> str:
    w, left, right = 640, 50, 16
    top, base = 26, 228            # volume area
    s_top, s_base = 262, 318       # positive-share strip
    height = 346
    years = df.year.tolist()
    span = (w - left - right) / max(1, len(years) - 1)
    xs = {y: left + i * span for i, y in enumerate(years)}
    vmax = max(df.n_reviews.max(), 1)
    nice = 250_000 if vmax > 500_000 else 100_000
    ymax = ((vmax // nice) + 1) * nice

    def vy(v):
        return base - (v / ymax) * (base - top)

    smin, smax = df.positive_share.min(), df.positive_share.max()
    pad = (smax - smin) * 0.15 or 0.01

    def sy(s):
        return s_base - (s - (smin - pad)) / ((smax + pad) - (smin - pad)) * (s_base - s_top)

    grid = []
    tick = 0
    while tick <= ymax:
        y = vy(tick)
        grid.append(f'<line x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}"/>'
                    f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{compact(tick) if tick else "0"}</text>')
        tick += nice
    grid.append(f'<text x="{left - 10}" y="{s_top + 4}" text-anchor="end">{pct(smax + pad, 0)}</text>'
                f'<text x="{left - 10}" y="{s_base + 4}" text-anchor="end">{pct(smin - pad, 0)}</text>'
                f'<line x1="{left}" x2="{w - right}" y1="{s_base}" y2="{s_base}"/>')

    label_years = {years[0], years[-1]} | {y for y in years if (y - years[0]) % 3 == 0}
    axis = "".join(f'<text x="{xs[y]:.1f}" y="{base + 18}" text-anchor="middle">{y}</text>'
                   for y in years if y in label_years and not (y == years[-1] - 1))

    # one value label per era (its last year, plus 2020), so small early years never collide
    key_years = {b for _, b, _ in TIMELINE_STEPS} | {2020, years[-1]}
    share_points = " ".join(f"{xs[y]:.1f},{sy(s):.1f}" for y, s in zip(df.year, df.positive_share))
    groups, idx_in_step = [], {}
    partial_year = years[-1] if len(years) > 1 and df.n_reviews.iloc[-1] < 0.2 * df.n_reviews.iloc[-2] else None
    for _, row in df.iterrows():
        y = int(row.year)
        k = _step_of(y)
        j = idx_in_step.get(k, 0)
        idx_in_step[k] = j + 1
        x, top_y = xs[y], vy(row.n_reviews)
        partial = " partial" if y == partial_year else ""
        label = compact(row.n_reviews)
        if y == 2020:
            label += " · COVID-19"
        elif y == partial_year:
            label += " · Jan only"
        anchor = "end" if y == partial_year else "middle"
        key = " key" if y in key_years else ""
        groups.append(
            f'<g class="yr-g" data-s="{k}" style="--sd:{j * 70}ms">'
            f'<title>{y}: {num(row.n_reviews)} reviews, {pct(row.positive_share)} positive, '
            f'{row.avg_stars:.2f} average stars</title>'
            f'<rect x="{x - span / 2:.1f}" y="{top}" width="{span:.1f}" height="{s_base - top}" fill="transparent"/>'
            f'<line class="stem{partial}" x1="{x:.1f}" x2="{x:.1f}" y1="{base}" y2="{top_y:.1f}"/>'
            f'<circle class="dot" cx="{x:.1f}" cy="{top_y:.1f}" r="3.2"/>'
            f'<text class="val{key}" x="{x + (6 if anchor == "end" else 0):.1f}" y="{top_y - 12:.1f}" text-anchor="{anchor}">{label}</text>'
            f'<circle class="share-dot" cx="{x:.1f}" cy="{sy(row.positive_share):.1f}" r="3"/></g>')

    return ui.svg(f'<svg class="tl-svg" viewBox="0 0 {w} {height}" role="img" '
                  f'aria-label="Reviews per year from {years[0]} to {years[-1]}, with the positive share">'
                  f'<g class="grid">{"".join(grid)}</g><g class="axis">{axis}</g>'
                  f'<polyline class="share-line" points="{share_points}" opacity=".45"/>'
                  f'{"".join(groups)}</svg>')


def _pretty_yearly(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["year", "n_reviews", "positive_share", "avg_stars", "avg_words"]].copy()
    out.columns = ["Year", "Reviews", "Positive share", "Average stars", "Average words"]
    out["Positive share"] = (out["Positive share"] * 100).round(2).astype(str) + "%"
    return out


# ---------------------------------------------------------------- paper chapter: review length

def _paper() -> None:
    buckets = data.load_v2("length_buckets")
    lengths = data.load("length_stats")
    head = ui.section_head(["The longer the review,", "the less happy the reviewer"],
                           "Positive share by review length. Short reviews are mostly praise; past 500 words, "
                           "most reviews are complaints.")
    side = ""
    if lengths.ok:
        df = lengths.df.set_index(lengths.df["label"].astype(int))
        if {0, 1} <= set(df.index):
            neg_med, pos_med = int(df.loc[0, "median_words"]), int(df.loc[1, "median_words"])
            side = (f'<div class="paper-fact"><b>{neg_med}</b><span>words in the median negative review</span></div>'
                    f'<div class="paper-fact"><b>{pos_med}</b><span>words in the median positive review</span></div>')
    f = TEXT_FINDINGS
    side += (f'<div class="paper-fact"><b>{pct(f["refund_positive_share"])}</b>'
             f'<span>of the {num(f["refund_reviews"])} reviews that mention “refund” are positive</span></div>')
    if not buckets.ok:
        if not side:
            ui.show('<div class="section">' + head + ui.missing_table(lengths) + "</div>")
            return
        ui.show(f'<section class="paper static"><div class="paper-in">{head}<div class="paper-facts">{side}</div>'
                f'{ui.source_note(lengths)}</div></section>')
        return

    b = buckets.df.sort_values("bucket_order")
    avg = DATASET["positive"] / DATASET["clean_reviews"]
    cols = "".join(
        f'<div class="col" style="--h:{r.positive_share * 100:.1f}%;--k:{i}">'
        f'<span class="col-v">{pct(r.positive_share)}</span><span class="col-bar"><i></i></span>'
        f'<span class="col-k">{esc(str(r.length_bucket))} words</span><span class="col-n">{compact(r.reviews)} reviews</span></div>'
        for i, r in enumerate(b.itertuples()))
    chart = (f'<div class="cols reveal-bars" role="img" aria-label="Positive share by review length: '
             + "; ".join(f"{r.length_bucket} words {pct(r.positive_share)}" for r in b.itertuples())
             + f'" style="--avg:{avg * 100:.1f}%"><span class="cols-avg"><b>All reviews {pct(avg)}</b></span>{cols}</div>'
             + '<div class="legend cols-legend"><span><i style="--c:var(--pos)"></i>Positive</span>'
               '<span><i style="--c:var(--neg)"></i>Negative</span></div>')
    ui.show(f"""<section class="paper" data-paper><div class="paper-in">
      {head}<div class="paper-grid">{chart}<div class="paper-facts">{side}</div></div>
      {ui.source_note(buckets)}</div></section>""")


# ---------------------------------------------------------------- geography × time

def _geo() -> None:
    ys = data.load_v2("by_year_state")
    cities = data.load_v2("by_city")
    if not ys.ok:
        return
    df = ys.df.copy()
    df["year"] = df["year"].astype(int)
    years = sorted(df.year.unique().tolist())
    nat = df.groupby("year")[["reviews", "positive"]].sum()
    states = {}
    for code, (name, col, row) in STATE_TILES.items():
        part = df[df.state == code].groupby("year")[["reviews", "positive"]].sum()
        if part.empty:
            continue
        top = []
        if cities.ok:
            c = cities.df[cities.df.state == code].sort_values("reviews", ascending=False).head(5)
            top = [[str(r.city), int(r.reviews), round(float(r.positive_share), 4)] for r in c.itertuples()]
        states[code] = {"name": name, "c": col, "r": row,
                        "y": {str(y): [int(v.reviews), int(v.positive)] for y, v in part.iterrows()},
                        "cities": top}
    shown = set(states)
    other = df[~df.state.isin(shown)]
    payload = {"years": years, "nat": {str(y): [int(v.reviews), int(v.positive)] for y, v in nat.iterrows()},
               "states": states, "min": MIN_TILE_REVIEWS, "range": DIVERGING_RANGE}

    # server-rendered "All years" state, so the map reads correctly before the script runs
    all_nat = nat.positive.sum() / nat.reviews.sum()
    tiles = []
    for code, s in states.items():
        r_ = sum(v[0] for v in s["y"].values())
        p_ = sum(v[1] for v in s["y"].values())
        share = p_ / r_ if r_ else 0
        delta = share - all_nat
        k = min(1.0, abs(delta) / DIVERGING_RANGE)
        tone = "pos" if delta >= 0 else "neg"
        tiles.append(
            f'<button type="button" class="tile {tone}" data-st="{code}" style="grid-column:{s["c"] + 1};grid-row:{s["r"] + 1};--k:{k:.2f}" '
            f'aria-label="{esc(s["name"])}: {pct(share)} positive, {num(r_)} reviews">'
            f'<span class="tile-code">{code}</span><span class="tile-v">{pct(share, 0)}</span></button>')
    head = ui.section_head(["Where reviewers", "are happiest, year by year"],
                           "Each tile is a state in the dataset, coloured by how far its positive share sits above "
                           "or below the whole dataset in the same year. Drag the year or press play; select a state "
                           "for its largest cities.")
    span = f"{years[0]}–{years[-1]}"
    ui.show(f"""<div class="section">{head}
      <div class="geo" data-geo="{esc(json.dumps(payload, separators=(",", ":")))}">
        <div class="geo-map" role="group" aria-label="Tile map of states">{''.join(tiles)}</div>
        <aside class="geo-detail" aria-live="polite">
          <div class="gd-k">All years · {span}</div>
          <div class="gd-name">Select a state</div>
          <p class="small">The whole dataset: {pct(all_nat)} positive across {num(int(nat.reviews.sum()))} reviews.</p>
        </aside>
        <div class="geo-time">
          <button type="button" class="geo-play" aria-label="Play through the years"><i></i></button>
          <input class="geo-range" type="range" min="0" max="{len(years)}" step="1" value="{len(years)}"
            aria-label="Year" aria-valuetext="All years">
          <output class="geo-year">All years</output>
        </div>
        <div class="legend geo-legend"><span><i style="--c:var(--neg)"></i>Below that year’s share</span>
          <span><i style="--c:var(--tile-n)"></i>Close to it</span><span><i style="--c:var(--pos)"></i>Above it</span>
          <span class="muted">Hollow: fewer than {MIN_TILE_REVIEWS} reviews that year</span></div>
      </div>{ui.source_note(ys)}
      <p class="small geo-note">Tile positions are approximate. {other.state.nunique()} other states hold
      {num(int(other.reviews.sum()))} reviews together and are not shown.</p></div>""")


# ---------------------------------------------------------------- explorer

def _explorer() -> None:
    ui.show('<div class="section">' + ui.section_head(
        ["Where, and about what"],
        "Positive share by city and by business category, computed by Spark joins over all 6.3M reviews. "
        "Hover a row to follow it; the marker shows how far it sits from the 74.4% average.") + "</div>")
    with st.container(key="controls", horizontal=True):
        dim = st.segmented_control("View", ["Cities", "Categories"], default="Cities", key="ov_dim",
                                   label_visibility="collapsed") or "Cities"
        if dim == "Cities":
            order = st.segmented_control("Sort", ["Most reviewed", "Most positive", "Least positive"],
                                         default="Most reviewed", key="ov_city_sort", label_visibility="collapsed") or "Most reviewed"
        else:
            order = st.segmented_control("Show", ["Most negative", "Most positive", "Largest"],
                                         default="Most negative", key="ov_cat_view", label_visibility="collapsed") or "Most negative"
    if dim == "Cities":
        _cities(order)
    else:
        _categories(order)


def _overall_share() -> float:
    return DATASET["positive"] / DATASET["clean_reviews"]


def _rank_list(rows: list[tuple[str, str, float, float]], domain: tuple[float, float]) -> str:
    """rows: (name, secondary, n_reviews, positive_share)."""
    avg = _overall_share()
    lo, hi = domain
    span = hi - lo

    def pos(s):
        return max(0.0, min(100.0, (s - lo) / span * 100))

    vmax = max(r[2] for r in rows)
    items = []
    for i, (name, sub, n_rev, s) in enumerate(rows):
        color = "var(--pos)" if s >= avg else "var(--neg)"
        items.append(
            f'<li data-hl-item style="--k:{i}"><span class="r-i">{i + 1}</span>'
            f'<span class="r-name">{esc(name)}<small>{esc(sub)}</small></span>'
            f'<span class="r-bar"><span class="bar"><i style="--w:{n_rev / vmax * 100:.1f}%"></i></span>'
            f'<span class="r-num" style="width:46px">{compact(n_rev)}</span></span>'
            f'<span class="share" style="--avg:{pos(avg):.1f}%"><span class="avg"></span>'
            f'<span class="pt" style="--p:{pos(s):.1f}%;--c:{color}"></span></span>'
            f'<span class="r-num">{pct(s)}</span></li>')
    legend = ('<div class="legend"><span><i style="--c:var(--pos)"></i>Above average</span>'
              '<span><i style="--c:var(--neg)"></i>Below average</span>'
              f'<span><i class="line"></i>Average {pct(avg)}</span>'
              f'<span class="muted">Scale {pct(lo, 0)} to {pct(hi, 0)}</span></div>')
    head = ('<div class="rank-head"><span>#</span><span>Name</span><span class="h-bar">Reviews</span>'
            '<span>Positive share</span><span>Share</span></div>')
    return f'{legend}<div class="rank-wrap reveal-bars deck">{head}<ol class="rank" data-hl="row">{"".join(items)}</ol></div>'


def _cities(order: str) -> None:
    table = data.load("city_stats")
    if not table.ok:
        ui.show(ui.missing_table(table))
        return
    df = table.df.copy()
    if order == "Most positive":
        df = df.sort_values("positive_share", ascending=False)
    elif order == "Least positive":
        df = df.sort_values("positive_share", ascending=True)
    else:
        df = df.sort_values("n_reviews", ascending=False)
    df = df.head(15)
    rows = [(r.city, r.state, r.n_reviews, r.positive_share) for r in df.itertuples()]
    lo = min(df.positive_share.min(), _overall_share()) - 0.02
    hi = max(df.positive_share.max(), _overall_share()) + 0.02
    note = "" if table.complete else ui.empty_state(
        "Showing the 15 cities printed in the notebook",
        "The full export has the top 50 cities by reviews. Sorting here only reorders these 15.")
    ui.show(_rank_list(rows, (lo, hi)) + (f'<div style="margin-top:12px">{note}</div>' if note else "")
            + ui.source_note(table))


def _categories(view: str) -> None:
    table = data.load("category_stats")
    if not table.ok:
        ui.show(ui.missing_table(table))
        return
    df = table.df[table.df.category != "Unknown"].copy()
    min_reviews = 50_000
    if table.source == "live" and view != "Largest":
        choice = st.segmented_control("Minimum reviews", ["10,000+", "50,000+", "100,000+"], default="50,000+",
                                      key="ov_cat_min", label_visibility="collapsed") or "50,000+"
        min_reviews = int(choice.replace(",", "").rstrip("+"))
    if view == "Largest":
        df = df.sort_values("n_reviews", ascending=False).head(15)
    else:
        df = df[df.n_reviews >= min_reviews].sort_values("positive_share", ascending=(view == "Most negative")).head(10)
    if df.empty:
        ui.show(ui.empty_state("No categories match", f"No category has at least {num(min_reviews)} reviews."))
        return
    rows = [(r.category, f"{r.avg_stars:.2f}★", r.n_reviews, r.positive_share) for r in df.itertuples()]
    lo = min(df.positive_share.min(), _overall_share()) - 0.03
    hi = max(df.positive_share.max(), _overall_share()) + 0.03
    note = ""
    if not table.complete:
        note = ui.empty_state("Showing the categories printed in the notebook",
                              "The full export has all 1,312 categories. These lists are the notebook's top 15 by "
                              "reviews and the 10 most negative and most positive categories with at least 50,000 reviews.")
    elif view != "Largest":
        note = f'<p class="small" style="margin-top:10px">Categories with at least {num(min_reviews)} reviews.</p>'
    ui.show(_rank_list(rows, (lo, hi)) + (f'<div style="margin-top:12px">{note}</div>' if note else "")
            + ui.source_note(table))
