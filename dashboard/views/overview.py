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


# ---------------------------------------------------------------- explorer (filters)
#
# The interactive part of the page. Every number here is ADDED UP from small tables that Spark
# aggregated over all 6.3M reviews in 04_dashboard_data.ipynb (by_year_state, by_category_year,
# by_city, star_distribution). The dashboard never reads raw reviews. Counts are added, and a share
# is computed only after adding (the share of two states is not the average of their two shares).

ALL_CATEGORIES = "All categories"
MIN_STATE_REVIEWS = 1_000       # default threshold for "Positive share by state"


def _explorer() -> None:
    ys = data.load_v2("by_year_state")
    cats = data.load_v2("by_category_year")
    head = ui.section_head(["Explore the data", "with your own filters"],
                           "Pick a year range, states and a business category. The numbers below are added up from "
                           "tables that Spark aggregated over all 6.3M reviews.")
    ui.show('<div class="section">' + head + "</div>")
    if not ys.ok:
        ui.show(ui.empty_state("The explorer has no data", ys.detail,
                               "Copy dashboard_data/v2 from the shared Drive folder to dashboard/assets/data"))
        return

    df = ys.df.copy()
    df["year"] = df["year"].astype(int)
    first, last = int(df.year.min()), int(df.year.max())
    states_by_size = df.groupby("state")["reviews"].sum().sort_values(ascending=False).index.tolist()
    categories = (cats.df.groupby("category")["reviews"].sum().sort_values(ascending=False).index.tolist()
                  if cats.ok else [])

    with st.container(key="filters", horizontal=True):
        years = st.slider("Years", first, last, (first, last), key="ex_years")
        states = st.multiselect("States", states_by_size, placeholder="All states", key="ex_states")
        category = st.selectbox("Category", [ALL_CATEGORIES] + categories, key="ex_category")
    ui.show('<p class="small ex-note">Filters apply to the numbers, the yearly chart, the state ranking, the '
            'category ranking and the star ladder. Two parts do not follow every filter: <b>Top cities</b> uses all '
            'years and all categories (it follows the state filter only), and the <b>star ladder</b> ignores the '
            'category. The review-length chapter above always shows all data.</p>')

    def keep(table: pd.DataFrame) -> pd.DataFrame:
        mask = table["year"].between(*years)
        if states:
            mask &= table["state"].isin(states)
        return table[mask]

    # With a category chosen, the counts come from the category table (same year/state/reviews/positive columns).
    if category == ALL_CATEGORIES or not cats.ok:
        selection = keep(df)
    else:
        selection = keep(cats.df[cats.df.category == category].assign(year=lambda t: t.year.astype(int)))
    if selection.empty or selection.reviews.sum() == 0:
        ui.show(ui.empty_state("No reviews match these filters",
                               "Widen the year range, remove a state, or choose All categories."))
        return

    _explorer_kpis(selection, years, states, category)
    _explorer_years(selection, category)
    left, right = st.columns(2, gap="large")
    with left:
        _explorer_states(selection)
    with right:
        _explorer_cities(states)
    left, right = st.columns(2, gap="large")
    with left:
        _explorer_categories(cats, keep, category)
    with right:
        _explorer_stars(keep, category)


def _explorer_kpis(selection: pd.DataFrame, years, states, category) -> None:
    reviews = int(selection.reviews.sum())
    share = selection.positive.sum() / reviews
    scope = f"{years[0]}–{years[1]}" + (f" · {len(states)} state{'s' if len(states) > 1 else ''}" if states else "")
    scope += f" · {esc(category)}" if category != ALL_CATEGORIES else ""
    items = [(ui.count(reviews), "Reviews", f"in this selection ({scope})"),
             (ui.count(share * 100, 1, suffix="%"), "Positive", "4 or 5 stars"),
             (ui.count((1 - share) * 100, 1, suffix="%"), "Negative", "1 or 2 stars")]
    metrics = data.load("model_metrics")
    if metrics.ok:
        learned = metrics.df[~metrics.df["model"].str.lower().str.contains("baseline")]
        best = learned.loc[learned["f1"].idxmax()]
        items.append((ui.count(best["f1"] * 100, 1, suffix="%"), "Model F1",
                      f"{esc(best['model'])}, 252,326 test reviews"))
    ui.show('<div class="ex-block">' + ui.stat_grid(items) + "</div>")


def _explorer_years(selection: pd.DataFrame, category: str) -> None:
    yearly = selection.groupby("year")[["reviews", "positive"]].sum().reset_index()
    yearly["share"] = yearly.positive / yearly.reviews
    title = "Reviews per year and positive share" + (f" · {category}" if category != ALL_CATEGORIES else "")
    ui.show(f'<div class="ex-block"><div class="h3">{esc(title)}</div>'
            '<div class="legend" style="margin-top:10px"><span><i style="--c:var(--text-3)"></i>Reviews (bars, left axis)</span>'
            '<span><i style="--c:var(--pos)"></i>Positive share (line, right axis)</span></div>'
            + _year_svg(yearly)
            + '<p class="small how">How to read: bar height is the number of reviews in that year; the line is the '
              'share that were positive. A falling line means reviewers became harder to please.</p></div>')


def _year_svg(yearly: pd.DataFrame) -> str:
    """Bars (reviews) + line (positive share), as SVG in the same style as the timeline above."""
    w, h, left, right, top, base = 960, 300, 56, 52, 18, 260
    years = yearly.year.tolist()
    step = (w - left - right) / max(1, len(years))
    vmax = max(int(yearly.reviews.max()), 1)
    magnitude = 10 ** (len(str(vmax)) - 1)
    ymax = ((vmax // magnitude) + 1) * magnitude
    parts = []
    for k in range(5):                                        # grid: reviews on the left, share on the right
        v = ymax * k / 4
        y = base - (v / ymax) * (base - top)
        parts.append(f'<line class="g" x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}"/>'
                     f'<text class="ax" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{compact(v) if v else "0"}</text>'
                     f'<text class="ax" x="{w - right + 8}" y="{y + 4:.1f}">{k * 25}%</text>')
    points = []
    for i, r in enumerate(yearly.itertuples()):
        x = left + step * i + step * 0.18
        bw = step * 0.64
        bh = (r.reviews / ymax) * (base - top)
        cx = x + bw / 2
        sy = base - r.share * (base - top)
        points.append((cx, sy))
        label = r.year if len(years) <= 12 or (r.year - years[0]) % 2 == 0 else ""
        parts.append(f'<g><title>{r.year}: {num(r.reviews)} reviews, {pct(r.share)} positive</title>'
                     f'<rect class="yb" x="{x:.1f}" y="{base - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2"/>'
                     f'<text class="ax" x="{cx:.1f}" y="{base + 18}" text-anchor="middle">{label}</text></g>')
    line = '<polyline class="yl" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in points) + '"/>'
    dots = "".join(f'<circle class="yd" cx="{x:.1f}" cy="{y:.1f}" r="3.2"/>' for x, y in points)
    return ui.svg(f'<svg class="ex-svg" viewBox="0 0 {w} {h}" role="img" '
                  f'aria-label="Reviews per year with the positive share">{"".join(parts)}{line}{dots}</svg>')


def _rank_rows(rows: list[tuple[str, str, float, float]], avg: float, *, highlight: str = "") -> str:
    """Ranked rows in the style of the lists above. rows: (name, secondary, reviews, positive_share).
    The marker places each share against the selection's average (the vertical line)."""
    if not rows:
        return ui.empty_state("Nothing to show", "No rows match the current filters.")
    shares = [r[3] for r in rows] + [avg]
    lo, hi = min(shares) - 0.03, max(shares) + 0.03
    vmax = max(r[2] for r in rows)

    def pos(s):
        return max(0.0, min(100.0, (s - lo) / (hi - lo) * 100))

    items = []
    for i, (name, sub, n_rev, s) in enumerate(rows):
        color = "var(--pos)" if s >= avg else "var(--neg)"
        mark = ' class="hl"' if highlight and name == highlight else ""
        items.append(
            f'<li{mark} style="--k:{i}"><span class="r-i">{i + 1}</span>'
            f'<span class="r-name">{esc(name)}<small>{esc(sub)}</small></span>'
            f'<span class="r-bar"><span class="bar"><i style="--w:{n_rev / vmax * 100:.1f}%"></i></span>'
            f'<span class="r-num" style="width:46px">{compact(n_rev)}</span></span>'
            f'<span class="share" style="--avg:{pos(avg):.1f}%"><span class="avg"></span>'
            f'<span class="pt" style="--p:{pos(s):.1f}%;--c:{color}"></span></span>'
            f'<span class="r-num">{pct(s)}</span></li>')
    head = ('<div class="rank-head"><span>#</span><span>Name</span><span class="h-bar">Reviews</span>'
            '<span>Positive share</span><span>Share</span></div>')
    return (f'<div class="legend"><span><i style="--c:var(--pos)"></i>Above the selection’s average</span>'
            f'<span><i style="--c:var(--neg)"></i>Below</span><span><i class="line"></i>Average {pct(avg)}</span></div>'
            f'<div class="rank-wrap">{head}<ol class="rank wrap">{"".join(items)}</ol></div>')


def _explorer_states(selection: pd.DataFrame) -> None:
    by_state = selection.groupby("state")[["reviews", "positive"]].sum().reset_index()
    avg = by_state.positive.sum() / by_state.reviews.sum()
    ui.show('<div class="ex-block"><div class="h3">Positive share by state</div></div>')
    threshold = st.slider("Minimum reviews per state", 0, 50_000, MIN_STATE_REVIEWS, step=500, key="ex_min_state")
    hidden = by_state[by_state.reviews < threshold].sort_values("reviews")
    shown = by_state[by_state.reviews >= threshold].copy()
    shown["share"] = shown.positive / shown.reviews
    shown = shown.sort_values("share", ascending=False)
    if hidden.empty:
        caption = "No states hidden at this threshold."
    else:
        example = hidden.iloc[0]
        caption = (f"{len(hidden)} state{'s' if len(hidden) > 1 else ''} hidden: with few reviews a share is mostly "
                   f"chance (e.g. {esc(example.state)} has only {num(example.reviews)} reviews in this selection).")
    rows = [(r.state, f"{num(r.reviews)} reviews", r.reviews, r.share) for r in shown.itertuples()]
    ui.show(f'<p class="small how">{caption}</p>' + _rank_rows(rows, avg))


def _explorer_cities(states: list[str]) -> None:
    table = data.load_v2("by_city")
    ui.show('<div class="ex-block"><div class="h3">Top cities</div>'
            '<p class="small how">All years · all categories · filtered by state only. Cities with at least 1,000 '
            'reviews; names standardised in Spark (St. Louis, St Louis → Saint Louis).</p></div>')
    if not table.ok:
        ui.show(ui.empty_state("Top cities has no data", table.detail))
        return
    order = st.segmented_control("Sort cities", ["Most reviewed", "Most positive", "Least positive"],
                                 default="Most reviewed", key="ex_city_sort", label_visibility="collapsed") or "Most reviewed"
    df = table.df if not states else table.df[table.df.state.isin(states)]
    if df.empty:
        ui.show(ui.empty_state("No city has 1,000 reviews here", "Choose other states."))
        return
    avg = df.positive.sum() / df.reviews.sum()
    if order == "Most positive":
        df = df.sort_values("positive_share", ascending=False)
    elif order == "Least positive":
        df = df.sort_values("positive_share")
    else:
        df = df.sort_values("reviews", ascending=False)
    rows = [(r.city, f"{r.state} · {r.avg_stars:.2f}★", r.reviews, r.positive_share) for r in df.head(12).itertuples()]
    ui.show(_rank_rows(rows, avg))


def _explorer_categories(cats, keep, category: str) -> None:
    ui.show('<div class="ex-block"><div class="h3">Category comparison</div>'
            '<p class="small how">The 40 most reviewed categories, in the selected years and states. A review of a '
            'business with three categories counts once in each.</p></div>')
    if not cats.ok:
        ui.show(ui.empty_state("Categories have no data", cats.detail))
        return
    view = st.segmented_control("Categories", ["Most negative", "Most positive", "Largest"], default="Most negative",
                                key="ex_cat_view", label_visibility="collapsed") or "Most negative"
    c = keep(cats.df.assign(year=lambda t: t.year.astype(int))).groupby("category")[["reviews", "positive"]].sum().reset_index()
    if c.empty:
        ui.show(ui.empty_state("No categories match", "No reviews in these years and states."))
        return
    c["share"] = c.positive / c.reviews
    avg = c.positive.sum() / c.reviews.sum()
    if view == "Largest":
        c = c.sort_values("reviews", ascending=False)
    else:
        c = c.sort_values("share", ascending=(view == "Most negative"))
    top = c.head(10)
    if category != ALL_CATEGORIES and category not in top.category.values:   # always show the chosen one
        top = pd.concat([top, c[c.category == category]])
    rows = [(r.category, f"{num(r.reviews)} reviews", r.reviews, r.share) for r in top.itertuples()]
    ui.show(_rank_rows(rows, avg, highlight=category))


def _explorer_stars(keep, category: str) -> None:
    table = data.load_v2("star_distribution")
    note = " (all categories: this table is not split by category)" if category != ALL_CATEGORIES else ""
    ui.show('<div class="ex-block"><div class="h3">Star distribution</div>'
            f'<p class="small how">Reviews per star rating in the selected years and states{note}. '
            'Three-star reviews were removed in Phase 1.</p></div>')
    if not table.ok:
        ui.show(ui.empty_state("Stars have no data", table.detail))
        return
    s = keep(table.df.assign(year=lambda t: t.year.astype(int))).groupby("stars")["reviews"].sum()
    if s.empty:
        ui.show(ui.empty_state("No reviews match", "No reviews in these years and states."))
        return
    total, top = s.sum(), s.max()
    rows = "".join(
        f'<div class="ladder-row" style="--k:{i}"><span class="lbl">{"★" * int(stars)}'
        f'<span class="lbl-n">{int(stars)} stars</span></span>'
        f'<span class="hbar"><i style="--w:{n / top * 100:.1f}%;--c:{"var(--pos)" if stars >= 4 else "var(--neg)"}"></i></span>'
        f'<span class="v">{compact(n)}<small>{pct(n / total)}</small></span>'
        f'<span class="tag">{"Positive" if stars >= 4 else "Negative"}</span></div>'
        for i, (stars, n) in enumerate(sorted(s.items(), reverse=True)))
    ui.show(f'<div class="ladder" role="img" aria-label="Reviews per star rating">{rows}</div>'
            '<p class="small how">How to read: each bar is the number of reviews with that rating; the percentage is '
            'its share of the selection.</p>')
