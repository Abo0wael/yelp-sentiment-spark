"""Load the small tables Spark exported to `dashboard_data/`.

Order of preference for every table:
1. live    the Parquet export written by the notebooks (`dashboard_data/<name>`)
2. recorded the values printed in the notebook outputs (`core/recorded.py`),
            clearly labelled in the UI as "Recorded results"
3. missing  nothing available: the UI shows an empty state
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from core import config
from core.recorded import RECORDED_META, RECORDED_TABLES

# Columns each export must contain (extra columns are allowed).
SCHEMAS = {
    "yearly_stats": ["year", "n_reviews", "positive_share", "avg_stars", "avg_words"],
    "city_stats": ["city", "state", "n_reviews", "positive_share", "avg_stars", "n_businesses"],
    "category_stats": ["category", "n_reviews", "positive_share", "avg_stars"],
    "length_stats": ["label", "n_reviews", "avg_words", "median_words", "p95_words"],
    "model_metrics": ["model", "accuracy", "f1", "negative_precision", "negative_recall",
                      "negative_f1", "auc", "training_seconds"],
    "model_confusion": ["model", "true_class", "predicted_class", "count"],
    "model_top_terms": ["term", "type", "coefficient", "direction"],
}


@dataclass(frozen=True)
class Table:
    name: str
    df: pd.DataFrame | None
    source: str          # "live" | "recorded" | "missing"
    detail: str          # where it came from, or why it is missing
    complete: bool       # False when only part of the export was recorded

    @property
    def ok(self) -> bool:
        return self.df is not None and not self.df.empty


@st.cache_data(show_spinner=False, ttl=600)
def load(name: str) -> Table:
    problem = ""
    path = config.find(f"dashboard_data/{name}")
    if path is not None:
        try:
            df = pd.read_parquet(path)
            missing = [c for c in SCHEMAS[name] if c not in df.columns]
            if missing:
                problem = f"dashboard_data/{name} is missing column(s) {', '.join(missing)}"
            elif df.empty:
                problem = f"dashboard_data/{name} is empty"
            else:
                return Table(name, df, "live", f"dashboard_data/{name} · {len(df):,} rows", True)
        except Exception as exc:  # unreadable file: fall through to recorded values
            problem = f"dashboard_data/{name} could not be read ({type(exc).__name__})"

    if config.use_recorded():
        notebook, complete = RECORDED_META[name]
        detail = f"Recorded results · {notebook}"
        if problem:
            detail += f" · {problem}"
        return Table(name, RECORDED_TABLES[name].copy(), "recorded", detail, complete)

    return Table(name, None, "missing", problem or f"dashboard_data/{name} not found", False)


def sources() -> dict[str, Table]:
    return {name: load(name) for name in SCHEMAS}


# Extra exports in dashboard_data/v2 (team export on the shared Drive). They have no
# recorded fallback: when one is missing, the section that uses it is left out.
SCHEMAS_V2 = {
    "by_year_state": ["year", "state", "reviews", "positive", "negative"],
    "by_city": ["state", "city", "reviews", "positive", "positive_share", "avg_stars", "businesses"],
    "length_buckets": ["bucket_order", "length_bucket", "reviews", "positive_share"],
    "example_reviews": ["review_id", "text", "stars", "label", "year", "city", "state"],
}


@st.cache_data(show_spinner=False, ttl=600)
def load_v2(name: str) -> Table:
    path = config.find(f"dashboard_data/v2/{name}")
    if path is None:
        return Table(name, None, "missing", f"dashboard_data/v2/{name} not found", False)
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        return Table(name, None, "missing", f"dashboard_data/v2/{name} could not be read ({type(exc).__name__})", False)
    missing = [c for c in SCHEMAS_V2[name] if c not in df.columns]
    if missing:
        return Table(name, None, "missing", f"dashboard_data/v2/{name} is missing column(s) {', '.join(missing)}", False)
    if df.empty:
        return Table(name, None, "missing", f"dashboard_data/v2/{name} is empty", False)
    return Table(name, df, "live", f"dashboard_data/v2/{name} · {len(df):,} rows", True)


def sources_v2() -> dict[str, Table]:
    return {name: load_v2(name) for name in SCHEMAS_V2}
