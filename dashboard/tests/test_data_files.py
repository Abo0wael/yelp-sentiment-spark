"""The Spark-exported tables that ship in dashboard/assets load, have the expected columns, and agree."""

import pytest

from core import config, data

SHIPPED_V2 = [name for name in data.SCHEMAS_V2 if name != "example_reviews"]   # example_reviews: local only


@pytest.mark.parametrize("name", SHIPPED_V2)
def test_v2_table_is_live(name):
    table = data.load_v2(name)
    assert table.ok, table.detail
    assert table.source == "live"
    assert "dashboard/assets/data" in table.detail


@pytest.mark.parametrize("name", ["model_metrics", "model_confusion", "model_top_terms", "length_stats"])
def test_phase3_tables_come_from_the_assets(name):
    table = data.load(name)
    assert table.source == "live", table.detail
    missing = set(data.SCHEMAS[name]) - set(table.df.columns)
    assert not missing, f"{name} is missing {missing}"


def test_numbers_are_consistent():
    summary = data.load_v2("summary_kpis").df.iloc[0]
    by_year_state = data.load_v2("by_year_state").df
    stars = data.load_v2("star_distribution").df
    assert by_year_state.reviews.sum() == summary.total_reviews == 6_298_179
    assert stars.reviews.sum() == summary.total_reviews
    assert summary.positive_reviews + summary.negative_reviews == summary.total_reviews
    assert (data.load_v2("by_city").df.reviews >= 1_000).all()


def test_model_files_are_in_the_assets():
    assert config.find("models/sentiment_model") == config.ASSETS_DIR / "sentiment_model"
    assert (config.ASSETS_DIR / "model_weights.json").exists()


def test_no_raw_review_text_is_needed_at_runtime():
    """The deployed app must work without the licensed review texts (they are not committed)."""
    shipped = {p.name for p in (config.ASSETS_DIR / "data").iterdir() if p.is_dir()}
    needed = set(SHIPPED_V2) | {"model_metrics", "model_confusion", "model_top_terms"}
    assert needed <= shipped
