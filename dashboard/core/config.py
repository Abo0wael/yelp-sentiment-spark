"""Where the dashboard looks for the project's data, models and settings.

Settings are read from environment variables first, then from Streamlit
secrets (`.streamlit/secrets.toml`). Secret values are never logged or shown.

    YELP_PROJECT_DIR    folder that contains dashboard_data/, models/ and
                        reviews_clean.parquet (the shared Drive folder)
    YELP_USE_RECORDED   "0" turns off the recorded-results fallback
    GROQ_API_KEY        key for the multilingual LLM mode
    GROQ_MODELS         optional comma-separated model fallback chain
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COLAB_PROJECT = Path("/content/drive/MyDrive/yelp_project")


def setting(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name)  # raises when no secrets file exists
    except Exception:
        value = None
    return str(value) if value else default


def _candidates() -> list[Path]:
    explicit = setting("YELP_PROJECT_DIR")
    paths = [Path(explicit).expanduser()] if explicit else []
    paths += [REPO_ROOT / "yelp_project", REPO_ROOT, COLAB_PROJECT]
    return paths


# Small Spark exports that ship WITH the repository (so the dashboard also works on Streamlit
# Community Cloud, where the shared Drive folder is not available):
#   dashboard/assets/data/<table>          = dashboard_data/v2/<table> (04_dashboard_data.ipynb)
#   dashboard/assets/sentiment_model/      = models/sentiment_model     (03_modeling.ipynb)
#   dashboard/assets/model_weights.json    = exported model weights     (scripts/export_model_weights.py)
# Only aggregated tables and the model are committed. Files with raw review text
# (example_reviews, llm_eval_sample) stay local: the Yelp licence does not allow redistribution.
ASSETS_DIR = REPO_ROOT / "dashboard" / "assets"


def _asset_path(relative: str) -> Path | None:
    """Where `relative` (a path inside the shared yelp_project folder) lives in dashboard/assets."""
    parts = Path(relative).parts
    if parts[:2] == ("dashboard_data", "v2") and len(parts) == 3:
        return ASSETS_DIR / "data" / parts[2]
    if parts[0] == "dashboard_data" and len(parts) == 2 and parts[1].startswith("model_"):
        return ASSETS_DIR / "data" / parts[1]          # the Phase 3 tables were copied into v2/
    if relative == "models/sentiment_model":
        return ASSETS_DIR / "sentiment_model"
    return None


def find(relative: str) -> Path | None:
    """First existing path for `relative`: dashboard/assets first, then `<candidate>/<relative>`."""
    asset = _asset_path(relative)
    if asset is not None and asset.exists():
        return asset
    for base in _candidates():
        path = base / relative
        if path.exists():
            return path
    return None


def use_recorded() -> bool:
    return setting("YELP_USE_RECORDED", "1") != "0"
