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


def find(relative: str) -> Path | None:
    """First existing `<candidate>/<relative>` path, or None."""
    for base in _candidates():
        path = base / relative
        if path.exists():
            return path
    return None


def use_recorded() -> bool:
    return setting("YELP_USE_RECORDED", "1") != "0"
