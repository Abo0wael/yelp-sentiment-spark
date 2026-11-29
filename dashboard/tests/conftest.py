"""Shared test setup: make the dashboard packages (core, engines, ui, views) importable,
and offer a fixture that skips the Spark tests with a clear reason when Spark cannot run here."""

import sys
import warnings
from pathlib import Path

import pytest

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DASHBOARD_DIR))

# st.cache_data / st.cache_resource print a harmless warning when used outside "streamlit run"
warnings.filterwarnings("ignore", message=".*No runtime found.*")

from engines import spark_model  # noqa: E402


@pytest.fixture(scope="session")
def spark_ready():
    status = spark_model.spark_status()
    if not status.ready:
        pytest.skip(f"Spark is not available on this machine: {status.title}. {status.fix}")
    return True
