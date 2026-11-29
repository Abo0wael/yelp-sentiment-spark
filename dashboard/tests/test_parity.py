"""PARITY: the exported-weights predictor (used only when Spark cannot start, e.g. on the cloud)
must give exactly the same answers as the Spark PipelineModel.

Two levels:
1. everywhere (no Spark, no Java, no licensed data needed): 16 demo and edge-case sentences
   against the answers Spark gave for them, stored in fixtures/parity_expected.json
   (made by scripts/make_parity_fixture.py);
2. full check where Spark and the local review sample exist: the 200 held-out test reviews of
   llm_eval_sample, plus the same sentences, run through BOTH engines side by side.
Rule for both: identical label for 100% of the texts, and |P_spark - P_python| < 1e-6.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from core import config
from engines import exported_model, spark_model

TOLERANCE = 1e-6
FIXTURE = Path(__file__).parent / "fixtures" / "parity_expected.json"


def test_weights_file_exists():
    assert exported_model.available(), "run: python scripts/export_model_weights.py"


def test_parity_with_stored_spark_answers():
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))["rows"]
    for row in rows:
        label, p_positive, _ = exported_model.predict(row["text"])
        assert label == row["label"], row["text"]
        assert abs(p_positive - row["p_positive"]) < TOLERANCE, row["text"]


def test_parity_with_spark_on_200_test_reviews(spark_ready):
    sample_path = config.find("dashboard_data/v2/llm_eval_sample")
    if sample_path is None:
        pytest.skip("llm_eval_sample is not on this machine (it holds raw review text, so it is not committed "
                    "because of the Yelp licence). The stored-answers parity test above still ran.")
    texts = pd.read_parquet(sample_path)["text"].tolist()
    texts += [row["text"] for row in json.loads(FIXTURE.read_text(encoding="utf-8"))["rows"]]
    spark_answers = spark_model.predict_many(texts)
    mismatches, worst = [], 0.0
    for text, (spark_label, spark_p) in zip(texts, spark_answers):
        label, p_positive, _ = exported_model.predict(text)
        worst = max(worst, abs(p_positive - spark_p))
        if label != spark_label:
            mismatches.append(text[:60])
    assert not mismatches, f"{len(mismatches)} labels differ: {mismatches[:3]}"
    assert worst < TOLERANCE, f"largest probability difference {worst:.2e}"


def test_fallback_engine_is_used_when_spark_cannot_start(monkeypatch):
    """If Spark/Java is not available, predict() answers with the exported weights and says so."""
    monkeypatch.setattr(spark_model, "spark_status",
                        lambda: spark_model.Status(False, "Java was not found", "test"))
    result = spark_model.predict("The pizza was not good at all.")
    assert result.engine == spark_model.ENGINE_EXPORTED
    assert result.label == "Negative"
    assert spark_model.status().ready and "Exported" in spark_model.status().title
