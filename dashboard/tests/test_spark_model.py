"""The saved Spark PipelineModel loads, predicts the expected sentiment, and explains itself."""

import pytest

from engines import spark_model

EXPECTED = [
    ("The food was cold and the waiter was rude.", "Negative"),
    ("Absolutely loved it, best tacos in town!", "Positive"),
    ("The pizza was not good at all.", "Negative"),
]


@pytest.mark.parametrize("text, label", EXPECTED)
def test_spark_prediction(spark_ready, text, label):
    result = spark_model.predict(text)
    assert result.engine == spark_model.ENGINE_SPARK
    assert result.label == label
    assert 0.0 <= result.p_positive <= 1.0


def test_word_contributions_come_from_the_text(spark_ready):
    text = "The pizza was not good at all and the service was terrible"
    result = spark_model.predict(text)
    terms = [t for t, _ in result.contributions["positive"] + result.contributions["negative"]]
    assert terms, "no contributions returned"
    for term in terms:                                   # a word, or a pair of words, from the text
        for word in term.split():
            assert word in text.lower(), f"{word!r} is not in the text"
    assert all(v > 0 for _, v in result.contributions["positive"])
    assert all(v < 0 for _, v in result.contributions["negative"])
    assert "terrible" in [t for t, _ in result.contributions["negative"]]


def test_batch_prediction_matches_single(spark_ready):
    batch = spark_model.predict_many([t for t, _ in EXPECTED])
    assert [label for label, _ in batch] == [label for _, label in EXPECTED]
