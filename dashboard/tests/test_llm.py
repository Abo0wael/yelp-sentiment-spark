"""LLM engine: answer checking (offline) and real calls (skipped without a key or internet)."""

import socket

import pytest

from engines import llm

VALID = ('{"language": "French", "is_franco_arabic": false, "sentiment": "positive", "confidence": 96,'
         ' "english_translation": "Great", "reason": "Praise."}')
FIELDS = '"language": "x", "is_franco_arabic": false, "english_translation": "", "reason": ""'


def test_parse_valid_answer():
    data = llm.parse_answer(VALID)
    assert data["sentiment"] == "Positive"              # capitalised
    assert data["confidence"] == pytest.approx(0.96)    # 0-100 in the JSON, 0-1 in the app


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", '{"sentiment": "Positive"}',
                                 "{" + FIELDS + ', "sentiment": "Neutral", "confidence": 50}',
                                 "{" + FIELDS + ', "sentiment": "Positive", "confidence": 140}',
                                 '{"language": "x", "is_franco_arabic": "yes", "english_translation": "", '
                                 '"reason": "", "sentiment": "Positive", "confidence": 50}'])
def test_parse_rejects_bad_answers(raw):
    with pytest.raises(ValueError):
        llm.parse_answer(raw)


def test_reset_header_parsing():
    assert llm.duration_to_seconds("7.13s") == pytest.approx(7.13)
    assert llm.duration_to_seconds("1m26.4s") == pytest.approx(86.4)
    assert llm.duration_to_seconds("2h3m") == 7380
    assert llm.duration_to_seconds("12") == 12
    assert llm.rate_limit_wait({}) == llm.DEFAULT_RATE_LIMIT_WAIT


# ---------------------------------------------------------------- live API (real calls)

def _internet() -> bool:
    try:
        socket.create_connection(("api.groq.com", 443), timeout=5).close()
        return True
    except OSError:
        return False


live = pytest.mark.skipif(not llm.status().ready or not _internet(),
                          reason="No Groq API key (.streamlit/secrets.toml) or no internet: live LLM tests skipped")

LIVE = [
    ("The food was cold and the waiter was rude. Never coming back.", "Negative", False),
    ("Le service était excellent et les plats délicieux.", "Positive", False),
    ("这家餐厅的菜很好吃，服务也很周到。", "Positive", False),
    ("الطعام كان باردا والخدمة سيئة جدا، لن أعود مرة أخرى.", "Negative", False),
    ("el makan 7elw bas el service wehesh gedan w mesh hargaa tany", "Negative", True),
]


@live
@pytest.mark.parametrize("text, label, franco", LIVE)
def test_live_fallback_chain_answers_five_languages(text, label, franco):
    llm.blocked_until.clear()
    result = llm.classify(text)
    assert result.label == label
    assert result.is_franco_arabic == franco
    assert 0 <= result.confidence <= 1
    if not result.is_english:
        assert result.translation


@live
@pytest.mark.parametrize("model", llm.DEFAULT_MODELS)
@pytest.mark.parametrize("text, label, franco", [LIVE[0], LIVE[4]])
def test_live_every_model_in_the_chain_returns_valid_json(model, text, label, franco):
    answer = llm.classify_review(text, model=model)
    if not answer["ok"] and answer["kind"] == "rate_limit":
        pytest.skip(f"{model} is rate-limited right now (free Groq plan)")
    assert answer["ok"], answer.get("error")
    assert answer["result"]["sentiment"] == label
    assert answer["result"]["is_franco_arabic"] == franco
