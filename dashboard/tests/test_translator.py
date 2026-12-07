"""The translator (engines/translator.py), tested with FAKE Groq answers: no real API calls, no key needed.

llm._post (the only network call, shared with the LLM mode) is replaced by a function that records the
request body and returns a fake response, or raises the exception requests would raise.
"""

import json

import pytest
import requests

from engines import llm, translator

MODEL_1, MODEL_2, MODEL_3 = llm.DEFAULT_MODELS
ARABIC = "الطعام كان باردا والخدمة سيئة جدا، لن أعود إلى هذا المطعم مرة أخرى."
FRANCO = "el makan 7elw bas el service wehesh gedan w mesh hargaa tany"
ENGLISH = "The food was cold and the waiter was rude. We will never come back to this place again."
GOOD = {"detected_language": "Arabic",
        "translation": "The food was cold and the service was very bad, I will not return to this restaurant again."}


class FakeResponse:
    def __init__(self, status=200, content=None, headers=None, text=""):
        self.status_code = status
        self.headers = headers or {}
        self._content = content
        self.text = text

    def json(self):
        return {"choices": [{"message": {"content": self._content}}], "usage": {"prompt_tokens": 80, "completion_tokens": 30}}


def ok(answer=GOOD):
    return FakeResponse(200, json.dumps(answer, ensure_ascii=False))


@pytest.fixture
def fake(monkeypatch):
    """install(answers): answers is a dict model -> response, or a list of responses given in order.
    Returns the list of request bodies sent."""
    llm.blocked_until.clear()
    translator.clear_cache()
    monkeypatch.setattr(llm, "_api_key", lambda: "test-key")
    monkeypatch.setattr(llm, "models", lambda: llm.DEFAULT_MODELS)
    bodies = []

    def install(answers):
        queue = list(answers) if isinstance(answers, list) else None

        def post(body, key):
            bodies.append(body)
            outcome = queue.pop(0) if queue is not None else answers[body["model"]]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        monkeypatch.setattr(llm, "_post", post)
        return bodies
    yield install
    llm.blocked_until.clear()
    translator.clear_cache()


def user_text(body):
    return body["messages"][1]["content"]


# ---------------------------------------------------------------- skipping English

def test_selected_english_is_not_translated(fake):
    bodies = fake({})
    result = translator.translate_to_english(ARABIC, "English")
    assert result.status == "skipped" and result.text == ARABIC
    assert bodies == []                                    # no API call


def test_auto_detect_confident_english_is_not_translated(fake):
    bodies = fake({})
    result = translator.translate_to_english(ENGLISH, "Auto-detect")
    assert result.status == "skipped" and result.text == ENGLISH and result.language == "English"
    assert bodies == []


def test_auto_detect_franco_arabic_is_translated_even_with_latin_letters(fake):
    bodies = fake({MODEL_1: ok({"detected_language": "Franco-Arabic", "translation": "The place is nice."})})
    result = translator.translate_to_english(FRANCO, "Auto-detect")
    assert result.translated and len(bodies) == 1


# ---------------------------------------------------------------- the prompt

@pytest.mark.parametrize("language", ["Arabic", "Egyptian Arabic", "French", "Chinese"])
def test_selected_language_is_named_in_the_prompt(fake, language):
    bodies = fake({MODEL_1: ok()})
    result = translator.translate_to_english(ARABIC, language)
    assert f"Source language: {language}" in user_text(bodies[0])
    assert result.language == language and result.language_label == f"{language} (selected)"


def test_franco_arabic_selection_is_explained_to_the_model(fake):
    bodies = fake({MODEL_1: ok()})
    translator.translate_to_english(FRANCO, "Franco-Arabic (Arabizi)")
    message = user_text(bodies[0])
    assert "Franco-Arabic" in message and "NOT English" in message and FRANCO in message


def test_request_is_a_literal_translation_at_temperature_0(fake):
    bodies = fake({MODEL_1: ok()})
    translator.translate_to_english(ARABIC, "Auto-detect")
    body = bodies[0]
    assert body["temperature"] == 0
    assert body["response_format"]["json_schema"]["schema"] == translator.TRANSLATION_SCHEMA
    system = body["messages"][0]["content"]
    for rule in ("Do NOT summarize", "negation", "sarcasm", "emoji"):
        assert rule in system
    assert "Source language: not given" in user_text(body)


def test_auto_detect_uses_the_detected_language(fake):
    fake({MODEL_1: ok()})
    result = translator.translate_to_english(ARABIC, "Auto-detect")
    assert result.translated and result.text == GOOD["translation"]
    assert result.language_label == "Arabic (auto-detected)" and result.model == MODEL_1


# ---------------------------------------------------------------- JSON checking and retry

@pytest.mark.parametrize("raw", ["not json", "[1, 2]", '{"translation": "x"}',
                                 '{"detected_language": "Arabic", "translation": ""}',
                                 '{"detected_language": 3, "translation": "x"}'])
def test_parse_rejects_bad_answers(raw):
    with pytest.raises(ValueError):
        translator.parse_translation(raw)


def test_invalid_json_is_retried_once(fake):
    bodies = fake([FakeResponse(200, "this is not JSON"), ok()])
    result = translator.translate_to_english(ARABIC, "Arabic")
    assert result.translated and result.text == GOOD["translation"]
    assert [b["model"] for b in bodies] == [MODEL_1, MODEL_1]   # the same model, asked again


def test_invalid_json_twice_fails_gracefully(fake):
    bodies = fake([FakeResponse(200, "not JSON"), FakeResponse(200, '{"translation": ""}'), ok()])
    result = translator.translate_to_english(ARABIC, "Arabic")
    assert result.status == "unavailable" and result.text == ARABIC        # the original text is classified
    assert "did not return a valid translation" in result.note
    assert len(bodies) == 2                                                # no third call


# ---------------------------------------------------------------- shared fallback chain, graceful failures

def test_rate_limit_falls_back_to_the_next_model(fake):
    bodies = fake({MODEL_1: FakeResponse(429, headers={"retry-after": "30"}), MODEL_2: ok()})
    result = translator.translate_to_english(ARABIC, "Arabic")
    assert result.translated and result.model == MODEL_2
    assert [b["model"] for b in bodies] == [MODEL_1, MODEL_2]
    assert llm.blocked_until[MODEL_1] > 0                  # the same rate-limit memory as the LLM mode


@pytest.mark.parametrize("status", [401, 403])
def test_bad_key_does_not_fall_back(fake, status):
    bodies = fake({MODEL_1: FakeResponse(status), MODEL_2: ok()})
    result = translator.translate_to_english(ARABIC, "Arabic")
    assert result.status == "unavailable" and result.text == ARABIC
    assert [b["model"] for b in bodies] == [MODEL_1]       # model 2 was never tried


def test_all_models_rate_limited_gives_the_original_text(fake):
    fake({m: FakeResponse(429, headers={"retry-after": "42"}) for m in llm.DEFAULT_MODELS})
    result = translator.translate_to_english(ARABIC, "Arabic")
    assert result.status == "unavailable" and result.text == ARABIC
    assert "rate-limited" in result.note


def test_network_error_gives_the_original_text(fake):
    fake({MODEL_1: requests.ConnectionError(), MODEL_2: ok()})
    result = translator.translate_to_english(ARABIC, "Arabic")
    assert result.status == "unavailable" and result.text == ARABIC
    assert "cannot reach the Groq API" in result.note


def test_unavailable_auto_detect_does_not_claim_a_language(fake):
    fake({MODEL_1: requests.ConnectionError()})
    assert translator.translate_to_english(ARABIC, "Auto-detect").language_label == "Language not detected"


def test_no_key_gives_the_original_text(fake, monkeypatch):
    bodies = fake({MODEL_1: ok()})
    monkeypatch.setattr(llm, "_api_key", lambda: None)
    result = translator.translate_to_english(ARABIC, "Arabic")
    assert result.status == "unavailable" and "no groq api key" in result.note.lower()
    assert bodies == []


def test_unexpected_error_never_crashes(fake, monkeypatch):
    fake({MODEL_1: ok()})
    monkeypatch.setattr(llm, "run_chain", lambda *a, **k: 1 / 0)
    result = translator.translate_to_english(ARABIC, "Arabic")
    assert result.status == "unavailable" and result.text == ARABIC


# ---------------------------------------------------------------- cache

def test_cache_hit_makes_no_second_call(fake):
    bodies = fake({MODEL_1: ok()})
    first = translator.translate_to_english(ARABIC, "Arabic")
    second = translator.translate_to_english(ARABIC, "Arabic")
    assert len(bodies) == 1
    assert not first.cached and second.cached and second.text == first.text


def test_failures_are_not_cached(fake):
    bodies = fake([FakeResponse(503), FakeResponse(503), FakeResponse(503), ok()])
    assert translator.translate_to_english(ARABIC, "Arabic").status == "unavailable"
    assert translator.translate_to_english(ARABIC, "Arabic").translated   # tried again, not served from cache
    assert len(bodies) == 4


def test_a_different_language_choice_is_a_different_cache_entry(fake):
    bodies = fake({MODEL_1: ok()})
    translator.translate_to_english(ARABIC, "Arabic")
    translator.translate_to_english(ARABIC, "Egyptian Arabic")
    assert len(bodies) == 2
