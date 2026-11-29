"""The LLM fallback chain, tested with FAKE HTTP answers: no real API calls, no key needed.

llm._post (the only network call) is replaced by a function that returns, per model, a fake
response (status code, headers, JSON) or raises the same exception requests would raise.
"""

import json

import pytest
import requests

from engines import llm

MODEL_1, MODEL_2, MODEL_3 = llm.DEFAULT_MODELS
GOOD = {"language": "English", "is_franco_arabic": False, "sentiment": "Negative", "confidence": 90,
        "english_translation": "", "reason": "Bad food."}


class FakeResponse:
    def __init__(self, status=200, content=None, headers=None, text=""):
        self.status_code = status
        self.headers = headers or {}
        self._content = content
        self.text = text

    def json(self):
        return {"choices": [{"message": {"content": self._content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


def ok(answer=GOOD):
    return FakeResponse(200, json.dumps(answer))


@pytest.fixture
def fake(monkeypatch):
    """Install fake answers per model; returns the list of models that were called."""
    llm.blocked_until.clear()
    monkeypatch.setattr(llm, "_api_key", lambda: "test-key")
    monkeypatch.setattr(llm, "models", lambda: llm.DEFAULT_MODELS)
    calls = []

    def install(behaviour):
        def post(body, key):
            calls.append(body["model"])
            outcome = behaviour[body["model"]]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        monkeypatch.setattr(llm, "_post", post)
        return calls
    yield install
    llm.blocked_until.clear()


def test_first_model_answers(fake):
    calls = fake({MODEL_1: ok()})
    result = llm.classify("bad food")
    assert result.model == MODEL_1 and not result.used_fallback
    assert calls == [MODEL_1]


def test_rate_limit_on_model_1_falls_back_to_model_2(fake):
    calls = fake({MODEL_1: FakeResponse(429, headers={"retry-after": "30"}), MODEL_2: ok()})
    result = llm.classify("bad food")
    assert result.model == MODEL_2 and result.used_fallback
    assert result.attempts[0].kind == "rate_limit"
    assert calls == [MODEL_1, MODEL_2]
    assert llm.blocked_until[MODEL_1] > 0                 # remembered as rate-limited


def test_rate_limited_model_is_skipped_until_reset(fake):
    calls = fake({MODEL_1: FakeResponse(429, headers={"x-ratelimit-reset-tokens": "1m26.4s"}), MODEL_2: ok()})
    llm.classify("first review")
    llm.classify("second review")
    assert calls == [MODEL_1, MODEL_2, MODEL_2]           # model 1 is NOT called a second time


def test_invalid_json_on_model_1_falls_back_to_model_2(fake):
    calls = fake({MODEL_1: FakeResponse(200, "this is not JSON"), MODEL_2: ok()})
    result = llm.classify("bad food")
    assert result.model == MODEL_2 and result.attempts[0].kind == "invalid_json"
    assert calls == [MODEL_1, MODEL_2]


def test_wrong_field_values_count_as_invalid_json(fake):
    fake({MODEL_1: ok({**GOOD, "sentiment": "Neutral"}), MODEL_2: ok()})
    assert llm.classify("bad food").model == MODEL_2


def test_server_error_and_timeout_fall_back(fake):
    calls = fake({MODEL_1: FakeResponse(503), MODEL_2: requests.Timeout(), MODEL_3: ok()})
    assert llm.classify("bad food").model == MODEL_3
    assert calls == [MODEL_1, MODEL_2, MODEL_3]


@pytest.mark.parametrize("status", [401, 403])
def test_bad_key_does_not_fall_back(fake, status):
    calls = fake({MODEL_1: FakeResponse(status), MODEL_2: ok()})
    with pytest.raises(llm.LLMUnavailable) as error:
        llm.classify("bad food")
    assert "rejected" in error.value.status.title
    assert calls == [MODEL_1]                             # model 2 was never tried


def test_no_internet_does_not_fall_back(fake):
    calls = fake({MODEL_1: requests.ConnectionError(), MODEL_2: ok()})
    with pytest.raises(llm.LLMUnavailable):
        llm.classify("bad food")
    assert calls == [MODEL_1]


def test_all_models_fail_gives_the_time_until_the_first_reset(fake):
    fake({m: FakeResponse(429, headers={"retry-after": "42"}) for m in llm.DEFAULT_MODELS})
    with pytest.raises(llm.LLMFailed) as error:
        llm.classify("bad food")
    assert len(error.value.attempts) == 3
    assert 40 <= error.value.retry_in <= 42
