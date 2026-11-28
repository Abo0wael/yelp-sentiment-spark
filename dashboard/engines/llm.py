"""Multilingual sentiment through the Groq API (OpenAI-compatible endpoint).

This module is self-contained so the team's original implementation can
replace it: keep the `status()` and `classify()` signatures and the
`LLMResult` fields, and the Try It page keeps working.

API key: read from the GROQ_API_KEY environment variable or Streamlit secrets
(`.streamlit/secrets.toml`). It is only sent to the Groq endpoint in the
Authorization header and is never displayed, logged or cached.
GROQ_BASE_URL optionally points at another OpenAI-compatible endpoint (a proxy).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from core import config

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
# Chat models offered by Groq and verified against the live API (llama-3.3-70b-versatile is no longer offered).
DEFAULT_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")
CONNECT_TIMEOUT = 4     # a stalled TCP connect moves on to the next address instead of waiting ~21 s
TIMEOUT_SECONDS = 25    # time allowed for the model's answer
MAX_CHARS = 5000


def _new_session() -> requests.Session:
    """One kept-alive connection pool for all calls. Only failed *connections* are retried
    (the request was never sent), so a review is never classified twice."""
    session = requests.Session()
    retry = Retry(total=2, connect=2, read=0, status=0, other=0, backoff_factor=0.2, allowed_methods=None)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


_SESSION = _new_session()

SYSTEM_PROMPT = """You classify customer reviews of businesses (from Yelp) as Positive or Negative.
There is no neutral class: decide which side the review leans to overall.
The review can be in any language, including Franco-Arabic (Arabic written with Latin letters and digits such as 2, 3, 7).
Reply with one JSON object and nothing else:
{"sentiment": "Positive" or "Negative",
 "confidence": number between 0 and 1,
 "language": English name of the review's language (use "Franco-Arabic" for Arabic in Latin letters),
 "is_english": true or false,
 "translation": faithful English translation if the review is not in English, otherwise null,
 "reasoning": one short sentence explaining the decision}"""


@dataclass(frozen=True)
class Status:
    ready: bool
    title: str
    detail: str
    fix: str = ""


@dataclass(frozen=True)
class Attempt:
    model: str
    ok: bool
    reason: str = ""


@dataclass(frozen=True)
class LLMResult:
    label: str                  # "Positive" | "Negative"
    confidence: float           # 0..1, as reported by the model
    language: str
    is_english: bool
    translation: str | None
    reasoning: str
    model: str                  # the model that answered
    seconds: float              # total time including fallbacks
    attempts: tuple[Attempt, ...] = field(default_factory=tuple)

    @property
    def used_fallback(self) -> bool:
        return len(self.attempts) > 1


class LLMUnavailable(Exception):
    def __init__(self, status: Status):
        super().__init__(status.title)
        self.status = status


class LLMFailed(Exception):
    def __init__(self, attempts: list[Attempt]):
        super().__init__("All models failed")
        self.attempts = tuple(attempts)


def models() -> tuple[str, ...]:
    configured = config.setting("GROQ_MODELS")
    if configured:
        chain = tuple(m.strip() for m in configured.split(",") if m.strip())
        if chain:
            return chain
    return DEFAULT_MODELS


def _endpoint() -> str:
    base = (config.setting("GROQ_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    return f"{base}/chat/completions"


def _api_key() -> str | None:
    key = config.setting("GROQ_API_KEY")
    return key.strip() if key and key.strip() else None


def status() -> Status:
    if not _api_key():
        return Status(False, "No Groq API key configured",
                      "The multilingual mode calls the Groq API and needs a key.",
                      "Set GROQ_API_KEY in the environment or in .streamlit/secrets.toml")
    chain = models()
    return Status(True, "LLM ready", f"Groq · {chain[0]}" + (f" + {len(chain) - 1} fallback" if len(chain) > 1 else ""))


def _parse(content: str) -> dict:
    match = re.search(r"\{.*\}", content or "", re.S)
    if not match:
        raise ValueError("no JSON in reply")
    data = json.loads(match.group(0))
    sentiment = str(data.get("sentiment", "")).strip().capitalize()
    if sentiment not in ("Positive", "Negative"):
        raise ValueError(f"unexpected sentiment {sentiment!r}")
    confidence = float(data.get("confidence", 0))
    if confidence > 1:
        confidence /= 100.0
    data["sentiment"] = sentiment
    data["confidence"] = max(0.0, min(1.0, confidence))
    return data


def _reason(response: requests.Response) -> str:
    try:
        message = response.json().get("error", {}).get("message", "")
    except Exception:
        message = ""
    names = {400: "rejected the request", 404: "model not found", 413: "review too long",
             429: "rate limited", 500: "server error", 502: "bad gateway", 503: "unavailable"}
    reason = f"HTTP {response.status_code} · {names.get(response.status_code, 'error')}"
    return f"{reason}: {message[:120]}" if message else reason


def classify(text: str) -> LLMResult:
    key = _api_key()
    if not key:
        raise LLMUnavailable(status())

    review = text.strip()[:MAX_CHARS]
    attempts: list[Attempt] = []
    started = time.perf_counter()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    for model in models():
        body = {
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": f"Review:\n{review}"}],
            "temperature": 0,
            "max_completion_tokens": 1024,
            "response_format": {"type": "json_object"},
        }
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        try:
            response = _SESSION.post(_endpoint(), headers=headers, json=body,
                                     timeout=(CONNECT_TIMEOUT, TIMEOUT_SECONDS))
        except requests.Timeout:
            attempts.append(Attempt(model, False, f"no answer within {TIMEOUT_SECONDS} s"))
            continue
        except requests.RequestException as exc:
            attempts.append(Attempt(model, False, f"network error ({type(exc).__name__})"))
            continue

        if response.status_code == 401:
            raise LLMUnavailable(Status(False, "The Groq API key was rejected",
                                        "api.groq.com answered 401 Unauthorized for the configured key.",
                                        "Check GROQ_API_KEY"))
        if response.status_code != 200:
            attempts.append(Attempt(model, False, _reason(response)))
            continue

        try:
            content = response.json()["choices"][0]["message"].get("content", "")
            data = _parse(content)
        except Exception as exc:
            attempts.append(Attempt(model, False, f"unreadable answer ({exc})"[:140]))
            continue

        attempts.append(Attempt(model, True))
        translation = data.get("translation")
        is_english = bool(data.get("is_english", False))
        return LLMResult(
            label=data["sentiment"],
            confidence=data["confidence"],
            language=str(data.get("language") or "Unknown"),
            is_english=is_english,
            translation=None if is_english or not translation else str(translation),
            reasoning=str(data.get("reasoning") or "").strip(),
            model=model,
            seconds=time.perf_counter() - started,
            attempts=tuple(attempts),
        )

    raise LLMFailed(attempts)
