"""Multilingual sentiment through the Groq API (OpenAI-compatible endpoint), with a fallback chain.

How it works:
1. The review goes to a large language model with a system prompt that explains the task,
   including Franco-Arabic (Arabic written with Latin letters and digits).
2. The answer must be JSON with fixed fields:
   - gpt-oss models: STRICT json_schema mode (Groq can only produce JSON that matches the schema);
   - other models : JSON-object mode, with the schema written into the prompt.
   Either way the fields are checked again in Python (parse_answer) before they are used.
3. FALLBACK CHAIN: models are tried in order. We move to the next model ONLY when a model
   is rate-limited (HTTP 429), has a server error (5xx), times out, or returns invalid JSON.
   A wrong API key (401/403) or no internet would fail for every model, so we stop with a clear error.
4. A rate-limited model is skipped until the time Groq gives in its retry-after /
   x-ratelimit-reset headers, so we do not keep calling it.

API key: GROQ_API_KEY from the environment or Streamlit secrets (.streamlit/secrets.toml locally,
the Secrets box on Streamlit Community Cloud). It is only sent to the Groq endpoint in the
Authorization header and is never displayed, logged or cached.
The page keeps the same interface as before: status(), classify() and the LLMResult fields.
engines/translator.py reuses the same request builder, fallback chain and rate-limit memory
(build_body, run_chain, blocked_until), so both features share one Groq client.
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
# Checked against Groq's live model list (2026-11-23); Groq retired its Llama 3 models in 2026.
DEFAULT_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")
STRICT_SCHEMA_MODELS = {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}
CONNECT_TIMEOUT = 4     # a stalled TCP connect gives up quickly instead of waiting ~21 s
TIMEOUT_SECONDS = 25    # time allowed for the model's answer
MAX_CHARS = 5000
DEFAULT_RATE_LIMIT_WAIT = 60   # seconds to skip a rate-limited model when Groq does not say how long

# US$ per 1 million tokens (input, output), Groq docs 2026-11-23. Only used for cost estimates (05 notebook).
PRICES_PER_MILLION = {"openai/gpt-oss-120b": (0.15, 0.60), "openai/gpt-oss-20b": (0.075, 0.30)}

# Shared with engines/translator.py: how Franco-Arabic (Arabizi) is written.
FRANCO_ARABIC_NOTE = """Franco-Arabic (also called Arabizi):
Many Arabic speakers, especially Egyptians, write Arabic with Latin letters and use digits for Arabic
sounds that have no Latin letter: 2 = ء (hamza), 3 = ع (ain), 5 = خ (kha), 7 = ح (ha), 8 = ق (qaf), 9 = ص (sad).
This is real Arabic, NOT English and NOT gibberish. Examples:
- "el akl kan gamed awy" = "The food was really great" (Positive)
- "el service wehesh w mesh hargaa tany" = "The service is bad and I will not come back" (Negative)
- "el as3ar ghalya shwaya bas el makan 7elw" = "The prices are a bit high but the place is nice" (Positive)"""

SYSTEM_PROMPT = """You are a sentiment classifier for customer reviews of businesses (restaurants, shops, services).
The review can be written in ANY language.

IMPORTANT - """ + FRANCO_ARABIC_NOTE + """
For such text set "language" to "Arabic" and "is_franco_arabic" to true.

Rules:
- "sentiment" is the reviewer's OVERALL opinion and must be exactly "Positive" or "Negative" (no neutral).
  For mixed reviews decide which side dominates. Recognise sarcasm and negation ("not bad" is mildly positive).
- "confidence" is an integer from 0 to 100: how sure you are about the sentiment.
- "language" is the English name of the review's language, e.g. "English", "French", "Chinese", "Arabic".
- "english_translation" is a faithful English translation; if the review is already in English, use "".
- "reason" is ONE short English sentence (at most 25 words) explaining the decision.
Return only the JSON object."""

# Shorter prompt for BULK runs on English reviews (05_llm_comparison.ipynb): same task and fields, fewer
# tokens (the free plan allows about 8,000 tokens per minute). The dashboard always uses SYSTEM_PROMPT.
SHORT_SYSTEM_PROMPT = """Classify the overall sentiment of a customer review as "Positive" or "Negative"
(no neutral; for mixed reviews pick the dominant side; recognise sarcasm and negation).
"confidence": integer 0-100. "language": English name of the language. "is_franco_arabic": true only for
Arabic written in Latin letters. "english_translation": "" if the review is English, else a translation.
"reason": one short English sentence. Return only the JSON object."""

RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "language": {"type": "string"},
        "is_franco_arabic": {"type": "boolean"},
        "sentiment": {"type": "string", "enum": ["Positive", "Negative"]},
        "confidence": {"type": "integer"},
        "english_translation": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["language", "is_franco_arabic", "sentiment", "confidence", "english_translation", "reason"],
    "additionalProperties": False,
}

# Error kinds after which the NEXT model is tried (the problem belongs to this model or is temporary).
FALLBACK_KINDS = {"rate_limit", "server", "timeout", "invalid_json"}

# Rate-limited models: model -> time.time() when it may be used again. Module-level on purpose:
# Groq's limits belong to the API KEY, which every visitor of this app shares.
blocked_until: dict[str, float] = {}


def _new_session() -> requests.Session:
    """One kept-alive connection pool for all calls. Only failed *connections* are retried
    (the request was never sent), so a review is never classified twice."""
    session = requests.Session()
    retry = Retry(total=2, connect=2, read=0, status=0, other=0, backoff_factor=0.2, allowed_methods=None)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


_SESSION = _new_session()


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
    kind: str = ""              # rate_limit | server | timeout | invalid_json | skipped | ...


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
    is_franco_arabic: bool = False
    usage: tuple[int, int] = (0, 0)   # (input tokens, output tokens) of the answering call

    @property
    def used_fallback(self) -> bool:
        return len(self.attempts) > 1

    @property
    def language_label(self) -> str:
        return "Arabic – Franco (Arabizi)" if self.is_franco_arabic else self.language


class LLMUnavailable(Exception):
    def __init__(self, status: Status):
        super().__init__(status.title)
        self.status = status


class LLMFailed(Exception):
    """Every model failed or is rate-limited. retry_in: seconds until the first one is free again."""
    def __init__(self, attempts: list[Attempt], retry_in: float | None = None):
        super().__init__("All models failed")
        self.attempts = tuple(attempts)
        self.retry_in = retry_in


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


# ---------------------------------------------------------------- answer checking

def parse_answer(content: str) -> dict:
    """Read the model's JSON and check every field; raises ValueError for anything unexpected.
    Even in strict mode we check again: the app must never show a malformed answer."""
    data = json.loads(content or "")
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    missing = [f for f in RESULT_SCHEMA["required"] if f not in data]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    sentiment = str(data["sentiment"]).strip().capitalize()
    if sentiment not in ("Positive", "Negative"):
        raise ValueError(f"unexpected sentiment {data['sentiment']!r}")
    confidence = float(data["confidence"])
    if not 0 <= confidence <= 100:
        raise ValueError(f"confidence out of range: {data['confidence']!r}")
    if not isinstance(data["is_franco_arabic"], bool):
        raise ValueError("is_franco_arabic must be true or false")
    return {"sentiment": sentiment, "confidence": round(confidence) / 100,
            "language": str(data["language"]).strip() or "Unknown",
            "is_franco_arabic": data["is_franco_arabic"],
            "english_translation": str(data["english_translation"]).strip(),
            "reason": str(data["reason"]).strip()}


def duration_to_seconds(text) -> float | None:
    """Groq's reset headers look like '7.13s', '1m26.4s' or '2h3m'; retry-after is plain seconds."""
    if not text:
        return None
    parts = re.findall(r"([\d.]+)(h|m|s)", str(text))
    if not parts:
        try:
            return float(text)
        except ValueError:
            return None
    return sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in parts)


def rate_limit_wait(headers) -> float:
    """How long to skip a rate-limited model: retry-after, else the later x-ratelimit-reset-* value."""
    wait = duration_to_seconds(headers.get("retry-after"))
    if wait is None:
        resets = [duration_to_seconds(headers.get(h)) for h in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")]
        resets = [r for r in resets if r is not None]
        wait = max(resets) if resets else DEFAULT_RATE_LIMIT_WAIT
    return wait


# ---------------------------------------------------------------- one model

def _post(body: dict, key: str) -> requests.Response:
    """The only network call (a separate function so tests can replace it; no real API calls in tests)."""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    return _SESSION.post(_endpoint(), headers=headers, json=body, timeout=(CONNECT_TIMEOUT, TIMEOUT_SECONDS))


def build_body(model: str, system_prompt: str, user_text: str, schema: dict, schema_name: str,
               max_tokens: int = 1024) -> dict:
    """Request body for one model, temperature 0, with JSON output (shared with engines/translator.py)."""
    body = {"model": model, "temperature": 0, "max_completion_tokens": max_tokens,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]}
    if model in STRICT_SCHEMA_MODELS:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": schema_name, "strict": True, "schema": schema}}
        body["reasoning_effort"] = "low"     # gpt-oss "thinks" first; low is enough here and faster
    else:
        # JSON-object mode guarantees valid JSON but not our fields: put the schema in the prompt
        body["response_format"] = {"type": "json_object"}
        body["messages"][0]["content"] += "\n\nThe JSON object must follow this JSON schema exactly:\n" + json.dumps(schema)
    return body


def _request_body(model: str, review: str, short_prompt: bool) -> dict:
    prompt = SHORT_SYSTEM_PROMPT if short_prompt else SYSTEM_PROMPT
    return build_body(model, prompt, review, RESULT_SCHEMA, "review_sentiment")


def ask_model(model: str, text: str, key: str, short_prompt: bool = False) -> dict:
    """One sentiment call to one model (see ask)."""
    return ask(_request_body(model, text.strip()[:MAX_CHARS], short_prompt), key, parse_answer)


def ask(body: dict, key: str, parse) -> dict:
    """One call to one model; parse(content) checks the answer and raises ValueError when it is wrong.
    Returns {"ok": True, "data", "seconds", "usage"} or {"ok": False, "kind", "reason", "wait"} with kind
    in rate_limit, server, timeout, invalid_json, auth, connection, other."""
    started = time.perf_counter()
    try:
        response = _post(body, key)
    except requests.Timeout:
        return {"ok": False, "kind": "timeout", "reason": f"no answer within {TIMEOUT_SECONDS} s"}
    except requests.RequestException as exc:
        return {"ok": False, "kind": "connection", "reason": f"network error ({type(exc).__name__})"}

    code = response.status_code
    if code in (401, 403):
        return {"ok": False, "kind": "auth", "reason": f"HTTP {code}: the API key was rejected"}
    if code == 429:
        return {"ok": False, "kind": "rate_limit", "reason": "HTTP 429 · rate limited (free tier)",
                "wait": rate_limit_wait(response.headers)}
    if code >= 500:
        return {"ok": False, "kind": "server", "reason": f"HTTP {code} · server error"}
    if code == 400 and "json_validate_failed" in response.text:
        return {"ok": False, "kind": "invalid_json", "reason": "HTTP 400 · answer did not match the JSON schema"}
    if code != 200:
        return {"ok": False, "kind": "other", "reason": f"HTTP {code} · request rejected"}
    try:
        payload = response.json()
        data = parse(payload["choices"][0]["message"].get("content", ""))
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return {"ok": False, "kind": "invalid_json", "reason": f"unreadable answer ({exc})"[:140]}
    usage = payload.get("usage") or {}
    return {"ok": True, "data": data, "seconds": time.perf_counter() - started,
            "usage": (int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))}


# ---------------------------------------------------------------- the fallback chain (used by the page)

@dataclass(frozen=True)
class ChainAnswer:
    data: dict                  # what parse() returned
    model: str                  # the model that answered
    seconds: float              # total time including fallbacks
    attempts: tuple[Attempt, ...]
    usage: tuple[int, int]


def run_chain(make_body, parse, max_invalid_json: int | None = None) -> ChainAnswer:
    """The fallback chain, shared by classify() and engines/translator.py.

    make_body(model) builds the request, parse(content) checks the answer. Models are tried in order;
    raises LLMUnavailable (no key / key rejected / no internet: never falls back) or LLMFailed.
    max_invalid_json: None = an invalid answer moves on to the next model (classify); a number = how many
    invalid answers are allowed in total: after an invalid answer the SAME model is asked again, and when
    the limit is reached the chain stops (the translator: one retry, then fail gracefully)."""
    key = _api_key()
    if not key:
        raise LLMUnavailable(status())
    chain, attempts = models(), []
    invalid = 0
    started = time.perf_counter()
    for model in chain:
        if time.time() < blocked_until.get(model, 0):
            wait = blocked_until[model] - time.time()
            attempts.append(Attempt(model, False, f"skipped: rate-limited for about {wait:.0f} s more", "skipped"))
            continue
        while True:
            answer = ask(make_body(model), key, parse)
            if answer["ok"]:
                attempts.append(Attempt(model, True))
                return ChainAnswer(answer["data"], model, time.perf_counter() - started, tuple(attempts),
                                   answer["usage"])
            attempts.append(Attempt(model, False, answer["reason"], answer["kind"]))
            if answer["kind"] != "invalid_json" or max_invalid_json is None:
                break
            invalid += 1
            if invalid >= max_invalid_json:
                raise LLMFailed(attempts)          # retried once already: give up cleanly
        if answer["kind"] == "rate_limit":
            blocked_until[model] = time.time() + answer["wait"]
        if answer["kind"] == "auth":
            raise LLMUnavailable(Status(False, "The Groq API key was rejected",
                                        "api.groq.com answered 401/403 for the configured key, so no model is tried.",
                                        "Check GROQ_API_KEY"))
        if answer["kind"] == "connection":
            raise LLMUnavailable(Status(False, "Cannot reach the Groq API",
                                        "The request could not be sent (no internet or a firewall).",
                                        "Check the internet connection, then press Analyze again"))
        if answer["kind"] not in FALLBACK_KINDS:
            raise LLMFailed(attempts)          # e.g. HTTP 404/413: another model would not fix the request
    waits = [blocked_until[m] - time.time() for m in chain if blocked_until.get(m, 0) > time.time()]
    raise LLMFailed(attempts, retry_in=min(waits) if waits else None)


def classify(text: str) -> LLMResult:
    """Try the models in order; raise LLMUnavailable (no key / key rejected / no internet) or
    LLMFailed (every model failed or is rate-limited)."""
    review = text.strip()[:MAX_CHARS]
    answer = run_chain(lambda model: _request_body(model, review, False), parse_answer)
    d = answer.data
    is_english = d["language"].lower().startswith("english") and not d["is_franco_arabic"]
    return LLMResult(label=d["sentiment"], confidence=d["confidence"], language=d["language"],
                     is_english=is_english,
                     translation=None if is_english or not d["english_translation"] else d["english_translation"],
                     reasoning=d["reason"], model=answer.model, seconds=answer.seconds,
                     attempts=answer.attempts, is_franco_arabic=d["is_franco_arabic"], usage=answer.usage)


# ---------------------------------------------------------------- single model, plain dict (05 notebook)

def classify_review(text: str, model: str = DEFAULT_MODELS[0], short_prompt: bool = False) -> dict:
    """ONE fixed model, no fallback (a fair evaluation must not mix models).
    Returns {"ok": True, "result": {...}, "latency", "usage": {...}} or {"ok": False, "kind", "error", "retry_after"}."""
    key = _api_key()
    if not key:
        return {"ok": False, "kind": "auth", "error": "No Groq API key configured", "retry_after": None}
    answer = ask_model(model, text, key, short_prompt)
    if not answer["ok"]:
        return {"ok": False, "kind": answer["kind"], "error": answer["reason"], "retry_after": answer.get("wait")}
    d = answer["data"]
    result = {"language": d["language"], "is_franco_arabic": d["is_franco_arabic"], "sentiment": d["sentiment"],
              "confidence": round(d["confidence"] * 100), "english_translation": d["english_translation"],
              "reason": d["reason"]}
    return {"ok": True, "result": result, "latency": answer["seconds"],
            "usage": {"input_tokens": answer["usage"][0], "output_tokens": answer["usage"][1]}}


def cost_per_review(usage: dict, model: str) -> float:
    price_in, price_out = PRICES_PER_MILLION[model]
    return (usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1_000_000
