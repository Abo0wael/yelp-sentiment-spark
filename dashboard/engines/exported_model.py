"""Pure-Python copy of the Spark model's INFERENCE, used only when Spark/Java cannot start
(for example on a small cloud server). Training and all data processing were done with Spark;
this file only re-applies the already-trained model, step by step, with the exact parameters
that scripts/export_model_weights.py read out of the saved Spark PipelineModel:

  Spark stage                        what we do here (same order, same parameters)
  1 SQLTransformer (Phase 2 cleaner) lower-case, then the same 7 regexp_replace rules, then trim
  2 RegexTokenizer                   split on whitespace, keep tokens with at least 2 characters
  3 StopWordsRemover                 remove the Phase 2 stop-word list (negations were kept)
  4 StopWordsRemover (fragments)     remove "st", "nd", "rd", "th", "ish"
  5 NGram(n=2)                       word pairs from neighbouring words
  6 CountVectorizer x 2              count the words / pairs that are in the two vocabularies
  7 VectorAssembler                  word features first, then pair features
  8 IDF                              multiply each count by the term's IDF weight
  9 LogisticRegression               score = intercept + sum(coef * tfidf); P = 1 / (1 + e^-score)

tests/test_parity.py checks on 200+ reviews that the label is identical to Spark's and that
P(positive) differs by less than 1e-6.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache

from core import config

WEIGHTS_FILE = config.ASSETS_DIR / "model_weights.json"


def available() -> bool:
    return WEIGHTS_FILE.exists()


def java_regex_to_python(pattern: str) -> str:
    """Spark uses Java regular expressions. Two differences matter for our 7 rules:
    in Java, \\s and \\S mean ASCII whitespace only, while Python's also match Unicode spaces
    (e.g. the non-breaking space). We write the ASCII set out explicitly so both behave the same."""
    ascii_space = r" \t\n\x0B\f\r"
    return pattern.replace(r"\S", f"[^{ascii_space}]").replace(r"\s", f"[{ascii_space}]")


@lru_cache(maxsize=1)
def _weights() -> dict:
    with open(WEIGHTS_FILE, encoding="utf-8") as f:
        w = json.load(f)
    w["cleaning_python"] = [(re.compile(java_regex_to_python(p)), r) for p, r in w["cleaning_rules"]]
    w["stop_set"] = {s.lower() for s in w["stop_words"]}
    w["fragment_set"] = {s.lower() for s in w["fragment_words"]}
    w["word_index"] = {t: i for i, t in enumerate(w["word_vocabulary"])}
    w["pair_index"] = {t: i for i, t in enumerate(w["pair_vocabulary"])}
    return w


def clean(text: str) -> str:
    """Step 1: the Phase 2 SQLTransformer, trim(regexp_replace(...(lower(coalesce(text, ''))))).
    SQL trim() removes spaces only; after rule 6 only a-z and spaces are left anyway."""
    out = (text or "").lower()
    for pattern, replacement in _weights()["cleaning_python"]:
        out = pattern.sub(replacement, out)
    return out.strip(" ")


def tokens(text: str) -> tuple[list[str], list[str]]:
    """Steps 1-5: returns (words, word pairs) exactly as the CountVectorizers receive them."""
    w = _weights()
    tokenizer = w["tokenizer"]
    cleaned = clean(text)
    if tokenizer["to_lowercase"]:
        cleaned = cleaned.lower()
    split = re.split(java_regex_to_python(tokenizer["pattern"]), cleaned)          # gaps=True: split ON the pattern
    words = [t for t in split if len(t) >= tokenizer["min_token_length"]]
    words = [t for t in words if t.lower() not in w["stop_set"]]                   # caseSensitive=False
    words = [t for t in words if t.lower() not in w["fragment_set"]]
    n = w["ngram_n"]
    pairs = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return words, pairs


def predict(text: str, top_n: int = 5) -> tuple[str, float, dict]:
    """Returns (label, P(positive), contributions) with the same meaning as the Spark engine."""
    w = _weights()
    words, pairs = tokens(text)
    n_words = len(w["word_vocabulary"])
    features: dict[int, float] = {}
    for counts, index, offset, min_tf in ((Counter(words), w["word_index"], 0, w["word_min_tf"]),
                                          (Counter(pairs), w["pair_index"], n_words, w["pair_min_tf"])):
        for term, count in counts.items():
            if term in index and count >= min_tf:            # CountVectorizer (minTF >= 1 is an absolute count)
                i = offset + index[term]
                features[i] = count * w["idf"][i]            # IDF
    score = w["intercept"] + sum(w["coefficients"][i] * x for i, x in features.items())
    p_positive = 1.0 / (1.0 + math.exp(-score))
    label = "Positive" if p_positive > w["threshold"] else "Negative"
    terms = w["word_vocabulary"] + w["pair_vocabulary"]
    items = [(terms[i], w["coefficients"][i] * x) for i, x in features.items()]
    contributions = {"positive": sorted([t for t in items if t[1] > 0], key=lambda t: -t[1])[:top_n],
                     "negative": sorted([t for t in items if t[1] < 0], key=lambda t: t[1])[:top_n]}
    return label, p_positive, contributions
