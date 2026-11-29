"""Warnings about inputs the Spark model cannot read well. Display only: nothing here
changes what is sent to the model or what it predicts.

The Phase 2 cleaner keeps only the letters a-z, and the model learned English Yelp
vocabulary. Two cases therefore give unreliable answers:
- text in another script (Arabic, Chinese): its letters are removed before the model sees it;
- Franco-Arabic (Arabizi): Arabic written with Latin letters and digits such as 3, 7, 2.
  The letters survive the cleaner but the words are unknown to the model.
"""

from __future__ import annotations

import re

# Letters that the Phase 2 cleaner keeps
_LATIN = re.compile(r"[a-z]")
_NON_LATIN_SCRIPT = re.compile(r"[؀-ۿݐ-ݿ一-鿿぀-ヿ가-힯]")

# Arabizi uses digits for Arabic sounds: 2 (hamza), 3 (ain), 5 (kha), 6 (ta), 7 (ha), 8, 9.
_ARABIZI_DIGIT = re.compile(r"[2356789]")
_TOKEN = re.compile(r"[a-z0-9']+")
_URL = re.compile(r"https?://\S+|www\.\S+")

# English tokens that also mix letters and those digits
_ENGLISH_NUMERIC = [
    re.compile(r"^\d+(st|nd|rd|th)$"),                                  # 2nd, 3rd, 25th
    re.compile(r"^\d+(am|pm|k|m|x|s|h|hr|hrs|min|mins|lb|lbs|oz|ml|l|kg|g|mm|cm|in|ft|mph|gb|mb|ish|yo|yr|yrs|ers|s)$"),
    re.compile(r"^[a-z]{1,3}\d+[a-z]?$"),                                # mp3, b2b, h2o, ps5, i7, 4g
    re.compile(r"^[a-z]+\d{2,}$"),                                       # covid19, route66
    re.compile(r"^\d+(star|stars|up|d|guys|way|ways|day|days|top|some|ever|for\d*)$"),   # 5star, 7up, 3d, 5guys
    re.compile(r"^\d+[a-z]{1,2}$"),                                      # 2p, 7p, 3x, 5s
    re.compile(r"^\d+'s$"),                                              # 5's
    re.compile(r"^\d{2,}[a-z]+$"),                                       # 99cents, 24hours: Arabizi uses one digit
]
# Arabizi words are short; a digit glued to a long letter run is a name or a typo (core3brewery)
_LONG_LETTER_RUN = re.compile(r"[a-z]{6,}")

# Frequent Franco-Arabic words (Egyptian and Levantine) that are not English words
_FRANCO_WORDS = {
    "awi", "awy", "gedan", "gdn", "geddan", "mesh", "msh", "mish", "ya3ni", "yaani", "wallahi", "wallah",
    "akl", "akla", "mafish", "mafeesh", "keda", "kda", "kaza", "tamam", "khalas", "5alas", "7elw", "7elwa",
    "helw", "helwa", "aywa", "la2", "ezay", "izay", "leh", "lih", "feen", "3ala", "3al", "shwaya",
    "shwya", "chwaya", "ktir", "kteer", "mnih", "mni7", "hayda", "shu", "chou", "lesh", "akid",
    "akeed", "tany", "tani", "7aga", "haga", "bgd", "begad", "gamed", "gamda", "momtaz", "momtaza",
    "wa7esh", "we7esh", "wehesh", "harga3", "hargaa", "mat3am", "bta3", "beta3", "beta2", "delwa2ty",
    "dlw2ty", "3ayz", "3ayza", "enta", "enty", "enti", "e7na", "ehna", "homa", "kaman", "kamaan", "bardo",
    "3shan", "3ashan", "alashan", "ma3", "kont", "kunt", "mesh3arf", "ba2a", "khales", "5ales",
    "zayy", "awel", "tab3an", "inshallah", "mashallah", "habibi", "ahla", "a7la", "aho", "ahu",
}


def _is_english_numeric(token: str) -> bool:
    return bool(_LONG_LETTER_RUN.search(token)) or any(p.match(token) for p in _ENGLISH_NUMERIC)


def franco_arabic_signals(text: str) -> tuple[int, int, int]:
    """(tokens with Arabizi digits, Franco-Arabic words, all word tokens)."""
    without_urls = _URL.sub(" ", (text or "").lower())       # same URL step as the Phase 2 cleaner
    tokens = _TOKEN.findall(without_urls)
    digit_words = sum(
        1 for t in tokens
        if _LATIN.search(t) and _ARABIZI_DIGIT.search(t) and not _is_english_numeric(t))
    franco_words = sum(1 for t in tokens if t in _FRANCO_WORDS)
    return digit_words, franco_words, len(tokens)


def looks_like_franco_arabic(text: str) -> bool:
    """True for likely Arabizi. Several signals are required, so one odd token in an
    English review (a product name, a typo) does not trigger it."""
    digit_words, franco_words, total = franco_arabic_signals(text)
    if total == 0:
        return False
    if digit_words >= 1 and franco_words >= 1:
        return True
    if digit_words >= 2 and digit_words / total >= 0.04:     # dense, not a few numbers in a long English review
        return True
    return franco_words >= 2 and franco_words / total >= 0.1


def non_latin_share(text: str) -> float:
    """Share of the review's letters written in Arabic, Chinese, Japanese or Korean script."""
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _NON_LATIN_SCRIPT.match(c)) / len(letters)


def spark_input_warning(text: str, kept_letters: float) -> tuple[str, str] | None:
    """(kind, message) when the Spark answer should be read with caution, else None.

    kind: "script" (most letters removed), "mixed" (part of the review removed) or
    "franco" (Latin letters kept but Franco-Arabic words)."""
    if kept_letters < 0.6:
        removed = round((1 - kept_letters) * 100)
        return ("script",
                f"The Spark model only reads the letters a–z. {removed}% of this review’s letters were "
                "removed before the model saw it, so this answer is not reliable. Use the LLM mode for reviews "
                "that are not in English.")
    share = non_latin_share(text)
    if share >= 0.1:
        return ("mixed",
                f"Part of this review is not in English: {round(share * 100)}% of its letters are in another "
                "script and were removed before the Spark model saw them, so it judged only the English part. "
                "Use the LLM mode to read the whole review.")
    if looks_like_franco_arabic(text):
        return ("franco",
                "This looks like Franco-Arabic (Arabic written in Latin letters and numbers). The Spark model was "
                "trained on English Yelp reviews and does not know these words, so its answer may not be "
                "accurate. Use the LLM mode for a better reading of Franco-Arabic.")
    language = detect_language(text)
    if language not in ("en", "unknown"):
        name = LANGUAGE_NAMES.get(language, language)
        return ("language",
                f"Detected language: {name}. This model was trained on English reviews only, so this answer is "
                "unreliable. Switch to the LLM mode for other languages or Franco-Arabic.")
    return None


# Common languages, for the warning text (langdetect returns ISO codes).
LANGUAGE_NAMES = {"fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese",
                  "nl": "Dutch", "tr": "Turkish", "id": "Indonesian", "pl": "Polish", "ro": "Romanian",
                  "sv": "Swedish", "da": "Danish", "no": "Norwegian", "fi": "Finnish", "ca": "Catalan"}


def detect_language(text: str) -> str:
    """ISO code of the text's language ('en', 'fr', ...) or 'unknown'.
    langdetect is a small statistical detector; it is unreliable on very short texts, so those
    (fewer than 4 words) return 'unknown' and get no warning. Its random seed is fixed so the
    same text always gives the same answer. A language is only reported when langdetect is at
    least 80% sure, so a slightly unusual English sentence does not trigger a false warning."""
    if len(text.split()) < 4:
        return "unknown"
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0
        best = detect_langs(text)[0]
        return best.lang if best.prob >= 0.80 else "unknown"
    except Exception:          # package missing, or no letters to analyse
        return "unknown"
