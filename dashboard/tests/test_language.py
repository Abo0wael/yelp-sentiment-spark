"""Language checks before the Spark model answers: other scripts, Franco-Arabic, other Latin languages."""

import pytest

from core import examples
from core.language_hints import detect_language, looks_like_franco_arabic, spark_input_warning
from engines.spark_model import kept_letter_share

FRANCO = [
    "el akl kan gamed awy w el service 7elw bas el as3ar ghalya shwaya",
    "el makan 7elw bas el service wehesh gedan w mesh hargaa tany",
    "El akl kan 7elw awi bas el service kan beta2 shwaya. Akid harga3 tany.",
]
NOT_FRANCO = [
    "The food was great and the staff were friendly.",
    "We came at 7pm for the 2nd time, 3rd floor table, 5th visit overall.",
    "El Toro has the best tacos in town but the line is long.",
    "Le service était excellent.",
]


@pytest.mark.parametrize("text", FRANCO)
def test_franco_is_detected(text):
    assert looks_like_franco_arabic(text)


@pytest.mark.parametrize("text", NOT_FRANCO)
def test_normal_text_is_not_franco(text):
    assert not looks_like_franco_arabic(text)


def warning_kind(text):
    hint = spark_input_warning(text, kept_letter_share(text))
    return hint[0] if hint else None


@pytest.mark.parametrize("key, expected", [("english", None), ("not_good", None), ("sarcasm", None),
                                           ("french", "language"), ("chinese", "script"),
                                           ("arabic", "script"), ("franco", "franco")])
def test_every_example_gets_the_right_warning(key, expected):
    text = next(t for k, _, _, t in examples.EXAMPLES if k == key)
    assert warning_kind(text) == expected


def test_language_detection():
    pytest.importorskip("langdetect", reason="langdetect not installed (pip install -r dashboard/requirements.txt)")
    assert detect_language("Le service était excellent et les plats délicieux, mais l'attente était longue.") == "fr"
    assert detect_language("The food was cold and the waiter was rude to us.") == "en"
    assert detect_language("Too short") == "unknown"            # fewer than 4 words: no guess
