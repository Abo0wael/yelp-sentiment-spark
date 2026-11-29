"""Store the Spark model's answers for a few fixed sentences, so the exported-weights predictor
can be checked on ANY machine (also without Spark, Java or the licensed review sample).

    python scripts/make_parity_fixture.py

Writes dashboard/tests/fixtures/parity_expected.json: [{"text", "label", "p_positive"}, ...]
computed by the real Spark PipelineModel. Run it again only if the model changes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

from engines import spark_model  # noqa: E402

OUTPUT = ROOT / "dashboard" / "tests" / "fixtures" / "parity_expected.json"

# Demo sentences (03_modeling.ipynb Section 7.3, the Try It examples) and edge cases for every
# cleaning rule: curly apostrophes, URLs, won't / can't / n't, digits and fragments, accents,
# non-breaking spaces, other scripts, empty text.
SENTENCES = [
    "The food was cold and the waiter was rude. Never coming back.",
    "Absolutely loved it! Best tacos in town and super friendly staff.",
    "The pizza was not good at all.",
    "Not bad, actually. I would come back.",
    "Oh great, another hour of waiting for cold food. Just what I needed!",
    "The food was cold and the waiter was rude.",
    "Absolutely loved it, best tacos in town!",
    "I didn't like it. We won't come back and I can't recommend it.",
    "Don’t go: the waiter’s attitude was awful… see https://www.yelp.com/biz/abc and www.example.com",
    "1st visit, 2nd floor, 3rd time, 10-ish minutes wait in St. Louis",
    "Café “très bon” — naïve façade, but the crème brûlée was great!",
    "NOT GOOD AT ALL\twaiter\nrude",
    "el makan 7elw bas el service wehesh gedan w mesh hargaa tany",
    "这家餐厅的菜很好吃，服务也很周到，下次还会再来。",
    "الطعام كان باردا والخدمة سيئة جدا",
    "",
]


def main() -> None:
    answers = spark_model.predict_many(SENTENCES)
    rows = [{"text": t, "label": label, "p_positive": p} for t, (label, p) in zip(SENTENCES, answers)]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"source": "Spark PipelineModel dashboard/assets/sentiment_model, pyspark 4.0.5",
                                  "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(rows)} expected answers to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
