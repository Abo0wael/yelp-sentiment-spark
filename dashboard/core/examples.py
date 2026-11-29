"""The eight example buttons of the Try It Yourself page.

Texts for English, Not good, Français, 中文 and العربية are the ones shown in the
team dashboard screenshots; Sarcasm is the notebook's demo sentence (03_modeling,
Section 7.3). Franco-Arabic is Arabic written in Latin letters and digits.
"""

from __future__ import annotations

import random

from core import config
from core.facts import DEMO_PREDICTIONS

EXAMPLES = [
    # (key, label, group, text)
    ("english", "English", "Edge cases",
     "Absolutely loved it! The tacos were delicious and the staff were super friendly. Highly recommend."),
    ("not_good", "Not good", "Edge cases",
     "The pizza was not good at all and the waiter was rude. Not worth the money."),
    ("sarcasm", "Sarcasm", "Edge cases",
     "Oh great, another hour of waiting for cold food. Just what I needed!"),
    ("french", "Français", "Languages",
     "Le service était excellent et les plats délicieux, mais l'attente était un peu longue."),
    ("chinese", "中文", "Languages",
     "这家餐厅的菜很好吃，服务也很周到，下次还会再来。"),
    ("arabic", "العربية", "Languages",
     "الطعام كان باردا والخدمة سيئة جدا، "
     "لن أعود إلى هذا المطعم مرة أخرى."),
    ("franco", "Franco", "Languages",
     "El akl kan 7elw awi bas el service kan beta2 shwaya. Akid harga3 tany."),
]


def _review_files():
    path = config.find("reviews_clean.parquet")
    if path is None:
        return []
    return [path] if path.is_file() else sorted(path.glob("*.parquet"))


def reviews_summary() -> str | None:
    """How much of reviews_clean.parquet is on this machine (from Parquet metadata only)."""
    files = _review_files()
    if not files:
        return None
    import pyarrow.parquet as pq

    from core.facts import DATASET

    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    total = DATASET["clean_reviews"]
    share = "all" if rows >= total else f"{rows:,} of {total:,}"
    return f"{share} reviews in {len(files)} part file{'s' if len(files) != 1 else ''}; Random review samples from these"


def random_review() -> tuple[str, str]:
    """Return (text, provenance). Order of preference:
    1. the 500-review sample exported by 04_dashboard_data.ipynb (dashboard_data/v2/example_reviews,
       kept locally only because of the Yelp licence), which carries the true label;
    2. the full reviews_clean.parquet, when the shared folder is on this machine;
    3. the Phase 3 demo sentences (always available, e.g. on the cloud)."""
    sample = config.find("dashboard_data/v2/example_reviews")
    if sample is not None:
        try:
            import pandas as pd

            row = pd.read_parquet(sample).sample(1).iloc[0]
            label = "Positive" if int(row["label"]) == 1 else "Negative"
            return (str(row["text"]).strip(),
                    f"Random Yelp review · {int(row['stars'])}★ · true label {label} · {row['city']}, {row['state']} {int(row['year'])}")
        except Exception:
            pass
    files = _review_files()
    if files:
        try:
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(random.choice(files))
            group = random.randrange(parquet.num_row_groups)
            table = parquet.read_row_group(group, columns=["text", "stars"])
            row = random.randrange(table.num_rows)
            text = str(table.column("text")[row].as_py()).strip()
            stars = int(float(table.column("stars")[row].as_py()))
            label = "Positive" if stars >= 4 else "Negative"
            return text, f"Random Yelp review · {stars}★ · labelled {label}"
        except Exception:
            pass  # fall back to the notebook demo set below
    text, _, kind = random.choice(DEMO_PREDICTIONS)
    return text, f"Phase 3 demo sentence · {kind} (reviews_clean.parquet not found)"
