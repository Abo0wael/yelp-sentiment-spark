"""About: the project, the Big Data workflow, and what this installation can see."""

from __future__ import annotations

from core import data
from core.facts import (DATASET, LIMITATIONS, PHASES, PIPELINE_EXAMPLE, PREPROCESSING, QUALITY,
                        SPARK_FEATURES, SPARK_VERSION, TRAINING)
from core.fmt import esc, num, pct
from engines import llm, spark_model
from ui import components as ui
from core import examples

FAQ = [
    ("Why were 3-star reviews removed?",
     "Three stars is neutral or mixed: such reviews hold both praise and complaints and blur the line between the "
     "classes. Removing them (691,934 reviews, about 10%) gives a clear two-class task. A three-class model is future work."),
    ("Why TF-IDF and word pairs?",
     "TF-IDF gives weight to words that are frequent in one review but rare overall, so telling words such as “rude” "
     "or “delicious” count more than “food”. Word pairs keep a little word order, so “not good” "
     "becomes a feature of its own. That is why Phase 2 keeps negation words such as “not”, “no” and “never”."),
    ("Why class weights instead of undersampling?",
     "Undersampling would throw away about two thirds of the positive reviews. Class weights keep all the data and make a "
     "mistake on a negative review cost about three times more, so both classes matter equally in training."),
    ("Why Spark rather than pandas?",
     "6.3M reviews and 5 GB of text do not fit comfortably in one pandas process, and text processing multiplies the data. "
     "Spark processes partitions in parallel, spills to disk when needed, and the same code runs on a cluster unchanged."),
    ("How was data leakage avoided?",
     "The split happens before any learning. Class weights, vocabularies, IDF and all tuning are fitted on training data "
     "only, inside each cross-validation fold too, and the test set is used once for the final evaluation."),
]


def render() -> None:
    ui.show(ui.opener("Big Data course project, phases 1 to 5", ["From raw JSON", "to a live classifier"],
                      "How the team turned the Yelp Open Dataset into labelled Parquet, analysed it with Apache "
                      "Spark, trained a sentiment model with Spark MLlib, and built this dashboard.", cls="ab-open"))
    _phases()
    _pipeline()
    _why_spark()
    _quality()
    _faq()
    _model_vs_llm()
    _fallback()
    _team()
    _status()


def _phases() -> None:
    labels = {"done": "Done", "current": "This dashboard", "planned": "Planned"}
    arrow = " → "
    items = "".join(
        f'<div class="phase" data-step="{i}"><div class="n">Phase {p["n"]}'
        f'<span class="st">{labels[p["status"]]}</span></div>'
        f'<h4>{esc(p["title"])}</h4><p>{esc(p["body"])}</p>'
        f'<div class="out">{esc(p["notebook"])}{arrow if p["notebook"] else ""}{esc(p["out"])}</div></div>'
        for i, p in enumerate(PHASES))
    ui.show('<div class="section">' + ui.section_head(["Five phases"], "Each notebook reads what the previous one wrote "
            "to the shared Google Drive folder.") + f'<div class="phases" data-steps>{items}</div></div>')


def _pipeline() -> None:
    ex = PIPELINE_EXAMPLE
    stages = [
        ("Raw review", "The text as the reviewer wrote it.", f'<div class="code-out">{esc(ex["input"])}</div>'),
        ("SQLTransformer", "Lower-case, curly quotes fixed, URLs removed, “didn’t” expanded to “did not”, "
         "everything that is not a–z becomes a space.", f'<div class="code-out">{esc(ex["clean_text"])}</div>'),
        ("Tokenizer + stop words", f"Split on spaces, then remove stop words while keeping {len(PREPROCESSING['kept_words'])} "
         f"words that carry sentiment, such as not, no and very. On the 5% sample this removed "
         f"{pct(PREPROCESSING['share_removed'])} of all tokens.",
         '<div class="tokens">' + "".join(f'<span class="tok">{esc(t)}</span>' for t in ex["filtered"]) + "</div>"),
        ("NGram(2)", "Adjacent words become pairs, so the model can learn that “not good” is negative.",
         '<div class="tokens">' + "".join(f'<span class="tok pair">{esc(t)}</span>' for t in ex["bigrams"]) + "</div>"),
        ("TF-IDF", f"CountVectorizer keeps the {num(TRAINING['vocab_words'])} most useful words and "
         f"{num(TRAINING['vocab_pairs'])} word pairs (each in at least {TRAINING['min_df']} reviews), then IDF "
         f"weights rare, telling terms higher: {num(TRAINING['features'])} features in total.",
         f'<div class="code-out">A 42-word review becomes 49 non-zero values out of {num(TRAINING["features"])}.</div>'),
        ("Logistic Regression", "A weighted linear model over those features. Its coefficients explain each decision "
         "word by word, and it returns a probability the dashboard shows as P(positive).",
         '<div class="tokens"><span class="tok pair">not good → negative</span>'
         '<span class="tok pair">not disappointed → positive</span></div>'),
    ]
    nav = "".join(
        f'<button type="button" data-tab="{i}" data-hl-item role="tab" aria-selected="{str(i == 0).lower()}"'
        f'{" data-hl-default" if i == 0 else ""}><span>{i + 1:02d}</span>{esc(name)}</button>'
        for i, (name, _, _) in enumerate(stages))
    panels = "".join(
        f'<div class="panel{" on" if i == 0 else ""}" data-panel="{i}" role="tabpanel">'
        f'<div class="stage-name">Step {i + 1} of {len(stages)}</div><h4>{esc(name)}</h4><p>{esc(desc)}</p>{out}</div>'
        for i, (name, desc, out) in enumerate(stages))
    ui.show('<div class="section">' + ui.section_head(
        ["One sentence through", "the Spark pipeline"],
        "The real test sentence from 02_spark_processing.ipynb, stage by stage. Select a step.")
        + f'<div class="stepper card" data-tabs><div class="stepper-nav" role="tablist" data-hl="row">{nav}</div>'
          f'<div class="stepper-panels">{panels}</div></div>'
        + ui.source_note(text="· 02_spark_processing.ipynb, 03_modeling.ipynb") + "</div>")


def _why_spark() -> None:
    d = DATASET
    cards = [
        ("Volume", f"About {num(d['raw_reviews'])} reviews and {d['review_json_gb']:.0f} GB of raw text, too large for one "
                   "pandas process; tokenising multiplies it by hundreds of tokens per review."),
        ("Variety", f"Unstructured review text joined with structured business data: {num(d['businesses'])} businesses, "
                    f"cities, states and {num(d['categories'])} categories."),
        ("One engine", "DataFrames, Spark SQL, joins and window functions, and Spark ML pipelines in one place. "
                       "The same code would run on a real cluster without changes."),
    ]
    html = "".join(f'<div class="why-row reveal" style="--d:{i * 90}ms"><div class="why-k">{t}</div>'
                   f'<p>{b}</p></div>' for i, (t, b) in enumerate(cards))
    chips = "".join(f'<span class="chipk" title="{esc(desc)}">{esc(name)}<small>{esc(desc)}</small></span>'
                    for name, desc in SPARK_FEATURES)
    ui.show('<div class="section">' + ui.section_head(["Why Apache Spark"], f"Every number in this dashboard was computed "
            f"by Spark {SPARK_VERSION} on Google Colab.") + f'<div class="why">{html}</div>'
            + f'<div class="section-head" style="margin:48px 0 14px"><div class="h3">Spark features used</div></div>'
            + f'<div class="chips reveal">{chips}</div></div>')


def _quality() -> None:
    rows = "".join(f'<div class="fact"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in QUALITY)
    ui.show('<div class="section">' + ui.section_head(["Data quality checks"], "Run on all 6.3M reviews and 150,346 "
            "businesses before any analysis.") + f'<div class="facts reveal">{rows}</div>'
            + ui.source_note(text="· 02_spark_processing.ipynb, Section 1") + "</div>")


def _faq() -> None:
    items = [(q, a) for q, a in FAQ] + [(f"Limitation: {name}", text) for name, text in LIMITATIONS]
    html = "".join(f'<details><summary><span>{esc(q)}</span><i aria-hidden="true"></i></summary>'
                   f'<div class="a">{esc(a)}</div></details>' for q, a in items)
    ui.show('<div class="section">' + ui.section_head(["Questions and limitations"],
            "Answers from the team’s discussion notes in 03_modeling.ipynb.") + f'<div class="faq reveal">{html}</div></div>')


def _status() -> None:
    rows = []
    for name, table in data.sources().items():
        if table.source == "live":
            badge = '<span class="st-ok">Live</span>'
        elif table.source == "recorded":
            badge = '<span class="st-rec">Recorded</span>'
        else:
            badge = '<span class="st-miss">Missing</span>'
        rows.append(f"<tr><td>dashboard_data/{esc(name)}</td><td>{badge}</td><td>{esc(table.detail)}</td></tr>")
    for name, table in data.sources_v2().items():
        badge = '<span class="st-ok">Live</span>' if table.ok else '<span class="st-miss">Missing</span>'
        used = data.V2_USED_BY[name]
        detail = f"{table.detail} · {used}" if table.ok else f"{table.detail}; the {used.lower()} is left out"
        rows.append(f"<tr><td>dashboard_data/v2/{esc(name)}</td><td>{badge}</td><td>{esc(detail)}</td></tr>")
    s, l_ = spark_model.status(), llm.status()
    rows.append(f'<tr><td>Spark model</td><td><span class="{"st-ok" if s.ready else "st-miss"}">{"Ready" if s.ready else "Unavailable"}</span></td>'
                f"<td>{esc(s.detail if s.ready else s.title + '. ' + s.fix)}</td></tr>")
    rows.append(f'<tr><td>Groq LLM</td><td><span class="{"st-ok" if l_.ready else "st-miss"}">{"Ready" if l_.ready else "Unavailable"}</span></td>'
                f"<td>{esc(l_.detail if l_.ready else l_.title + '. ' + l_.fix)}</td></tr>")
    reviews = examples.reviews_summary()
    if reviews:
        random_source = reviews
    elif data.load_v2("example_reviews").ok:
        random_source = "Not needed: Random review uses the local 500-review sample (example_reviews)"
    else:
        random_source = "Random review uses the Phase 3 demo sentences"
    rows.append(f'<tr><td>reviews_clean.parquet</td><td><span class="{"st-ok" if reviews else "st-miss"}">{"Found" if reviews else "Not found"}</span></td>'
                f"<td>{esc(random_source)}</td></tr>")
    ui.show('<div class="section">' + ui.section_head(["What this installation can see"],
            "Where every page gets its data on this machine. Live tables are the Spark exports that ship in "
            "dashboard/assets (or the shared yelp_project folder, if YELP_PROJECT_DIR points to it). Recorded "
            "results are values copied from the printed notebook outputs, used only where no export is available.")
            + f'<div class="card"><table class="status"><tbody>{"".join(rows)}</tbody></table></div></div>')


# ---------------------------------------------------------------- trained model vs LLM (05_llm_comparison.ipynb)

# Measured in 05_llm_comparison.ipynb on the SAME 200 reviews of the Phase 3 test set; one fixed LLM
# (openai/gpt-oss-20b, short prompt) for the whole evaluation, no fallback switching.
LLM_COMPARISON = [
    ("Accuracy (200 test reviews)", "<b>96.5%</b>", "<b>99.5%</b>"),
    ("Negative recall (200 test reviews)", "0.9455", "0.9818"),
    ("Accuracy on the full test set", "96.85% (weighted F1 0.9687, 252,326 reviews)", "not measured (too slow and costly)"),
    ("Time per review", "≈ 10–20 ms in a batch (laptop)", "≈ 477 ms (one API call)"),
    ("All 6.3M reviews", "≈ 23 hours sequential on one laptop", "≈ 35 days sequential"),
    ("Cost for 6.3M reviews", "Free (own hardware)", "≈ $337 on a paid plan; ≈ 40 years within the free plan’s token limit"),
    ("Languages", "English only", "Any language; Franco-Arabic: <b>10 / 10</b> handmade reviews correct (gpt-oss-120b)"),
    ("Where it runs", "Locally or on a Spark cluster, no internet", "Cloud API: needs internet and an API key"),
    ("Privacy", "Reviews never leave our machine", "Review text is sent to an external provider"),
    ("Explainability", "Exact word contributions (coefficient × TF-IDF)", "A generated one-sentence reason"),
]


def _model_vs_llm() -> None:
    rows = "".join(f"<tr><td>{k}</td><td>{a}</td><td>{b}</td></tr>" for k, a, b in LLM_COMPARISON)
    caveat = ("<b>Honest caveats.</b> 200 reviews is a small sample: the margin of error is about ±2 percentage "
              "points (95% confidence), so the gap is real but its exact size is uncertain. The LLM may also have "
              "seen public Yelp reviews during its pre-training (possible data contamination), which would flatter "
              "its score. At Big Data scale the Spark model is the right tool; the LLM is valuable for other "
              "languages and for single difficult reviews.")
    ui.show('<div class="section">' + ui.section_head(
        ["Trained model", "vs LLM"],
        "Measured in 05_llm_comparison.ipynb on the same 200 reviews from the Phase 3 test set, with one fixed "
        "LLM (openai/gpt-oss-20b, short prompt) for the whole evaluation.")
        + '<div class="card"><table class="vs"><thead><tr><th></th><th>Our Spark model (Logistic Regression)</th>'
          f'<th>LLM via Groq</th></tr></thead><tbody>{rows}</tbody></table>'
        + f'<p class="small caveat">{caveat}</p></div>'
        + ui.source_note(text="· 05_llm_comparison.ipynb") + "</div>")


def _fallback() -> None:
    chain = " → ".join(llm.models())
    text = (f"The free Groq plan limits the tokens each model may use per minute and per day. The Try It page "
            f"therefore tries the models in order ({esc(chain)}) and moves to the next one only when a model is "
            "rate-limited (HTTP 429), has a server error (5xx), times out, or returns invalid JSON. A rate-limited "
            "model is skipped until Groq says its limit resets. A wrong API key (401/403) is not retried with other "
            "models, because it would fail everywhere. Answers for the same text are cached for one hour, so clicking "
            "an example again costs no tokens, and every answer card shows which model answered.")
    ui.show('<div class="section">' + ui.section_head(["LLM fallback"]) + f'<p class="small" style="max-width:80ch">{text}</p></div>')


def _team() -> None:
    rows = "".join(f"<tr><td>{i}</td><td>[Name]</td><td>[Student ID]</td></tr>" for i in range(1, 6))
    ui.show('<div class="section">' + ui.section_head(["Team"])
            + '<div class="card" style="max-width:560px"><table class="vs"><thead><tr><th>#</th><th>Name</th>'
              f'<th>Student ID</th></tr></thead><tbody>{rows}</tbody></table></div></div>')
