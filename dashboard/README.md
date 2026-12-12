# Phase 4: Yelp Sentiment Analytics dashboard

The Streamlit dashboard for **Sentiment Analysis of Yelp Reviews at Scale** ("The Meridian" design: dark, wine accent, Geist font).

| Page | What it shows |
|---|---|
| **Overview** | The data story (74.4% split, stars → labels, yearly timeline, review length, state map), then an **explorer with filters** (years, states, category). The explorer shows KPIs, reviews per year with positive share, positive share by state with a minimum-reviews threshold, top cities, category comparison and star distribution. |
| **Model Results** | Comparison table, metrics side by side, confusion matrix per model, strongest words, key findings, cross-validation, error cases, demo sentences |
| **Try It Yourself** | Three modes: **Spark Model** (any language: translated to English by the Groq LLM first), **LLM – Multilingual** (Groq, fallback chain) and **Compare Both** |
| **About** | Phases, one sentence through the Spark pipeline, why Spark, data quality, FAQ, trained model vs LLM, LLM fallback, team, what this installation can see |

**Big Data rule.** Every number comes from Spark:
- `04_dashboard_data.ipynb` aggregated all 6.3M reviews on Colab;
- `03_modeling.ipynb` trained and evaluated the model.

The app only reads and adds up the small exported tables in `assets/`.

## Files

```
run_dashboard.py           # start the app (uses .venv if present, else the current Python)
packages.txt               # Java 21 for Spark on Streamlit Community Cloud (openjdk-21-jre-headless)
.streamlit/
├── config.toml            # theme, fonts, static serving
├── secrets.toml.example   # copy to secrets.toml (git-ignored) and add GROQ_API_KEY
dashboard/
├── app.py                 # page set-up, top bar, navigation (st.navigation)
├── views/                 # one module per page: overview, model_results, try_it, about
├── engines/
│   ├── spark_model.py     # Spark PipelineModel: load, predict, word contributions; picks the engine
│   ├── exported_model.py  # pure-Python copy of the model's inference (used only if Spark cannot start)
│   ├── llm.py             # Groq client: prompt (incl. Franco-Arabic), strict JSON, fallback chain
│   ├── translator.py      # any language -> English for the Spark model (same Groq client and chain)
│   └── windows_fs/        # tiny Hadoop file system so Spark reads local files on Windows without hadoop.dll
├── core/                  # config (paths, settings), data loading, facts, examples, language hints, formats
├── ui/                    # HTML components and motion.js
├── static/                # theme.css and self-hosted fonts
├── assets/                # Spark exports that ship with the app (3.3 MB)
│   ├── data/              # 10 aggregated tables (+ 2 local-only tables with raw review text, git-ignored)
│   ├── sentiment_model/   # the end-to-end Spark PipelineModel (03_modeling.ipynb)
│   └── model_weights.json # its exported weights (scripts/export_model_weights.py)
├── tests/                 # pytest suite + ui_check.py (Playwright screenshots)
├── requirements.txt       # streamlit, pyspark==4.0.5, langdetect
└── requirements-dev.txt   # + pytest, playwright, jupyter
scripts/
├── export_model_weights.py   # Spark model -> assets/model_weights.json
├── make_parity_fixture.py    # Spark answers for the everywhere-parity test
├── setup_env.py / check_setup.py
```

## The two engines of the Spark mode

| Engine (shown on every answer card) | When | How |
|---|---|---|
| **Spark PipelineModel** | normal case: PySpark, Java 17/21 and the model are available | `PipelineModel.load(...)`, `transform()` on a one-row DataFrame, exactly like `predict_sentiment()` in `03_modeling.ipynb` |
| **Spark-trained model (exported weights, Spark unavailable on this server)** | only if Spark/Java cannot start (e.g. a small cloud server) | the same model's cleaning rules, stop words, vocabularies, IDF and coefficients, applied in pure Python |

`tests/test_parity.py` checks that both engines give the **same label** for every text and probabilities within **1e-6**. It runs on the 200 held-out test reviews plus 16 edge cases, and the measured maximum difference is 3e-16. All data processing and training were done with Spark; only the cloud inference may use the exported weights.

## LLM fallback

The LLM modes try `openai/gpt-oss-120b` → `openai/gpt-oss-20b` → `qwen/qwen3.8-27b` in order.
- **When the chain moves on:** only when a model is **rate-limited (429)**, has a **server error (5xx)**, **times out** or returns **invalid JSON**. The JSON is checked field by field: sentiment Positive/Negative, confidence 0–100, all keys present.
- **Rate limits are remembered:** a rate-limited model is skipped until its `retry-after` / `x-ratelimit-reset-*` time.
- **No fallback on a wrong key:** a 401/403, or no internet at all, shows a clear error instead, because another model would fail the same way.
- **Output format:** gpt-oss models use strict JSON-schema output; Qwen uses JSON-object mode with the schema in the prompt.
- **Caching:** the same text is served from a 1-hour cache, so re-clicking an example costs no tokens.
- **What you see:** the card shows *Answered by <model>*, and a grey "(fallback — primary model was rate-limited)" note when a fallback answered. If all models are busy, it says when to retry, and the Spark model keeps working.

## Multilingual input

In the **Spark Model** mode a review can be written in any language: **Groq LLM translates it to English → the Spark model predicts on the English text.**

- **Review language** selector: Auto-detect (default), English, Arabic, Egyptian Arabic, Franco-Arabic (Arabizi), French, Spanish, German, Italian, Turkish, Chinese, Japanese, Korean, Hindi, Russian. Choose Franco-Arabic explicitly: auto-detect cannot recognise Arabic written in Latin letters, and the chosen language is passed to the model in the prompt.
- **Translation** (`engines/translator.py`): faithful and literal, temperature 0, no summarising or softening; it keeps negations, intensifiers, sarcasm and the meaning of emojis. The answer must be strict JSON `{"detected_language", "translation"}`; an invalid answer is retried once, then the attempt fails gracefully.
- **No translation for English:** when *English* is selected, or Auto-detect is confident (langdetect ≥ 0.80 English and not Franco-Arabic, `core/language_hints.py`).
- **Shared client:** the same Groq model fallback chain, rate-limit memory and "no fallback on 401/403" rule as the LLM mode (`llm.build_body`, `llm.run_chain`). Successful translations are cached for 1 hour.
- **What you see:** the language (*auto-detected* or *selected*) on the card, and an expander **English translation (what the model saw)**.
- **Fallback:** without Groq (no key, all models rate-limited, network error) the Spark model classifies the **original text**, and a warning says that translation was unavailable.

![Egyptian Arabic review, translated, then classified by the Spark model](../docs/screenshots/30_multilingual_egyptian_arabic.png)

## Setup (Windows, as on our laptop)

1. **Java 17** (once): `winget install Microsoft.OpenJDK.17`, then set `JAVA_HOME` (e.g. `C:\Program Files\Microsoft\jdk-17.0.21.102-hotspot`). It must be a full JDK, because the Windows file-system adapter is compiled once with `javac`. Spark 4.0 supports Java 17 and 21: the local machine uses 17, and Streamlit Cloud uses 21 (see `DEPLOYMENT.md`).
2. **Python environment** (once). PySpark 4.0.5 does not support Python 3.14, so use Python 3.11. If `pip.exe` is blocked by a policy, use `python -m pip`.
   ```powershell
   conda create -n yelp-dash python=3.11 -y
   conda activate yelp-dash
   python -m pip install -r dashboard/requirements.txt
   ```
   (Alternative without conda: `python scripts/setup_env.py` creates `.venv` and downloads a JDK into `.tools/`.)
3. **Groq key** for the LLM modes: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set `GROQ_API_KEY`. That file is git-ignored; never commit it.
4. **Run** from the repository root:
   ```powershell
   conda activate yelp-dash
   $env:JAVA_HOME = "C:\Program Files\Microsoft\jdk-17.0.21.102-hotspot"   # only if not set permanently
   streamlit run dashboard/app.py          # or: python run_dashboard.py
   ```
   Then open <http://localhost:8501>.

## Checks

```powershell
python -m pip install -r dashboard/requirements-dev.txt
python -m pytest dashboard/tests -v                 # 95 tests: data, language hints, Spark, parity, LLM (+ mocked fallback), translator (mocked)
python -m playwright install chromium               # once
python dashboard/tests/ui_check.py                  # every page and chip, 1440 px + 768 px, screenshots in docs/screenshots/_scratch/
```

How the tests behave on other machines:
- **Without Spark/Java:** the Spark tests and the 200-review parity test skip with the reason. The stored-answers parity test still runs.
- **Without a key or internet:** the live LLM tests skip. The fallback-chain tests always run, because they use fake HTTP answers.

## Windows troubleshooting (what we hit, and the fix)

| Symptom | Cause | Fix |
|---|---|---|
| `pip.exe` "blocked by an Application Control policy" | Windows policy blocks some launchers | `python -m pip …` |
| Cloud build: `Package openjdk-17-jre-headless has no installation candidate` | Streamlit Cloud runs Debian trixie, which only packages Java 21 | Use `openjdk-21-jre-headless` in `packages.txt` |
| `ImportError: DLL load failed … blocked by an Application Control policy` (pandas), now and then | Smart App Control could not check an unsigned file in time | Run the command again; it is intermittent |
| PySpark does not start on Python 3.14 | Too new for PySpark 4.0.5 | conda env `yelp-dash` with Python 3.11 |
| "Could not build the Windows file-system adapter … Invalid filename …\??? ??????\…" | `javac` cannot read paths with Arabic letters | Fixed: the adapter is compiled in `C:\spark_tmp` (change with `SPARK_ASCII_DIR`) |
| `UnsatisfiedLinkError … NativeIO$Windows.access0` | Hadoop's native Windows library is missing | Not needed: the small adapter in `engines/windows_fs/` replaces it |
| Model path with spaces / Arabic letters / OneDrive | Hadoop on Windows can fail on such paths | Spark temp files go to `C:\spark_tmp`; if loading fails, the model is copied there and loaded from the copy |
| `PermissionError` deleting `C:\spark_tmp\sentiment_model` | Spark's `.crc` files can be read-only | The read-only flag is cleared before deleting |
| Notebook: `No module named 'pyspark'` | The default Jupyter kernel uses another Python | `python -m ipykernel install --sys-prefix --name yelp-dash`, then select the "yelp-dash" kernel |

## Demo checklist (for the discussion)

1. **Overview:**
   - scroll the story (74.4% ring, stars → labels, timeline: the COVID dip in 2020);
   - in the explorer, set **2015–2022**, add **PA, FL, LA**, then pick **Fast Food**: every number and ranking follows;
   - raise **Minimum reviews per state** to show the caption that explains hidden states.
2. **Model Results:**
   - start with the baseline (74.4% accuracy, 0 negatives found) against Logistic Regression (F1 0.9687);
   - switch the confusion matrix between models;
   - in the word chart, point at *not disappointed* (positive) vs *not good* (negative).
3. **Try It:**
   - **Spark** with *Not good* and *Sarcasm*: show the words that influenced the decision;
   - **Spark** with *العربية* or *中文* (Auto-detect), and *Franco* with the language set to **Franco-Arabic (Arabizi)**: the review is translated, open *English translation (what the model saw)*;
   - **LLM** with *中文*, *العربية*, *Franco*: detected language, translation, *Answered by*;
   - **Compare Both** with *Franco*: Spark reads the LLM's translation, and the Agree / Disagree banner appears.
4. **About:** trained model vs LLM (96.5% vs 99.5% on 200 reviews, ≈ 23 h vs ≈ 35 days for 6.3M), with the honest caveats.
