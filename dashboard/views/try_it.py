"""Try It Yourself: classify a review with the Spark model, the multilingual LLM, or both."""

from __future__ import annotations

import re
import time

import streamlit as st

from core import examples
from core.fmt import esc, num
from core.language_hints import spark_input_warning
from engines import llm, spark_model, translator
from ui import components as ui

MODES = ["Spark Model (English)", "LLM – Multilingual", "Compare Both"]
SPARK, LLM, BOTH = MODES

# The Phase 2 cleaner (02_spark_processing.ipynb, Section 6: CLEANING_STEPS), shown so
# people can see exactly what the Spark model receives. Display only.
_CLEANING = [
    (r"[‘’ʼ]", "'"),
    (r"https?://\S+|www\.\S+", " "),
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "can not"),
    (r"n't\b", " not"),
    (r"[^a-z]", " "),
    (r" +", " "),
]


def phase2_clean(text: str) -> str:
    out = (text or "").lower()
    for pattern, replacement in _CLEANING:
        out = re.sub(pattern, replacement, out)
    return out.strip()


def _script(text: str) -> tuple[str, bool]:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "", False
    arabic = sum(1 for c in letters if "؀" <= c <= "ۿ" or "ݐ" <= c <= "ݿ")
    cjk = sum(1 for c in letters if "一" <= c <= "鿿" or "぀" <= c <= "ヿ")
    if arabic / len(letters) > 0.5:
        return "Arabic script", True
    if cjk / len(letters) > 0.5:
        return "Chinese characters", False
    return "Latin script", False


# ---------------------------------------------------------------- state helpers

def _set_example(text: str, provenance: str) -> None:
    st.session_state.review = text
    st.session_state.provenance = provenance


def _set_random() -> None:
    text, provenance = examples.random_review()
    _set_example(text, provenance)


def _clear_provenance() -> None:
    st.session_state.provenance = ""


def _remember_language() -> None:
    """Keep the chosen review language when the selector is hidden (other mode or other page)."""
    st.session_state.review_lang_saved = st.session_state.review_lang


def _remember_mode() -> None:
    """Keep the chosen mode when the user visits another page (Streamlit forgets the state of
    widgets that are not drawn) and when the selected option is clicked again (which unselects it)."""
    if st.session_state.mode is None:
        st.session_state.mode = st.session_state.mode_saved
    else:
        st.session_state.mode_saved = st.session_state.mode


class _NotCached(Exception):
    """Raised inside the cached function so FAILED answers are not cached (st.cache_data skips exceptions)."""
    def __init__(self, outcome):
        super().__init__("not cached")
        self.outcome = outcome


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_llm(text: str):
    """The same review text within one hour gets the stored answer, so re-clicking an example spends
    no tokens. Only successful answers are kept; a failure (e.g. a rate limit) is tried again next time."""
    try:
        return ("ok", llm.classify(text))
    except llm.LLMUnavailable as exc:
        raise _NotCached(("unavailable", exc.status)) from exc
    except llm.LLMFailed as exc:
        raise _NotCached(("failed", exc)) from exc


# ---------------------------------------------------------------- page

def render() -> None:
    st.session_state.setdefault("review", "")
    st.session_state.setdefault("provenance", "")

    ui.show(ui.opener("Live classification with Spark MLlib and a Groq LLM", ["Read a review", "the way the model does"],
                      "Type a review in any language, or pick an example. The Spark model, trained on 6.3M "
                      "English Yelp reviews, reads it after the Groq LLM translates it to English; the LLM mode "
                      "classifies it directly. Each answer lands on the same line, from Negative to Positive.",
                      cls="try-open"))

    st.session_state.setdefault("mode_saved", SPARK)          # Spark is the default mode
    if st.session_state.get("mode") is None:
        st.session_state.mode = st.session_state.mode_saved
    with st.container(key="mode-wrap"):
        mode = st.segmented_control("Model", MODES, key="mode", on_change=_remember_mode,
                                    label_visibility="collapsed") or st.session_state.mode_saved

    spark_status, llm_status = spark_model.status(), llm.status()
    chips = []
    if mode in (SPARK, BOTH):
        chips.append(_engine_chip("Spark model", spark_status))
    if mode in (LLM, BOTH):
        chips.append(_engine_chip("LLM", llm_status))
    ui.show(f'<div class="engine-row">{"".join(chips)}</div><p class="mode-desc">{_mode_description(mode)}</p>')

    if mode == SPARK:
        _language_select()
    _composer()

    results = st.container(key="results")
    if st.session_state.get("analyze_clicked"):
        st.session_state.analyze_clicked = False
        text = st.session_state.review.strip()
        if text:
            _run(results, mode, text)
            return
        with results:
            ui.show(ui.empty_state("There is no review to analyse yet",
                                   "Type a review in the box above or pick one of the examples, then press Analyze."))
            return
    last = st.session_state.get("last")
    if last and last["mode"] == mode:
        with results:
            if last["text"] != st.session_state.review.strip():
                ui.show('<p class="mode-desc" style="margin-top:22px">These results are for the previous text. '
                        'Press Analyze to update them.</p>')
            _show(last["mode"], last["text"], last.get("spark"), last.get("llm"), last.get("translated", False),
                  last.get("translation"))


def _engine_chip(name: str, status) -> str:
    cls = "ready" if status.ready else "off"
    return f'<span class="engine {cls}" title="{esc(status.detail)}"><i></i>{esc(name)}: {esc(status.title)}</span>'


def _mode_description(mode: str) -> str:
    chain = llm.models()
    if mode == SPARK:
        return ("Logistic Regression pipeline from Phase 3 (TF-IDF over 20,000 words and 20,000 word pairs), "
                "trained on English Yelp reviews and running on Apache Spark. Write in any language: the Groq LLM "
                "first translates the review to English, then the Spark model predicts on the English text. "
                "English reviews go straight to the model.")
    if mode == LLM:
        fallback = f", with {len(chain) - 1} fallback model{'s' if len(chain) > 2 else ''}" if len(chain) > 1 else ""
        return (f"Large language model via the Groq API ({esc(chain[0])}{fallback}). Any language, including "
                "Franco-Arabic. Needs internet and an API key; about 1 s per review.")
    return ("Runs the LLM first. Then the Spark model reads the original text if it is English, or the LLM’s "
            "English translation if it is not, and the page shows whether the two agree.")


def _language_select() -> None:
    st.session_state.setdefault("review_lang_saved", translator.AUTO)
    if st.session_state.get("review_lang") not in translator.LANGUAGES:
        st.session_state.review_lang = st.session_state.review_lang_saved
    with st.container(key="lang-wrap"):
        st.selectbox("Review language", translator.LANGUAGES, key="review_lang", on_change=_remember_language,
                     help="Auto-detect works for most languages. Choose Franco-Arabic (Arabizi) for Arabic written "
                          "in Latin letters: a language detector cannot recognise it.")


def _composer() -> None:
    with st.container(key="composer"):
        st.text_area("Review text", key="review", height=140, max_chars=5000, label_visibility="collapsed",
                     placeholder="Type or paste a review in any language…", on_change=_clear_provenance)
        text = st.session_state.review
        meta = []
        if text.strip():
            words = len(text.split())
            script, rtl = _script(text)
            script_name, _ = _script(text)
            if script_name == "Chinese characters":  # no spaces between words: a word count would mislead
                meta.append(f"{num(len(text))} characters")
            else:
                meta.append(f"{num(words)} word{'s' if words != 1 else ''} · {num(len(text))} characters")
            if script:
                meta.append(script + (" · right-to-left" if rtl else ""))
        if st.session_state.provenance:
            meta.append(f'<span class="prov">{esc(st.session_state.provenance)}</span>')
        with st.container(key="examples", horizontal=True):
            ui.show('<span class="ex-label">Edge cases</span>')
            for key, label, group, text_ in examples.EXAMPLES[:3]:
                st.button(label, key=f"ex-{key}", type="tertiary", on_click=_set_example,
                          args=(text_, f"Example · {label}"))
            ui.show('<span class="ex-sep"></span><span class="ex-label">Languages</span>')
            for key, label, group, text_ in examples.EXAMPLES[3:]:
                st.button(label, key=f"ex-{key}", type="tertiary", on_click=_set_example,
                          args=(text_, f"Example · {label}"))
            ui.show('<span class="ex-sep"></span>')
            st.button("Random review", key="ex-random", type="tertiary", icon=":material/shuffle:", on_click=_set_random)
        with st.container(key="composer-foot", horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center"):
            ui.show(f'<div class="composer-meta">{" ".join(f"<span>{m}</span>" for m in meta) or "<span>Up to 5,000 characters</span>"}</div>')
            if st.button("Analyze", key="analyze", type="primary"):
                st.session_state.analyze_clicked = True  # handled below the composer in this same run


# ---------------------------------------------------------------- running

def _skeleton(title: str, note: str) -> str:
    return (f'<div class="skel"><div class="r-engine">{esc(title)}</div>'
            '<div class="sk" style="height:34px;width:46%;margin-top:10px"></div>'
            '<div class="sk" style="height:4px;margin-top:22px"></div>'
            '<div class="sk" style="height:14px;width:92%;margin-top:22px"></div>'
            '<div class="sk" style="height:14px;width:76%;margin-top:10px"></div>'
            f'<div class="note">{esc(note)}</div></div>')


def _run_spark(text: str):
    try:
        return ("ok", spark_model.predict(text))
    except spark_model.SparkUnavailable as exc:
        return ("unavailable", exc.status)


def _run_llm(text: str):
    started = time.perf_counter()
    try:
        outcome = _cached_llm(text)
    except _NotCached as exc:
        return exc.outcome
    if time.perf_counter() - started < 0.05:          # answered instantly: it came from the 1-hour cache
        st.session_state.llm_cached = True
    else:
        st.session_state.llm_cached = False
    return outcome


def _spark_input(text: str, llm_out) -> tuple[str, bool]:
    """Compare mode: the text the Spark model reads, and whether it is the LLM's translation.
    Spark only knows English, so a non-English review is read through the LLM's English translation."""
    if llm_out and llm_out[0] == "ok" and not llm_out[1].is_english and llm_out[1].translation:
        return llm_out[1].translation, True
    return text, False


def _run(results, mode: str, text: str) -> None:
    spark_out = llm_out = translation = None
    translated = False
    spark_text = text          # what the Spark model reads (the translation in Compare mode, if any)
    with results:
        ui.show('<div class="result-stage"><div class="beam" aria-hidden="true"></div></div>')
        if mode == BOTH:
            agree_slot = st.empty()
            left, right = st.columns(2, gap="small")
            spark_slot, llm_slot = left.empty(), right.empty()
            spark_slot.html(_skeleton("Spark model", "Waiting for the LLM (it runs first)…"), unsafe_allow_javascript=True)
            llm_slot.html(_skeleton("LLM · Multilingual", "Asking the Groq API…"), unsafe_allow_javascript=True)
            llm_out = _run_llm(text)                                     # 1) the LLM first
            llm_slot.html(_llm_card(text, llm_out, fresh=True), unsafe_allow_javascript=True)
            spark_text, translated = _spark_input(text, llm_out)         # 2) Spark on the English text
            spark_slot.html(_skeleton("Spark model", _spark_note()), unsafe_allow_javascript=True)
            spark_out = _run_spark(spark_text)
            spark_slot.html(_spark_card(spark_text, spark_out, fresh=True, translated=translated),
                            unsafe_allow_javascript=True)
            agree_slot.html(_agreement(spark_text, spark_out, llm_out, translated=translated),
                            unsafe_allow_javascript=True)
        else:
            slot = st.empty()
            if mode == SPARK:
                source_lang = st.session_state.get("review_lang") or st.session_state.get("review_lang_saved", translator.AUTO)
                if translator.needs_translation(text, source_lang):
                    slot.html(_skeleton("Spark model", "Translating the review to English with the Groq LLM…"),
                              unsafe_allow_javascript=True)
                translation = translator.translate_to_english(text, source_lang)
                spark_text = translation.text
                slot.html(_skeleton("Spark model", _spark_note()), unsafe_allow_javascript=True)
                spark_out = _run_spark(spark_text)
                slot.html(_spark_card(spark_text, spark_out, fresh=True, translation=translation),
                          unsafe_allow_javascript=True)
                _translation_expander(translation)
            else:
                slot.html(_skeleton("LLM · Multilingual", "Asking the Groq API…"), unsafe_allow_javascript=True)
                llm_out = _run_llm(text)
                slot.html(_llm_card(text, llm_out, fresh=True), unsafe_allow_javascript=True)
        popup = _result_popup(mode, spark_text, spark_out, llm_out, translation)
        if popup:
            ui.show(popup)
    if spark_out and spark_out[0] == "ok":
        st.session_state.spark_warm = True
    st.session_state.last = {"mode": mode, "text": text, "spark": spark_out, "llm": llm_out, "at": time.time(),
                             "translated": translated, "translation": translation}


# ---------------------------------------------------------------- result pop-up

def _result_popup(mode: str, text: str, spark_out, llm_out, translation=None) -> str | None:
    """A short floating verdict shown once after a successful analysis (motion.js places it
    on top of the page for 2 seconds). Rendered only from _run, never for errors, loading
    or re-renders of an earlier result."""
    items = []  # (engine, label, confidence 0..1, caution)
    if spark_out and spark_out[0] == "ok":
        r = spark_out[1]
        confidence = r.p_positive if r.label == "Positive" else 1 - r.p_positive
        if translation is not None:          # Spark mode: the review was translated first (or could not be)
            caution = "Translation unavailable: the model read the original text" \
                if translation.status == "unavailable" else ""
        else:
            hint = spark_input_warning(text, r.kept_letters)
            caution = "Read with caution: this review is not in English" if hint else ""
        items.append(("Spark model", r.label, confidence, caution))
    if llm_out and llm_out[0] == "ok":
        r = llm_out[1]
        items.append(("LLM · Multilingual", r.label, r.confidence, ""))
    if not items:
        return None

    def side(engine, label, confidence, caution):
        pct_value = round(confidence * 100)
        cls = "pos" if label == "Positive" else "neg"
        note = f'<div class="pop-note">{esc(caution)}</div>' if caution else ""
        return (f'<div class="pop-side {cls}"><div class="pop-k">{esc(engine)}</div>'
                f'<div class="pop-verdict"><span class="vd"></span>'
                f'{ui.reveal([label], tag="span", cls="pop-word", now=True, delay_ms=160)}</div>'
                f'<div class="pop-conf">{ui.count(pct_value, 0, start=round(pct_value / 2), suffix="%", dur=900)}'
                f'<span>confidence</span></div>'
                f'<div class="pop-bar"><i style="--w:{pct_value}%"></i></div>{note}</div>')

    summary = "; ".join(f"{e}: {lab}, {round(c * 100)}% confidence" for e, lab, c, _ in items)
    if len(items) == 1:
        engine, label, confidence, caution = items[0]
        tone = "pos" if label == "Positive" else "neg"
        body = side(engine, label, confidence, caution)
        head = ""
    else:
        tone = "duo"
        spark_label, llm_label = items[0][1], items[1][1]
        if items[0][3]:
            head = "Only the LLM could read this review reliably"
        elif spark_label == llm_label:
            head = "Both models agree"
        else:
            head = "The models disagree"
        body = "".join(side(*item) for item in items)
        summary = f"{head}. {summary}"
    head_html = f'<div class="pop-head">{esc(head)}</div>' if head else ""
    run_id = time.time_ns()
    return (f'<div class="pop-src" data-pop="{run_id}">'
            f'<div class="pop {tone}" title="Click or press Esc to close">'
            f'<span class="sr-only">Analysis complete. {esc(summary)}.</span>'
            f'<div class="pop-inner" aria-hidden="true"><div class="pop-beam"></div>{head_html}'
            f'<div class="pop-body">{body}</div></div></div></div>')


def _spark_note() -> str:
    if st.session_state.get("spark_warm"):
        return "Running the Spark pipeline…"
    return "Starting Spark and loading the model. The first run takes longer."


def _show(mode, text, spark_out, llm_out, translated: bool = False, translation=None) -> None:
    ui.show('<div class="result-stage"><div class="beam" aria-hidden="true"></div></div>')
    if mode == BOTH:
        spark_text, translated = _spark_input(text, llm_out) if translated else (text, False)
        ui.show(_agreement(spark_text, spark_out, llm_out, settled=True, translated=translated))
        left, right = st.columns(2, gap="small")
        with left:
            ui.show(_spark_card(spark_text, spark_out, translated=translated))
        with right:
            ui.show(_llm_card(text, llm_out))
    elif mode == SPARK:
        spark_text = translation.text if translation else text
        ui.show(_spark_card(spark_text, spark_out, translation=translation))
        _translation_expander(translation)
    else:
        ui.show(_llm_card(text, llm_out))


# ---------------------------------------------------------------- cards

def _card_attrs(cls: str, fresh: bool) -> str:
    """Fresh cards (a new analysis) animate and scroll into view; cards shown again on a
    later rerun are settled, so they do not replay their entrance."""
    return f'class="{cls}" data-fresh' if fresh else f'class="{cls} settled"'

def _conf_ring(value: float, color: str, fresh: bool) -> str:
    """Ring behind the confidence number. Display only: it draws the value already shown."""
    return ui.ring([(max(0.0, min(1.0, float(value))), color)], size=112, stroke=3,
                   cls="ring conf-ring" + (" draw-in" if fresh else ""))


def _verdict(label: str, fresh: bool) -> str:
    color = "var(--pos)" if label == "Positive" else "var(--neg)"
    word = ui.reveal([label], tag="span", cls="", now=True, delay_ms=260) if fresh else esc(label)
    return f'<div class="verdict" style="--c:{color}"><span class="vd"></span>{word}</div>'


def _unavailable_card(title: str, status, extra: str = "", fresh: bool = False) -> str:
    fix = f'<p class="small" style="margin-top:10px">To fix: <code>{esc(status.fix)}</code></p>' if status.fix else ""
    return (f'<article {_card_attrs("result", fresh)}><div class="r-engine">{esc(title)}</div>'
            f'<div class="verdict" style="font-size:1.5rem;margin-top:10px">{esc(status.title)}</div>'
            f'<p class="small" style="margin-top:8px">{esc(status.detail)}</p>{fix}{extra}</article>')


def _cleaned_section(text: str) -> str:
    cleaned = phase2_clean(text)
    shown = esc(cleaned) if cleaned else '<span class="muted">(nothing left: every character was removed)</span>'
    return (f'<div class="r-sec"><h5>What the Spark model receives after the Phase 2 cleaner</h5>'
            f'<p class="orig">{shown}</p></div>')


def _contributions_section(contributions: dict) -> str:
    """Words that influenced the decision. Contribution = coefficient x TF-IDF value of the term in this
    text, exactly its share of the Logistic Regression score (> 0 towards Positive, < 0 towards Negative)."""
    items = list(contributions.get("positive", [])) + list(contributions.get("negative", []))
    if not items:
        return ('<div class="r-sec"><h5>Words that influenced the decision</h5>'
                '<p class="small">None of the words in this text are in the model’s 40,000-term vocabulary.</p></div>')
    strongest = max(abs(v) for _, v in items) or 1
    rows = "".join(
        f'<div class="contrib-row"><span class="t">{esc(term)}{"<em>pair</em>" if " " in term else ""}</span>'
        f'<span class="hbar"><i style="--w:{abs(v) / strongest * 100:.0f}%;--c:{"var(--pos)" if v > 0 else "var(--neg)"}"></i></span>'
        f'<span class="v">{v:+.2f}</span></div>'
        for term, v in items)
    return ('<div class="r-sec"><h5>Words that influenced the decision</h5>'
            f'<div class="contrib">{rows}</div>'
            '<p class="contrib-note">Contribution = coefficient × TF-IDF value of the term in this '
            'text: exactly its share of the Logistic Regression score. Teal pushes towards Positive, orange towards '
            'Negative.</p></div>')


def _translation_warning(translation) -> str:
    """Spark mode: the warning shown when the review could not be translated."""
    if translation is None or translation.status != "unavailable":
        return ""
    return (f'<div class="r-warn">{esc(translation.note)} The model was trained on English reviews, so if this '
            'review is not in English, read the answer with caution. Try again in a moment, or use the LLM '
            'mode.</div>')


def _translation_expander(translation) -> None:
    """Spark mode: the English text the model actually read."""
    if translation is None or not translation.translated:
        return
    source = "cached translation, no new API call" if translation.cached else \
        f"translated by {translation.model} in {translation.seconds:.2f} s"
    with st.expander("English translation (what the model saw)"):
        ui.show(f'<div class="xlat"><p>{esc(translation.text)}</p>'
                f'<p class="xlat-src">{esc(translation.language_label)} → English · {esc(source)}</p></div>')


def _spark_card(text: str, out, fresh: bool = False, translated: bool = False, translation=None) -> str:
    """translated: Compare mode, Spark read the LLM's translation. translation: Spark mode, the result of
    engines/translator.py (the review was translated to English first, or could not be)."""
    if out is None:
        return ""
    title = "Spark model · on the LLM's English translation" if translated else "Spark model · English"
    kind, value = out
    if kind != "ok":
        return _unavailable_card(title, value, _cleaned_section(text), fresh)
    r = value
    pos = r.label == "Positive"
    color = "var(--pos)" if pos else "var(--neg)"
    if translation is not None:
        warn = _translation_warning(translation)    # the old "English only" warning does not apply here
    else:
        hint = spark_input_warning(text, r.kept_letters)
        warn = f'<div class="r-warn">{esc(hint[1])}</div>' if hint else ""
    lang_tags = '<span class="tagp">Trained on English Yelp reviews</span>'
    if translation is not None:
        lang_tags += f'<span class="tagp">{esc(translation.language_label)}</span>'
        if translation.translated:
            lang_tags += '<span class="tagp">Translated to English</span>'
    exported = r.engine == spark_model.ENGINE_EXPORTED
    engine = f'<span class="engine-tag{" exported" if exported else ""}">Engine: {esc(r.engine)}</span>'
    where = "Exported Spark weights, pure Python" if exported else "Apache Spark, local"
    heading = "Spark (on translated text)" if translated or (translation and translation.translated) \
        else "Spark model · Logistic Regression"
    return (f'<article {_card_attrs("result " + ("pos" if pos else "neg"), fresh)}>'
            f'<div class="r-head"><div><div class="r-engine">{heading}</div>{_verdict(r.label, fresh)}'
            f'<div class="r-lang">{lang_tags}</div>{engine}</div>'
            f'<div class="conf">{_conf_ring(r.p_positive, color, fresh)}<div class="conf-in">'
            f'<div class="cv-num">{ui.count(r.p_positive, 2, start=0.5, dur=1100) if fresh else format(r.p_positive, ".2f")}</div>'
            f'<div class="k">P(positive)</div></div></div></div>'
            f'<div class="pscale live" style="margin-top:18px"><span class="track"></span><span class="mid"></span>'
            f'<span class="mk" style="--p:{r.p_positive * 100:.1f}%;--c:{color}"></span></div>'
            f'<div class="pscale-l"><span>Negative</span><span>0.5 decision line</span><span>Positive</span></div>'
            f'{warn}{_contributions_section(r.contributions)}{_cleaned_section(text)}'
            f'<div class="r-foot"><span>Pipeline <b>models/sentiment_model</b></span><span>{r.seconds:.2f} s</span>'
            f'<span>{where}</span></div></article>')


def _llm_card(text: str, out, fresh: bool = False) -> str:
    if out is None:
        return ""
    kind, value = out
    if kind == "unavailable":
        return _unavailable_card("LLM · Multilingual", value, fresh=fresh)
    if kind == "failed":
        items = "".join(f"<li><b>{esc(a.model)}</b>: {esc(a.reason)}</li>" for a in value.attempts)
        wait = (f" The first model is free again in about {max(1, round(value.retry_in))} s."
                if value.retry_in else " Please try again in a moment.")
        status = llm.Status(False, "All LLM models are busy right now",
                            "Every model in the fallback chain is rate-limited or failed (free Groq plan)." + wait
                            + " The Spark model still works.", "")
        return _unavailable_card("LLM · Multilingual", status, f'<ul class="fallback">{items}</ul>', fresh)
    r = value
    pos = r.label == "Positive"
    color = "var(--pos)" if pos else "var(--neg)"
    script, rtl = _script(text)
    lang_tags = f'<span class="tagp">{esc(r.language_label)} (auto-detected)</span>'
    if rtl:
        lang_tags += '<span class="tagp">Right-to-left</span>'
    sections = ""
    if r.translation:
        sections += (f'<div class="r-sec"><h5>Original</h5><p class="orig{" ar" if rtl else ""}" dir="auto">{esc(text)}</p></div>'
                     f'<div class="r-sec"><h5>English translation</h5><p>{esc(r.translation)}</p></div>')
    if r.reasoning:
        sections += f'<div class="r-sec"><h5>Reasoning</h5><p>{esc(r.reasoning)}</p></div>'
    fallback = ""
    if r.used_fallback:
        first = r.attempts[0]
        why = {"rate_limit": "was rate-limited", "skipped": "was rate-limited", "server": "had a server error",
               "timeout": "timed out", "invalid_json": "returned invalid JSON"}.get(first.kind, "did not answer")
        failed = "".join(f"<li>{esc(a.model)}: {esc(a.reason)}</li>" for a in r.attempts if not a.ok)
        fallback = (f'<div class="fallback"><span class="muted">(fallback — primary model {why})</span>'
                    f'<ul>{failed}</ul></div>')
    cached = ' · <span class="muted">cached answer, no new API call</span>' if st.session_state.get("llm_cached") else ""
    return (f'<article {_card_attrs("result " + ("pos" if pos else "neg"), fresh)}>'
            f'<div class="r-head"><div><div class="r-engine">LLM · Multilingual</div>{_verdict(r.label, fresh)}'
            f'<div class="r-lang">{lang_tags}</div></div>'
            f'<div class="conf">{_conf_ring(r.confidence, color, fresh)}<div class="conf-in">'
            f'<div class="cv-num">{ui.count(round(r.confidence * 100), 0, start=0, dur=1100) if fresh else round(r.confidence * 100)}<small>%</small></div>'
            f'<div class="k">Confidence, reported by the model</div></div></div></div>'
            f'<div class="meter" style="--w:{r.confidence * 100:.0f}%;--c:{color}"><i></i></div>'
            f'{sections}'
            f'<div class="r-foot"><span>Answered by <b>{esc(r.model)}</b>{cached}</span><span>{r.seconds:.2f} s</span>'
            f'<span>Groq API</span></div>{fallback}</article>')


def _agreement(text: str, spark_out, llm_out, settled: bool = False, translated: bool = False) -> str:
    cls = "agree settled" if settled else "agree"
    if not spark_out or not llm_out or spark_out[0] != "ok" or llm_out[0] != "ok":
        return (f'<div class="{cls}"><span class="m">Agreement needs both models. '
                'One of them is not available here; see its card for how to fix it.</span></div>')
    s, l_ = spark_out[1], llm_out[1]
    if translated:
        note = "The Spark model read the LLM’s English translation, because it only knows English."
        if s.label == l_.label:
            return f'<div class="{cls}">Both models agree: <b>{s.label}</b> <span class="m">{note}</span></div>'
        return (f'<div class="{cls}">The models disagree <span class="m">Spark says {s.label}, the LLM says '
                f'{l_.label}. {note}</span></div>')
    hint = spark_input_warning(text, s.kept_letters)
    kind = hint[0] if hint else None
    if kind == "script":
        # The Spark answer is close to the model's default here, so a match would be a coincidence.
        return (f'<div class="{cls}">Only the LLM could read this review: <b>{l_.label}</b> '
                f'<span class="m">The Spark model saw almost none of its letters, so its answer '
                f'({s.label}) is not a real comparison.</span></div>')
    caution = {"franco": " The Spark model may not understand Franco-Arabic, so the LLM reading is more reliable here.",
               "mixed": " The Spark model judged only the English part of this review."}.get(kind, "")
    if s.label == l_.label:
        note = f' <span class="m">{caution.strip()}</span>' if caution else ""
        return f'<div class="{cls}">Both models agree: <b>{s.label}</b>{note}</div>'
    return (f'<div class="{cls}">The models disagree <span class="m">Spark says {s.label}, '
            f'the LLM says {l_.label}.{caution}</span></div>')
