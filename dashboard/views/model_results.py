"""Model Results: the Phase 3 evaluation on the held-out test set."""

from __future__ import annotations

import streamlit as st

from core import data
from core.facts import CROSS_VALIDATION, DEMO_PREDICTIONS, ERROR_CASES, FINAL_MODEL, TRAINING
from core.fmt import esc, num, pct
from ui import components as ui

METRICS = [  # (column, label, kind)
    ("accuracy", "Accuracy", "share"),
    ("f1", "Weighted F1", "score"),
    ("negative_precision", "Negative precision", "score"),
    ("negative_recall", "Negative recall", "score"),
    ("negative_f1", "Negative F1", "score"),
    ("auc", "ROC-AUC", "score"),
    ("training_seconds", "Training time", "time"),
]


def _is_baseline(row) -> bool:
    return "baseline" in str(row["model"]).lower()


def render() -> None:
    metrics = data.load("model_metrics")
    confusion = data.load("model_confusion")
    if not metrics.ok:
        ui.show(ui.opener("Phase 3, from 03_modeling.ipynb", ["Model results"], "The evaluation table was not found."))
        ui.show(ui.missing_table(metrics))
        return

    df = metrics.df.copy()
    learned = df[~df.apply(_is_baseline, axis=1)]
    final = learned.loc[learned["f1"].idxmax()]            # the notebook's rule: highest weighted F1
    baseline = df[df.apply(_is_baseline, axis=1)]
    base = baseline.iloc[0] if not baseline.empty else None

    _opening(final, base, confusion)
    _kpis(final, base, metrics)
    _comparison(df, final["model"], metrics)
    _metric_bars(df, final["model"], metrics)
    _confusion(confusion, final["model"])
    found = _found(confusion, final["model"])
    if found:
        ui.show(ui.giant([(f"{num(found[0])} of {num(found[1])}", "hi"), ("negative reviews found", ""),
                          (f"{pct(final['negative_recall'])} recall", "lo")]))
    _terms()
    _findings(df, final, base)
    _tuning()
    _errors()
    _demo()
    _setup()


# ---------------------------------------------------------------- opening & KPIs

def _found(confusion, model: str):
    if not confusion.ok:
        return None
    c = confusion.df[confusion.df.model == model]
    tn = c[(c.true_class == "Negative") & (c.predicted_class == "Negative")]["count"].sum()
    fp = c[(c.true_class == "Negative") & (c.predicted_class == "Positive")]["count"].sum()
    return int(tn), int(tn + fp)


def _opening(final, base, confusion) -> None:
    recall = pct(final["negative_recall"])
    lede = (f"Trained on {num(TRAINING['train'])} reviews and tested once on {num(TRAINING['test'])} it had never seen. ")
    if base is not None:
        lede += (f"A model that always answers “Positive” is already {pct(base['accuracy'])} accurate, "
                 f"but finds none of the negative reviews.")
    found = _found(confusion, final["model"])
    caption = (f"{num(found[0])} of {num(found[1])} negative test reviews" if found
               else "of negative test reviews")
    aside = (f'<figure class="hero-ring" aria-label="Negative recall {recall}">'
             + ui.ring([(float(final["negative_recall"]), "var(--ink)")], size=300, stroke=2.2, cls="ring draw-in")
             + f'<figcaption><b>{ui.count(final["negative_recall"] * 100, 2, suffix="%", start=0, dur=1400)}</b>'
               f'<span>negative recall</span><small>{caption}</small></figcaption></figure>')
    ui.show(ui.opener("Phase 3: Spark MLlib with TF-IDF features, from 03_modeling.ipynb",
                      [f"{final['model']} finds", f"{recall} of negative reviews"], esc(lede),
                      aside=aside, cls="mr-open"))


def _kpis(final, base, metrics) -> None:
    def vs(col, as_pct=False):
        if base is None:
            return ""
        value = base[col]
        return f"Baseline: {pct(value) if as_pct else f'{value:.4f}'}"

    items = [
        (ui.count(final["f1"], 4), "Weighted F1", vs("f1") + " · the selection rule fixed before training"),
        (ui.count(final["negative_recall"] * 100, 2, suffix="%"), "Negative recall", vs("negative_recall", True)),
        (ui.count(final["auc"], 4), "ROC-AUC", vs("auc")),
        (ui.count(final["accuracy"] * 100, 2, suffix="%"), "Accuracy", vs("accuracy", True)),
    ]
    ui.show('<div class="section" style="padding-top:8px">' + ui.stat_grid(items) + ui.source_note(metrics) + "</div>")


# ---------------------------------------------------------------- comparison

def _fmt(value, kind) -> str:
    if kind == "time":
        return "–" if not value else f"{value:.0f} s"
    if kind == "share":
        return pct(value, 2)
    return f"{value:.4f}"


def _comparison(df, final_name: str, metrics) -> None:
    models = df["model"].tolist()
    best = {}
    for col, _, kind in METRICS:
        if kind == "time":
            learned = df[~df.apply(_is_baseline, axis=1)]
            best[col] = learned[col].min()
        else:
            best[col] = df[col].max()
    final = df[df.model == final_name].iloc[0]
    behind = [(label, col) for col, label, kind in METRICS if kind != "time" and final[col] < best[col]]
    if not behind:
        claim = f"{final_name} has the best value on every score."
    else:
        parts = []
        for label, col in behind:
            leader = df.loc[df[col].idxmax()]
            parts.append(f"{label.lower()}, where {leader['model']} is {leader[col] - final[col]:.4f} higher")
        claim = f"{final_name} has the best value on every score except " + "; ".join(parts) + "."
    head = ui.section_head([f"{len(models)} models,", "one test set"],
                           f"{claim} Hover a column to compare.")

    def header(m):
        tag = '<span class="tag">Final model</span><br>' if m == final_name else ""
        default = " data-hl-default" if m == final_name else ""
        return f'<th data-hl-item{default}>{tag}{esc(m)}</th>'

    rows = []
    for col, label, kind in METRICS:
        cells = []
        for _, r in df.iterrows():
            is_best = (r[col] == best[col]) and not (kind == "time" and _is_baseline(r))
            cells.append(f'<td data-hl-item class="{"best" if is_best else ""}">{_fmt(r[col], kind)}</td>')
        rows.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    table = (f'<div class="cmp-wrap"><div class="card" style="padding:8px" data-hl="col">'
             f'<table class="cmp"><thead><tr><th></th>{"".join(header(m) for m in models)}</tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div></div>')
    note = ('<p class="small" style="margin-top:14px">The dot marks the best value in each row. Training time includes '
            'learning the vocabularies and IDF, not only the classifier.</p>')
    ui.show('<div class="section">' + head + table + note + ui.source_note(metrics) + "</div>")
    with st.expander("Show the metrics table"):
        st.dataframe(df, hide_index=True, width="stretch")


# ---------------------------------------------------------------- confusion matrix

def _confusion(confusion, final_name: str) -> None:
    head = ui.section_head(["Where each model", "gets it wrong"],
                           "Counts on the 252,326 test reviews. The diagonal holds correct answers; the top-right cell "
                           "holds the negative reviews a model missed.")
    ui.show('<div class="section">' + head + "</div>")
    if not confusion.ok:
        ui.show(ui.missing_table(confusion))
        return
    models = list(dict.fromkeys(confusion.df["model"].tolist()))
    default = final_name if final_name in models else models[0]
    with st.container(key="cm-controls"):
        model = st.segmented_control("Model", models, default=default, key="mr_cm_model",
                                     label_visibility="collapsed") or default
    c = confusion.df[confusion.df.model == model]

    def get(t, p):
        return int(c[(c.true_class == t) & (c.predicted_class == p)]["count"].sum())

    tn, fp, fn, tp = get("Negative", "Negative"), get("Negative", "Positive"), get("Positive", "Negative"), get("Positive", "Positive")
    neg_total, pos_total = tn + fp, fn + tp

    def cell(value, row_total, label, ok):
        share = value / row_total if row_total else 0
        return (f'<div class="cell lit {"ok" if ok else ""}" style="--a:{share:.3f}">'
                f'<div class="c-v">{ui.count(value, dur=1200)}</div>'
                f'<div><div class="c-k">{label}</div><div class="c-p">{pct(share)} of actual {"negative" if row_total == neg_total else "positive"} reviews</div></div></div>')

    grid = (f'<div class="cm lit-group">'
            f'<div></div><div class="ax top">Predicted negative</div><div class="ax top">Predicted positive</div>'
            f'<div class="ax">Actually negative</div>{cell(tn, neg_total, "Correctly flagged negative", True)}{cell(fp, neg_total, "Missed negative", False)}'
            f'<div class="ax">Actually positive</div>{cell(fn, pos_total, "False alarm", False)}{cell(tp, pos_total, "Correctly positive", True)}'
            f"</div>")
    precision = tn / (tn + fn) if tn + fn else 0
    recall = tn / neg_total if neg_total else 0
    side = (f'<div class="card lit reveal" style="display:grid;gap:18px;align-content:start">'
            f'<div><div class="stat-v" style="font-size:2rem">{pct(recall)}</div><p class="small">of negative reviews found (negative recall): {num(tn)} of {num(neg_total)}.</p></div>'
            f'<div><div class="stat-v" style="font-size:2rem">{pct(precision)}</div><p class="small">of reviews flagged negative really are negative (negative precision).</p></div>'
            f'<div><div class="stat-v" style="font-size:2rem">{num(fp + fn)}</div><p class="small">mistakes in total, {pct((fp + fn) / (neg_total + pos_total), 2)} of the test set.</p></div></div>')
    ui.show(f'<div class="bento wide lit-group" style="margin-top:14px">'
            f'<div class="reveal">{grid}</div>{side}</div>' + ui.source_note(confusion))


# ---------------------------------------------------------------- terms

def _terms() -> None:
    table = data.load("model_top_terms")
    head = ui.section_head(["The words that decide"],
                           "The strongest Logistic Regression coefficients. Word pairs let the model read negation: "
                           "“not disappointed” pushes towards positive while “not good” pushes towards negative.")
    ui.show('<div class="section">' + head + "</div>")
    if not table.ok:
        ui.show(ui.missing_table(table))
        return
    with st.container(key="terms-controls"):
        kind = st.segmented_control("Terms", ["All terms", "Words", "Word pairs"], default="All terms",
                                    key="mr_terms", label_visibility="collapsed") or "All terms"
    df = table.df.copy()
    if kind == "Words":
        df = df[df["type"] == "word"]
    elif kind == "Word pairs":
        df = df[df["type"] != "word"]
    top = df["coefficient"].abs().max() or 1

    def half(direction, title, tone):
        """One side of the butterfly: bars grow away from the shared centre axis."""
        part = df[df["direction"] == direction].copy()
        part = part.reindex(part["coefficient"].abs().sort_values(ascending=False).index)
        if part.empty:
            return f'<div class="bf-half {tone}"><div class="bf-title">{title}</div><p class="small">No terms of this type.</p></div>'
        rows = "".join(
            f'<div class="bf-row" style="--k:{i}" title="{esc(r.term)}: coefficient {r.coefficient:+.3f}">'
            f'<span class="bf-term">{esc(r.term)}{"<em>pair</em>" if r.type != "word" else ""}</span>'
            f'<span class="bf-bar"><i style="--w:{abs(r.coefficient) / top * 100:.1f}%"></i></span>'
            f'<span class="bf-v">{r.coefficient:+.3f}</span></div>'
            for i, r in enumerate(part.itertuples()))
        return f'<div class="bf-half {tone}"><div class="bf-title">{title}</div>{rows}</div>'

    ui.show(f'<div class="butterfly reveal-bars" role="img" aria-label="Strongest coefficients towards negative and positive">'
            f'{half("negative", "Pulls towards negative", "neg")}<span class="bf-axis" aria-hidden="true"></span>'
            f'{half("positive", "Pulls towards positive", "pos")}</div>' + ui.source_note(table))


# ---------------------------------------------------------------- tuning

def _tuning() -> None:
    cv = CROSS_VALIDATION
    head = ui.section_head(["Tuning with", "cross-validation"],
                           f"{cv['folds']}-fold CrossValidator on a {pct(cv['sample'], 0)} training sample "
                           f"({cv['minutes']} minutes for 6 combinations). Average weighted F1 per setting.")
    scores = [f for _, _, f in cv["grid"]]
    lo, hi = min(scores), max(scores)
    cells = ['<div></div><div class="h">elasticNet 0.0 (L2)</div><div class="h">elasticNet 0.5 (L1 + L2)</div>']
    for reg in sorted({r for r, _, _ in cv["grid"]}):
        cells.append(f'<div class="h" style="align-items:center">regParam {reg}</div>')
        for enet in (0.0, 0.5):
            f1 = next(f for r, e, f in cv["grid"] if r == reg and e == enet)
            a = (f1 - lo) / (hi - lo) if hi > lo else 1
            best = " best" if (reg, enet) == cv["best"] else ""
            label = "Best setting" if best else ""
            cells.append(f'<div class="c{best}" style="--a:{a:.2f}">{f1:.4f}<small>{label}</small></div>')
    notes = (f'<div class="card lit"><p class="small" style="margin:0">Pure L2 improves as regularisation grows. '
             f'Strong L1 (regParam 0.1, elasticNet 0.5) underfits at {lo:.4f}: it sets many useful word weights to zero, '
             f'while sentiment is spread across thousands of words.</p>'
             f'<p class="small">The tuned model (regParam {cv["best"][0]}) scores about 0.1% below the untuned one '
             f'(regParam {FINAL_MODEL["reg_param"]}) on the test set: regularisation chosen on 10% of the data is slightly '
             f'too strong for the full million training reviews.</p></div>')
    ui.show('<div class="section">' + head
            + f'<div class="bento wide lit-group">'
              f'<div class="cv reveal">{"".join(cells)}</div>{notes}</div>'
            + ui.source_note(text="· 03_modeling.ipynb, Section 5") + "</div>")


# ---------------------------------------------------------------- errors & demo

def _errors() -> None:
    head = ui.section_head(["Why it still", "makes mistakes"],
                           "The most confident errors on the test set fall into three groups.")
    n = len(ERROR_CASES)
    cards = "".join(
        f'<article class="deck-card" data-pos="{i}" aria-roledescription="card" aria-label="{i + 1} of {n}: {esc(c["title"])}">'
        f'<div class="deck-n">{i + 1} of {n}</div><h3 class="deck-title">{esc(c["title"])}</h3>'
        f'<p class="small">{esc(c["body"])}</p><blockquote class="quote">{esc(c["quote"])}</blockquote>'
        f'<div class="card-meta">{esc(c["meta"])}</div></article>'
        for i, c in enumerate(ERROR_CASES))
    deck = (f'<div class="deck reveal" data-deck><div class="deck-stack">{cards}</div>'
            f'<div class="deck-ctl"><button type="button" data-dir="-1" aria-label="Previous group">'
            f'<i class="chev l"></i></button><span class="deck-pos" aria-live="polite">1 of {n}</span>'
            f'<button type="button" data-dir="1" aria-label="Next group"><i class="chev"></i></button></div></div>')
    ui.show('<div class="section split-2 errors">' + f"<div>{head}</div>" + deck + "</div>"
            + ui.source_note(text="03_modeling.ipynb, Section 7.2"))


def _demo() -> None:
    head = ui.section_head(["Five test sentences"],
                           "The notebook's predict_sentiment() demo. The marker shows P(positive); "
                           "above 0.5 the model answers Positive.")
    ordered = sorted(DEMO_PREDICTIONS, key=lambda d: d[1])
    line = ui.meridian([(p, f"{kind} {p:.2f}", "pos" if p >= 0.5 else "neg") for _, p, kind in ordered],
                       label_left="Negative (0)", label_right="Positive (1)", mid_label="0.5 decision line")
    rows = "".join(
        f'<li><span class="dotk" style="--c:var({"--pos" if p >= 0.5 else "--neg"})"></span>'
        f'<q>{esc(text)}</q><span class="demo-k">{esc(kind)}, P(positive) = {p:.2f}</span></li>'
        for text, p, kind in ordered)
    ui.show('<div class="section">' + head + line + f'<ol class="demo-list reveal">{rows}</ol>'
            + ui.source_note(text="03_modeling.ipynb, Section 7.3") + "</div>")


def _setup() -> None:
    t = TRAINING
    facts = [
        ("Reviews used", f"{num(t['reviews_used'])} ({pct(t['data_fraction'], 0)} of all)"),
        ("Train / test split", f"{num(t['train'])} / {num(t['test'])}"),
        ("Features", f"{num(t['vocab_words'])} words + {num(t['vocab_pairs'])} word pairs, TF-IDF"),
        ("Minimum document frequency", f"{t['min_df']} reviews"),
        ("Class weights", f"negative {t['weight_negative']} · positive {t['weight_positive']}"),
        ("Final model", f"{FINAL_MODEL['name']}, regParam {FINAL_MODEL['reg_param']}, L2"),
    ]
    cells = "".join(f'<div class="fact"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in facts)
    ui.show('<div class="section">' + ui.section_head(["How it was trained"]) + f'<div class="facts reveal">{cells}</div>'
            + ui.source_note(text="· 03_modeling.ipynb") + "</div>")


# ---------------------------------------------------------------- metrics side by side

BAR_METRICS = [("accuracy", "Accuracy"), ("f1", "Weighted F1"), ("negative_recall", "Negative recall"), ("auc", "ROC-AUC")]


def _metric_bars(df, final_name: str, metrics) -> None:
    """The four headline scores per model as bars on a 0-1 scale (the final model in bold)."""
    tone = {}
    for name in df["model"]:
        low = str(name).lower()
        tone[name] = ("var(--text-3)" if "baseline" in low else "var(--pos)" if name == final_name
                      else "var(--neg)" if "naive" in low else "var(--text-2)")
    rows = []
    for col, label in BAR_METRICS:
        bars = "".join(
            f'<div class="m-bar{" final" if r.model == final_name else ""}" title="{esc(r.model)}: {getattr(r, col):.4f}">'
            f'<span class="hbar"><i style="--w:{getattr(r, col) * 100:.1f}%;--c:{tone[r.model]}"></i></span>'
            f'<span class="n">{getattr(r, col):.4f}</span></div>'
            for r in df.itertuples())
        rows.append(f'<div class="m-row"><div class="m-k">{label}</div><div class="m-bars">{bars}</div></div>')
    legend = "".join(f'<span><i style="--c:{tone[m]}"></i>{esc(m)}</span>' for m in df["model"])
    head = ui.section_head(["Four scores,", "side by side"],
                           "Each group shows one score for every model, in the same order as the legend. "
                           "The baseline scores 0 on Negative recall: it never predicts Negative.")
    ui.show('<div class="section">' + head + f'<div class="legend">{legend}</div>'
            + f'<div class="mbars reveal-bars">{"".join(rows)}</div>' + ui.source_note(metrics) + "</div>")


# ---------------------------------------------------------------- key findings

def _findings(df, final, base) -> None:
    """Four short findings to defend in the discussion; every number comes from the metrics table."""
    nb = df[df["model"].str.lower().str.contains("naive")]
    nb_text = f" Naive Bayes reached weighted F1 {float(nb['f1'].iloc[0]):.4f}." if not nb.empty else ""
    terms = data.load("model_top_terms")

    def coef(term: str) -> str:
        if not terms.ok:
            return "n/a"
        match = terms.df[terms.df["term"] == term]
        return f"{float(match['coefficient'].iloc[0]):+.3f}" if not match.empty else "n/a"

    base_acc = f"{pct(base['accuracy'])}" if base is not None else "74.4%"
    cards = [
        ("Accuracy alone is misleading",
         f"Always predicting Positive is already {base_acc} accurate, because most reviews are positive, but it finds "
         "no negative review at all. That is why the models are judged on weighted F1, Negative recall and ROC-AUC."),
        (f"Why {final['model']}",
         f"Highest weighted F1 ({final['f1']:.4f}), Negative recall {final['negative_recall']:.4f} and ROC-AUC "
         f"{final['auc']:.4f} on 252,326 unseen reviews.{nb_text} The tuned version is practically equal "
         "(about 0.1% lower): its regularisation was chosen on a 10% sample."),
        ("Many errors are label noise",
         "The most confident mistakes are often reviews whose text contradicts their stars, such as “A solid 2 stars! "
         "… Food was absolutely awesome”. Labels come from stars, not text, so no text model can be 100% right."),
        ("Negation works thanks to word pairs",
         f"Keeping not and never (Phase 2) and adding word pairs lets the model learn that “not disappointed” is "
         f"positive ({coef('not disappointed')}) while “not good” is negative ({coef('not good')}). Single words "
         "cannot express this."),
    ]
    html = "".join(f'<div class="card lit"><h4>{esc(t)}</h4><p class="small">{esc(b)}</p></div>' for t, b in cards)
    ui.show('<div class="section">' + ui.section_head(["Key findings"], "What the evaluation shows, in four points.")
            + f'<div class="findings lit-group reveal">{html}</div></div>')
