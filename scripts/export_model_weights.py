"""Export what INFERENCE needs from the saved Spark PipelineModel to one JSON file.

    python scripts/export_model_weights.py

Reads  dashboard/assets/sentiment_model   (the end-to-end model saved by 03_modeling.ipynb)
Writes dashboard/assets/model_weights.json

Everything is read from the model itself (nothing typed by hand): the cleaning rules from the
SQLTransformer statement, the tokenizer settings, both stop-word lists, the NGram size, both
CountVectorizer vocabularies, the IDF vector, and the Logistic Regression coefficients,
intercept and threshold. dashboard/engines/exported_model.py uses this file only when Spark
cannot start; dashboard/tests/test_parity.py proves both give the same answers.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

from core import config  # noqa: E402
from engines import spark_model  # noqa: E402

OUTPUT = config.ASSETS_DIR / "model_weights.json"

# One rule of the SQLTransformer statement:   , 'pattern', replacement)
# where replacement is either chr(39) (an apostrophe) or a quoted SQL string.
RULE = re.compile(r",\s*'((?:[^'\\]|\\.)*)'\s*,\s*(chr\(39\)|'(?:[^'\\]|\\.)*')\s*\)")


def sql_unescape(literal: str) -> str:
    """Spark SQL string literals use backslash escapes: '\\\\b' in the statement is \\b in the regex."""
    return re.sub(r"\\(.)", r"\1", literal)


def cleaning_rules(statement: str) -> list[list[str]]:
    """The regexp_replace rules in the order Spark applies them (innermost first)."""
    rules = []
    for pattern, replacement in RULE.findall(statement):
        value = "'" if replacement == "chr(39)" else sql_unescape(replacement[1:-1])
        rules.append([sql_unescape(pattern), value])
    return rules


def main() -> None:
    from pyspark.ml.classification import LogisticRegressionModel
    from pyspark.ml.feature import (IDFModel, CountVectorizerModel, NGram, RegexTokenizer, SQLTransformer,
                                    StopWordsRemover, VectorAssembler)

    java_home = spark_model._java_home()
    spark_model._prepare_environment(java_home)
    _, model, _ = spark_model._load(str(config.find(spark_model.MODEL_DIR)),
                                    spark_model._windows_file_system(java_home))
    stages = model.stages

    sql = next(s for s in stages if isinstance(s, SQLTransformer))
    tokenizer = next(s for s in stages if isinstance(s, RegexTokenizer))
    removers = [s for s in stages if isinstance(s, StopWordsRemover)]
    ngram = [s for s in stages if isinstance(s, NGram)][-1]                 # the pair maker used by the features
    vectorizers = {s.getOutputCol(): s for s in stages if isinstance(s, CountVectorizerModel)}
    assembler = next(s for s in stages if isinstance(s, VectorAssembler))
    idf = next(s for s in stages if isinstance(s, IDFModel))
    lr = next(s for s in stages if isinstance(s, LogisticRegressionModel))
    word_cv, pair_cv = (vectorizers[c] for c in assembler.getInputCols())   # words first, then pairs

    for remover in removers:
        assert not remover.getCaseSensitive(), "the Python copy assumes case-insensitive stop words"
    rules = cleaning_rules(sql.getStatement())
    assert len(rules) == 7, f"expected the 7 Phase 2 cleaning rules, found {len(rules)}"

    weights = {
        "source": "dashboard/assets/sentiment_model (Spark PipelineModel from 03_modeling.ipynb)",
        "cleaning_statement": sql.getStatement(),
        "cleaning_rules": rules,
        "tokenizer": {"pattern": tokenizer.getPattern(), "gaps": tokenizer.getGaps(),
                      "min_token_length": tokenizer.getMinTokenLength(),
                      "to_lowercase": tokenizer.getToLowercase()},
        "stop_words": removers[0].getStopWords(),
        "fragment_words": removers[1].getStopWords(),
        "ngram_n": ngram.getN(),
        "word_vocabulary": word_cv.vocabulary,
        "pair_vocabulary": pair_cv.vocabulary,
        "word_min_tf": word_cv.getMinTF(),
        "pair_min_tf": pair_cv.getMinTF(),
        "idf": idf.idf.toArray().tolist(),
        "coefficients": lr.coefficients.toArray().tolist(),
        "intercept": lr.intercept,
        "threshold": lr.getThreshold(),
    }
    assert tokenizer.getGaps() and not word_cv.getBinary() and not pair_cv.getBinary()
    assert len(weights["idf"]) == len(weights["coefficients"]) == len(word_cv.vocabulary) + len(pair_cv.vocabulary)
    OUTPUT.write_text(json.dumps(weights, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size / 1e6:.1f} MB): "
          f"{len(rules)} cleaning rules, {len(word_cv.vocabulary):,} words + {len(pair_cv.vocabulary):,} pairs")


if __name__ == "__main__":
    main()
