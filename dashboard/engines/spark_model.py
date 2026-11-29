"""The Spark MLlib model from Phase 3, used exactly like `predict_sentiment()`
in 03_modeling.ipynb (Section 7.3):

    one_review = spark.createDataFrame([(text,)], ["text"])
    result = end_to_end_model.transform(one_review).select("prediction", "probability").first()

The end-to-end PipelineModel saved at `models/sentiment_model` (a copy ships in
dashboard/assets/sentiment_model) contains the Phase 2 preprocessing and the final
Logistic Regression, so raw text goes in.

Two engines, chosen automatically and always shown in the UI:
1. "Spark PipelineModel": the saved model running on a local Spark session (normal case).
2. "Spark-trained model (exported weights, ...)": ONLY when Spark or Java cannot start on
   this machine (e.g. a small cloud server). It uses the same model's vocabularies, IDF and
   coefficients exported by scripts/export_model_weights.py, and a pytest parity test checks
   that it gives exactly the same answers as Spark (engines/exported_model.py).
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import streamlit as st

from core import config
from engines import exported_model

MODEL_DIR = "models/sentiment_model"
WINDOWS_FS_SOURCE = Path(__file__).parent / "windows_fs" / "WindowsLocalFileSystem.java"

ENGINE_SPARK = "Spark PipelineModel"
ENGINE_EXPORTED = "Spark-trained model (exported weights, Spark unavailable on this server)"
TOP_N_TERMS = 5        # words / word pairs shown per direction in "Words that influenced the decision"

# Why an ASCII-only work folder (Windows)? Java tools and Hadoop's file code often fail on paths with
# spaces or non-English letters, and our repo lives in ".../OneDrive/سطح المكتب/...". So the Windows
# file-system adapter is compiled there, Spark's temporary files go there, and if loading the model
# from the repo fails, a copy of the model is loaded from there. Override with SPARK_ASCII_DIR.
if os.name == "nt":
    ASCII_WORK_DIR = Path(os.environ.get("SPARK_ASCII_DIR", "C:/spark_tmp"))
else:
    ASCII_WORK_DIR = Path(os.environ.get("SPARK_ASCII_DIR", Path(tempfile.gettempdir()) / "spark_tmp"))


@dataclass(frozen=True)
class Status:
    ready: bool
    title: str
    detail: str
    fix: str = ""


@dataclass(frozen=True)
class SparkResult:
    label: str            # "Positive" | "Negative"
    p_positive: float     # probability of the Positive class
    seconds: float
    kept_letters: float   # share of the review's letters the Phase 2 cleaner keeps (a-z)
    engine: str = ENGINE_SPARK
    contributions: dict = field(default_factory=dict)   # {"positive": [(term, value)], "negative": [...]}


class SparkUnavailable(Exception):
    def __init__(self, status: Status):
        super().__init__(status.title)
        self.status = status


SUPPORTED_JAVA = (17, 21)  # Spark 4.0 runs on Java 17 and 21


def _java_home() -> str | None:
    """JAVA_HOME (environment or secrets), then a JDK unpacked in <repo>/.tools/, then java on PATH."""
    configured = config.setting("JAVA_HOME")
    if configured and (Path(configured) / "bin").is_dir():
        return configured
    local = sorted((config.REPO_ROOT / ".tools").glob("jdk-*"), reverse=True)
    for jdk in local:
        if (jdk / "bin").is_dir():
            return str(jdk)
    java = shutil.which("java")
    return str(Path(java).resolve().parents[1]) if java else None


@lru_cache(maxsize=4)
def _java_major(java_home: str) -> int | None:
    exe = Path(java_home) / "bin" / ("java.exe" if os.name == "nt" else "java")
    try:
        out = subprocess.run([str(exe), "-version"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r'version "(\d+)(?:\.(\d+))?', out.stderr + out.stdout)
    if not match:
        return None
    major = int(match.group(1))
    return int(match.group(2)) if major == 1 and match.group(2) else major


def _prepare_environment(java_home: str) -> None:
    """Point Spark at the JDK and at this interpreter (on Windows Spark would otherwise
    start whatever `python` is first on PATH for its Python workers)."""
    os.environ["JAVA_HOME"] = java_home
    bin_dir = str(Path(java_home) / "bin")
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def spark_status() -> Status:
    """Can the real Spark model run here? (Spark engine only.)"""
    if importlib.util.find_spec("pyspark") is None:
        return Status(False, "PySpark is not installed",
                      "The Spark model runs locally with PySpark, which is not installed in this environment.",
                      "pip install -r dashboard/requirements.txt")
    java_home = _java_home()
    if not java_home:
        return Status(False, "Java was not found",
                      "Spark needs a Java runtime (JDK 17 or 21) on this machine.",
                      "python scripts/setup_env.py  (or install a JDK 17 and set JAVA_HOME)")
    major = _java_major(java_home)
    if major not in SUPPORTED_JAVA:
        return Status(False, f"Java {major or 'version unknown'} is not supported",
                      f"Spark 4.0 needs Java 17 or 21; found {java_home}.",
                      "Set JAVA_HOME to a JDK 17 or 21")
    if config.find(MODEL_DIR) is None:
        return Status(False, "The trained model is not on this machine",
                      f"`{MODEL_DIR}/` was not found (dashboard/assets/sentiment_model or the shared yelp_project folder).",
                      "Copy yelp_project/models/sentiment_model to dashboard/assets/sentiment_model")
    return Status(True, "Spark model ready",
                  f"Logistic Regression pipeline from 03_modeling.ipynb · Java {major}")


def status() -> Status:
    """What the Try It page can use: Spark, else the exported weights, else nothing."""
    spark = spark_status()
    if spark.ready:
        return spark
    if exported_model.available():
        return Status(True, "Exported Spark weights ready",
                      f"{spark.title}, so predictions use the weights exported from the Spark model "
                      "(identical answers, checked by a parity test).")
    return spark


# ---------------------------------------------------------------- Spark session and model

def _driver_settings() -> tuple[str, str]:
    """One review at a time needs little: 1 core and 1 GB keep Spark small enough for a free
    cloud server. Both can be changed with SPARK_MASTER / SPARK_DRIVER_MEMORY."""
    return config.setting("SPARK_MASTER", "local[1]"), config.setting("SPARK_DRIVER_MEMORY", "1g")


def _remove_read_only(remove_function, path, _error) -> None:
    """Windows cannot delete read-only files (Spark's .crc files can be read-only): clear the flag, retry."""
    os.chmod(path, stat.S_IWRITE)
    remove_function(path)


def _load_pipeline(model_path: str):
    """Load the PipelineModel from the repo; if Hadoop cannot read that path (Windows + space /
    Arabic letters / OneDrive), copy the model (about 1 MB) to the ASCII work folder and load the copy."""
    from pyspark.ml import PipelineModel
    try:
        return PipelineModel.load(Path(model_path).as_posix())
    except Exception:
        copy = ASCII_WORK_DIR / "sentiment_model"
        if copy.exists():
            shutil.rmtree(copy, onerror=_remove_read_only)
        shutil.copytree(model_path, copy)
        return PipelineModel.load(copy.as_posix())


def _explainer(model) -> tuple[list[str], list[float]]:
    """Feature number i -> its term, and the Logistic Regression coefficients.
    Found by stage TYPE (not position): the VectorAssembler puts the word counts first and the
    word-pair counts after them, so the combined vocabulary list follows its input order."""
    from pyspark.ml.classification import LogisticRegressionModel
    from pyspark.ml.feature import CountVectorizerModel, VectorAssembler

    vocabularies, inputs, classifier = {}, [], None
    for stage in model.stages:
        if isinstance(stage, CountVectorizerModel):
            vocabularies[stage.getOutputCol()] = stage.vocabulary
        elif isinstance(stage, VectorAssembler):
            inputs = stage.getInputCols()
        elif isinstance(stage, LogisticRegressionModel):
            classifier = stage
    terms = [term for column in inputs for term in vocabularies[column]]
    return terms, classifier.coefficients.toArray().tolist()


@st.cache_resource(show_spinner=False)
def _load(model_path: str, windows_jar: str | None):
    from pyspark.sql import SparkSession

    master, memory = _driver_settings()
    builder = (SparkSession.builder
               .appName("YelpSentiment-Dashboard")
               .master(master)
               .config("spark.driver.memory", memory)
               .config("spark.ui.enabled", "false")
               .config("spark.ui.showConsoleProgress", "false")
               # one review at a time: a single partition avoids scheduling several tasks per prediction
               .config("spark.default.parallelism", "1")
               .config("spark.sql.shuffle.partitions", "1"))
    if os.name == "nt":
        temp_dir = ASCII_WORK_DIR / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        # Java options are parsed like a command line where "\" is an escape: use forward slashes.
        builder = (builder.config("spark.local.dir", str(temp_dir))
                   .config("spark.driver.extraJavaOptions", f"-Djava.io.tmpdir={temp_dir.as_posix()}"))
    if windows_jar:
        builder = (builder
                   .config("spark.driver.extraClassPath", windows_jar)
                   .config("spark.hadoop.fs.file.impl", "yelp.dashboard.WindowsLocalFileSystem")
                   .config("spark.hadoop.fs.file.impl.disable.cache", "true"))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    model = _load_pipeline(model_path)
    return spark, model, _explainer(model)


def _windows_file_system(java_home: str) -> str | None:
    """On Windows, build (once) the small Hadoop file system in windows_fs/ that lets Spark read
    local files without Hadoop's native hadoop.dll. Returns the jar path.
    Everything is compiled inside ASCII_WORK_DIR: javac cannot open source files whose path
    contains non-English letters."""
    if os.name != "nt":
        return None
    jar = ASCII_WORK_DIR / "yelp-windows-fs.jar"
    if jar.exists() and jar.stat().st_mtime >= WINDOWS_FS_SOURCE.stat().st_mtime:
        return jar.as_posix()
    import pyspark

    javac = Path(java_home) / "bin" / "javac.exe"
    jar_tool = Path(java_home) / "bin" / "jar.exe"
    if not javac.exists():
        raise SparkUnavailable(Status(False, "A full JDK is needed on Windows",
                                      f"{java_home} has no javac; the Windows file-system adapter is compiled once.",
                                      "Install a JDK 17 (not only a JRE): python scripts/setup_env.py"))
    ASCII_WORK_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ASCII_WORK_DIR) as build:
        build = Path(build)
        source = build / WINDOWS_FS_SOURCE.name
        shutil.copy2(WINDOWS_FS_SOURCE, source)
        hadoop_jars = Path(pyspark.__file__).parent / "jars"
        if not str(hadoop_jars).isascii():           # e.g. a .venv inside the repo: copy the one jar javac needs
            api_jar = next(hadoop_jars.glob("hadoop-client-api-*.jar"))
            shutil.copy2(api_jar, build / api_jar.name)
            hadoop_jars = build
        classes = build / "classes"
        steps = [[str(javac), "-nowarn", "--release", "17", "-cp", str(hadoop_jars / "*"), "-d", str(classes),
                  str(source)],
                 [str(jar_tool), "cf", str(jar), "-C", str(classes), "."]]
        for step in steps:
            done = subprocess.run(step, capture_output=True, text=True, timeout=180)
            if done.returncode != 0:
                raise SparkUnavailable(Status(False, "Could not build the Windows file-system adapter",
                                              (done.stderr or done.stdout)[:240], "Check the JDK installation"))
    return jar.as_posix()


def kept_letter_share(text: str) -> float:
    """Share of letters that survive the Phase 2 cleaner (`[^a-z]` becomes a space)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    kept = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return kept / len(letters)


def _jvm_alive(spark) -> bool:
    """False when the Java process behind a cached session has exited (sleep, crash, killed)."""
    try:
        return not spark.sparkContext._jsc.sc().isStopped()
    except Exception:
        return False


def _discard_session() -> None:
    """Forget a session whose Java process is gone, so the next _load starts a new one.
    PySpark keeps class-level handles to the old gateway; they must be cleared too."""
    from pyspark import SparkContext
    from pyspark.sql import SparkSession

    _load.clear()
    for owner, attrs in ((SparkSession, ("_instantiatedSession", "_activeSession")),
                         (SparkContext, ("_active_spark_context", "_gateway", "_jvm"))):
        for attr in attrs:
            if hasattr(owner, attr):
                setattr(owner, attr, None)


def _run(text: str, model_path: str, windows_jar: str | None):
    spark, model, explainer = _load(model_path, windows_jar)
    if not _jvm_alive(spark):
        _discard_session()
        spark, model, explainer = _load(model_path, windows_jar)
    one_review = spark.createDataFrame([(text,)], ["text"])
    row = model.transform(one_review).select("prediction", "probability", "features").collect()[0]
    return row, explainer


def word_contributions(features, terms: list[str], coefficients: list[float], top_n: int = TOP_N_TERMS) -> dict:
    """Which words / word pairs pushed the decision, and how much?

    Logistic Regression computes   score = intercept + sum_i coefficient_i * x_i,
    P(positive) = 1 / (1 + exp(-score)), where x_i is the TF-IDF value of term i in THIS review.
    So coefficient_i * x_i is exactly the part of the score that term i adds: > 0 pushes towards
    Positive, < 0 towards Negative. Only terms present in the review have x_i > 0 (sparse vector)."""
    items = [(terms[i], float(coefficients[i] * v)) for i, v in zip(features.indices, features.values)]
    return {"positive": sorted([t for t in items if t[1] > 0], key=lambda t: -t[1])[:top_n],
            "negative": sorted([t for t in items if t[1] < 0], key=lambda t: t[1])[:top_n]}


def _predict_spark(text: str) -> SparkResult:
    started = time.perf_counter()
    java_home = _java_home()
    _prepare_environment(java_home)
    windows_jar = _windows_file_system(java_home)
    model_path = str(config.find(MODEL_DIR))
    try:
        try:
            row, (terms, coefficients) = _run(text, model_path, windows_jar)
        except Exception:
            # The Java side can also disappear between the liveness check and the call:
            # start a fresh session once and try again.
            _discard_session()
            row, (terms, coefficients) = _run(text, model_path, windows_jar)
    except Exception as exc:
        raise SparkUnavailable(Status(False, "The Spark model failed to run",
                                      f"{type(exc).__name__}: {str(exc)[:240]}",
                                      "Press Analyze again; if it keeps failing, restart the dashboard "
                                      "and run python scripts/check_setup.py --spark")) from exc
    label = "Positive" if row["prediction"] == 1.0 else "Negative"
    return SparkResult(label, float(row["probability"][1]), time.perf_counter() - started,
                       kept_letter_share(text), ENGINE_SPARK,
                       word_contributions(row["features"], terms, coefficients))


def _predict_exported(text: str) -> SparkResult:
    started = time.perf_counter()
    label, p_positive, contributions = exported_model.predict(text, top_n=TOP_N_TERMS)
    return SparkResult(label, p_positive, time.perf_counter() - started, kept_letter_share(text),
                       ENGINE_EXPORTED, contributions)


def predict(text: str) -> SparkResult:
    """Spark when it can run here; the exported weights ONLY when Spark/Java cannot start."""
    if not spark_status().ready:
        if exported_model.available():
            return _predict_exported(text)
        raise SparkUnavailable(spark_status())
    try:
        return _predict_spark(text)
    except SparkUnavailable:
        if exported_model.available():           # e.g. not enough memory to start Java on a small server
            return _predict_exported(text)
        raise


def predict_many(texts: list[str]) -> list[tuple[str, float]]:
    """Batch prediction in ONE Spark job (05_llm_comparison.ipynb, parity test): [(label, P(positive))]."""
    java_home = _java_home()
    _prepare_environment(java_home)
    spark, model, _ = _load(str(config.find(MODEL_DIR)), _windows_file_system(java_home))
    frame = spark.createDataFrame(list(enumerate(texts)), ["row_id", "text"])
    rows = model.transform(frame).select("row_id", "prediction", "probability").orderBy("row_id").collect()
    return [("Positive" if r["prediction"] == 1.0 else "Negative", float(r["probability"][1])) for r in rows]
