"""The Spark MLlib model from Phase 3, used exactly like `predict_sentiment()`
in 03_modeling.ipynb (Section 7.3):

    one_review = spark.createDataFrame([(text,)], ["text"])
    result = end_to_end_model.transform(one_review).select("prediction", "probability").first()

The end-to-end PipelineModel saved at `models/sentiment_model` contains the
Phase 2 preprocessing and the final Logistic Regression, so raw text goes in.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import streamlit as st

from core import config

MODEL_DIR = "models/sentiment_model"
WINDOWS_FS_SOURCE = Path(__file__).parent / "windows_fs" / "WindowsLocalFileSystem.java"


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


def status() -> Status:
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
                      f"`{MODEL_DIR}/` from the shared yelp_project folder was not found.",
                      "Copy yelp_project/models/sentiment_model next to the repo, or set YELP_PROJECT_DIR")
    return Status(True, "Spark model ready",
                  f"Logistic Regression pipeline from 03_modeling.ipynb · Java {major}")


@st.cache_resource(show_spinner=False)
def _load(model_path: str, windows_jar: str | None):
    from pyspark.ml import PipelineModel
    from pyspark.sql import SparkSession

    # One review at a time: a single partition avoids scheduling several tasks per
    # prediction (about 1 s per review instead of 6 s on a laptop). The model is unchanged.
    builder = (SparkSession.builder
               .appName("YelpSentiment-Dashboard")
               .master("local[2]")
               .config("spark.driver.memory", "2g")
               .config("spark.ui.enabled", "false")
               .config("spark.default.parallelism", "1")
               .config("spark.sql.shuffle.partitions", "1"))
    if windows_jar:
        builder = (builder
                   .config("spark.driver.extraClassPath", windows_jar)
                   .config("spark.hadoop.fs.file.impl", "yelp.dashboard.WindowsLocalFileSystem")
                   .config("spark.hadoop.fs.file.impl.disable.cache", "true"))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark, PipelineModel.load(model_path)


def _windows_file_system(java_home: str) -> str | None:
    """On Windows, build (once) the small Hadoop file system in windows_fs/ that lets
    Spark read local files without Hadoop's native hadoop.dll. Returns the jar path."""
    if os.name != "nt":
        return None
    source = WINDOWS_FS_SOURCE
    jar = config.REPO_ROOT / ".tools" / "yelp-windows-fs.jar"
    if jar.exists() and jar.stat().st_mtime >= source.stat().st_mtime:
        return jar.as_posix()
    import pyspark

    hadoop_jars = Path(pyspark.__file__).parent / "jars" / "*"
    javac = Path(java_home) / "bin" / "javac.exe"
    jar_tool = Path(java_home) / "bin" / "jar.exe"
    if not javac.exists():
        raise SparkUnavailable(Status(False, "A full JDK is needed on Windows",
                                      f"{java_home} has no javac; the Windows file-system adapter is compiled once.",
                                      "Install a JDK 17 (not only a JRE): python scripts/setup_env.py"))
    with tempfile.TemporaryDirectory() as build:
        steps = [[str(javac), "-nowarn", "--release", "17", "-cp", str(hadoop_jars), "-d", build, str(source)],
                 [str(jar_tool), "cf", str(jar), "-C", build, "."]]
        jar.parent.mkdir(parents=True, exist_ok=True)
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
    spark, model = _load(model_path, windows_jar)
    if not _jvm_alive(spark):
        _discard_session()
        spark, model = _load(model_path, windows_jar)
    one_review = spark.createDataFrame([(text,)], ["text"])
    return model.transform(one_review).select("prediction", "probability").collect()[0]


def predict(text: str) -> SparkResult:
    current = status()
    if not current.ready:
        raise SparkUnavailable(current)
    started = time.perf_counter()
    java_home = _java_home()
    _prepare_environment(java_home)
    windows_jar = _windows_file_system(java_home)
    model_path = str(config.find(MODEL_DIR))
    try:
        try:
            row = _run(text, model_path, windows_jar)
        except Exception:
            # The Java side can also disappear between the liveness check and the call:
            # start a fresh session once and try again.
            _discard_session()
            row = _run(text, model_path, windows_jar)
    except Exception as exc:
        raise SparkUnavailable(Status(False, "The Spark model failed to run",
                                      f"{type(exc).__name__}: {str(exc)[:240]}",
                                      "Press Analyze again; if it keeps failing, restart the dashboard "
                                      "(python run_dashboard.py) and run python scripts/check_setup.py --spark")) from exc
    label = "Positive" if row["prediction"] == 1.0 else "Negative"
    return SparkResult(label, float(row["probability"][1]), time.perf_counter() - started,
                       kept_letter_share(text))
