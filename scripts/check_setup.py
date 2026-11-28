"""Check what the dashboard can use on this machine.

    python scripts/check_setup.py            # quick checks, no network, no Spark start
    python scripts/check_setup.py --spark    # also load the real model and classify one review
    python scripts/check_setup.py --groq     # also call the Groq API with the configured key

Run it with the project's virtual environment (.venv); it re-launches itself there if needed.
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "dashboard"


def ensure_venv() -> None:
    for py in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if py.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
            sys.exit(subprocess.call([str(py), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))


def line(ok: bool | None, name: str, detail: str) -> None:
    mark = {True: "OK  ", False: "MISS", None: "INFO"}[ok]
    print(f"[{mark}] {name:28s} {detail}")


def main() -> int:
    ensure_venv()
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(DASH))
    import os

    os.chdir(ROOT)
    from core import config, data
    from engines import llm, spark_model

    print(f"Python {sys.version.split()[0]} at {sys.executable}\n")
    for name, table in data.sources().items():
        ok = {"live": True, "recorded": None, "missing": False}[table.source]
        line(ok, f"dashboard_data/{name}", table.detail)
    from core import examples

    reviews = examples.reviews_summary()
    line(bool(reviews) or None, "reviews_clean.parquet", reviews or "optional: Random review uses demo sentences")

    s = spark_model.status()
    line(s.ready, "Spark model", s.detail if s.ready else f"{s.title}. {s.fix}")
    g = llm.status()
    line(g.ready, "Groq LLM", g.detail if g.ready else f"{g.title}. {g.fix}")

    if "--spark" in sys.argv and s.ready:
        print("\nLoading the Spark model (first start takes a while)...")
        for text in ["The food was cold and the waiter was rude. Never coming back.",
                     "Absolutely loved it! Best tacos in town and super friendly staff."]:
            r = spark_model.predict(text)
            print(f"  {r.label:8s} P(positive)={r.p_positive:.2f}  {r.seconds:.2f}s  <- {text}")
        print("  Notebook reference (03_modeling.ipynb, 7.3): 0.02 and 0.98")

    if "--groq" in sys.argv and g.ready:
        import requests

        key = config.setting("GROQ_API_KEY")
        base = (config.setting("GROQ_BASE_URL") or llm.DEFAULT_BASE_URL).rstrip("/")
        resp = requests.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
        if resp.status_code != 200:
            line(False, "Groq models", f"HTTP {resp.status_code}")
        else:
            available = {m["id"] for m in resp.json().get("data", [])}
            for model in llm.models():
                line(model in available, f"  {model}", "available" if model in available else "not offered by Groq")
        try:
            r = llm.classify("Le service était excellent et les plats délicieux.")
            print(f"  {r.label} ({r.confidence:.0%}), {r.language}, answered by {r.model} in {r.seconds:.2f}s")
        except (llm.LLMUnavailable, llm.LLMFailed) as exc:
            print("  Groq call failed:", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
