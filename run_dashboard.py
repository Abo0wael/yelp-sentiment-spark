"""Start the Phase 4 dashboard.

    python run_dashboard.py                 # http://localhost:8501
    python run_dashboard.py --server.port 8601

Uses the project's .venv when it exists (create it with `python scripts/setup_env.py`).
Java for the Spark mode is found automatically (JAVA_HOME, .tools/jdk-*, or PATH).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def venv_python() -> Path | None:
    candidates = [ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"]
    return next((p for p in candidates if p.exists()), None)


def has_streamlit() -> bool:
    import importlib.util
    return importlib.util.find_spec("streamlit") is not None


def main() -> int:
    python = venv_python()
    if python is None:
        if has_streamlit():          # e.g. the conda environment yelp-dash: use the current Python
            os.chdir(ROOT)
            return subprocess.call([sys.executable, "-m", "streamlit", "run", "dashboard/app.py", *sys.argv[1:]])
        print("No .venv found and Streamlit is not installed here. Run:  python scripts/setup_env.py")
        return 1
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        return subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT)
    # inside the venv: run Streamlit from the repository root so .streamlit/config.toml applies
    os.chdir(ROOT)
    command = [sys.executable, "-m", "streamlit", "run", "dashboard/app.py", *sys.argv[1:]]
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())
