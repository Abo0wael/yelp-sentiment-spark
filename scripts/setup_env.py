"""One-time setup for the Phase 4 dashboard on a new machine.

    python scripts/setup_env.py

1. creates .venv (Python 3.10-3.13)
2. installs dashboard/requirements.txt (Streamlit, PySpark 4.0)
3. makes sure a Java 17 or 21 JDK is available for Spark; if none is found it downloads
   Eclipse Temurin 17 (from api.adoptium.net) into .tools/ (no system-wide install)

Safe to run again: finished steps are skipped.
"""

from __future__ import annotations

import io
import json
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
TOOLS = ROOT / ".tools"


def step(message: str) -> None:
    print(f"\n==> {message}")


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def java_major(java_home: Path) -> int | None:
    exe = java_home / "bin" / ("java.exe" if sys.platform == "win32" else "java")
    if not exe.exists():
        return None
    out = subprocess.run([str(exe), "-version"], capture_output=True, text=True)
    m = re.search(r'version "(\d+)', out.stderr + out.stdout)
    return int(m.group(1)) if m else None


def find_java() -> Path | None:
    import os

    candidates = []
    if os.environ.get("JAVA_HOME"):
        candidates.append(Path(os.environ["JAVA_HOME"]))
    candidates += sorted(TOOLS.glob("jdk-*"), reverse=True)
    java = shutil.which("java")
    if java:
        candidates.append(Path(java).resolve().parents[1])
    for home in candidates:
        if java_major(home) in (17, 21) and (home / "bin" / ("javac.exe" if sys.platform == "win32" else "javac")).exists():
            return home
    return None


def download_jdk() -> Path:
    os_name = {"win32": "windows", "darwin": "mac"}.get(sys.platform, "linux")
    arch = {"amd64": "x64", "x86_64": "x64", "arm64": "aarch64", "aarch64": "aarch64"}.get(platform.machine().lower(), "x64")
    url = f"https://api.adoptium.net/v3/binary/latest/17/ga/{os_name}/{arch}/jdk/hotspot/normal/eclipse"
    print(f"Downloading Eclipse Temurin JDK 17 for {os_name}/{arch} (about 190 MB)...")
    data = urllib.request.urlopen(url, timeout=600).read()
    TOOLS.mkdir(exist_ok=True)
    if data[:2] == b"PK":
        zipfile.ZipFile(io.BytesIO(data)).extractall(TOOLS)
    else:
        tarfile.open(fileobj=io.BytesIO(data)).extractall(TOOLS)
    home = sorted(TOOLS.glob("jdk-*"), reverse=True)[0]
    if (home / "Contents" / "Home").exists():  # macOS bundle layout
        home = home / "Contents" / "Home"
    return home


def main() -> int:
    if sys.version_info < (3, 10) or sys.version_info >= (3, 14):
        print(f"Python {platform.python_version()} found; use Python 3.10 to 3.13.")
        return 1

    step("Virtual environment")
    if venv_python().exists():
        print(f"{VENV} already exists")
    else:
        venv.create(VENV, with_pip=True)
        print(f"created {VENV}")

    step("Python packages")
    subprocess.check_call([str(venv_python()), "-m", "pip", "install", "--upgrade", "pip", "-q"])
    subprocess.check_call([str(venv_python()), "-m", "pip", "install", "-r", str(ROOT / "dashboard" / "requirements.txt")])

    step("Java for Spark")
    home = find_java()
    if home:
        print(f"Java {java_major(home)} found at {home}")
    else:
        home = download_jdk()
        print(f"Java {java_major(home)} installed at {home}")

    step("Done")
    print("Next:\n  1. put the shared yelp_project folder next to this repository (see README, 'Data and model')"
          "\n  2. optional: add GROQ_API_KEY to .streamlit/secrets.toml"
          "\n  3. python scripts/check_setup.py\n  4. python run_dashboard.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
