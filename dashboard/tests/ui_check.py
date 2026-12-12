"""
End-to-end UI check of the dashboard with a headless browser (Playwright + Chromium).

  1. starts `streamlit run dashboard/app.py` from the repository root (as a user would),
  2. opens every page at 1440 px, moves the Overview filters,
  3. runs every example chip in all three Try It modes,
  4. repeats the four pages at 768 px (narrow screen),
  5. saves screenshots to docs/screenshots/_scratch/ (git-ignored; the README screenshots are never touched),
  6. fails on a Python exception box, a failure card, or a traceback in the server log.

The browser asks for reduced motion: the pages are scroll-animated, and with reduced motion the
design shows its final, static layout, which is what a full-page screenshot can capture.

Run from the repository root (yelp-dash environment):
    python -m playwright install chromium      # once
    python dashboard/tests/ui_check.py
"""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
SHOTS = REPO / "docs" / "screenshots" / "_scratch"
PORT = 8599
URL = f"http://localhost:{PORT}"
PAGES = {"overview": "", "model_results": "model-results", "try_it": "try-it", "about": "about"}
MODES = {"Spark Model (English)": "spark", "LLM – Multilingual": "llm", "Compare Both": "compare"}
CHIPS = {"English": "english", "Not good": "not_good", "Sarcasm": "sarcasm", "Français": "french",
         "中文": "chinese", "العربية": "arabic", "Franco": "franco", "Random review": "random_review"}
# texts that only appear when something is broken (failure cards of the Try It page)
FAILURE_TEXTS = ["failed to run", "Could not build", "is not installed", "was not found", "key was rejected"]

problems, notes = [], []


def start_server(log_file):
    command = [sys.executable, "-m", "streamlit", "run", "dashboard/app.py", "--server.port", str(PORT),
               "--server.headless", "true"]
    server = subprocess.Popen(command, cwd=REPO, stdout=log_file, stderr=subprocess.STDOUT)
    for _ in range(90):
        try:
            if urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2).read() == b"ok":
                return server
        except OSError:
            time.sleep(1)
    server.terminate()
    raise RuntimeError("Streamlit did not start")


def idle(page, timeout_s=150):
    """Wait until Streamlit finished running the script (the app exposes its state as an attribute)."""
    page.wait_for_timeout(700)
    try:
        # the attribute must EXIST and say notRunning: right after a navigation the app is not mounted yet
        page.wait_for_function("(() => { const app = document.querySelector('[data-testid=\"stApp\"]');"
                               " return !!app && app.getAttribute('data-test-script-state') === 'notRunning'"
                               " && !!document.querySelector('[data-testid=\"stMain\"] [data-testid=\"stVerticalBlock\"]'); })()",
                               timeout=timeout_s * 1000)
    except Exception:
        problems.append(f"timeout: still running after {timeout_s} s")
    page.wait_for_timeout(900)


def check(page, where):
    boxes = page.locator('[data-testid="stException"]')
    for i in range(boxes.count()):
        problems.append(f"{where}: Python exception: {boxes.nth(i).inner_text()[:200]}")
    body = page.locator("[data-testid='stMain']").inner_text()
    for text in FAILURE_TEXTS:
        if text in body:
            problems.append(f"{where}: failure card ({text})")
    for warning in page.locator(".r-warn").all():
        notes.append(f"{where}: warning: {warning.inner_text()[:110]}")


def shot(page, name, width=1440):
    """Full-page screenshot: Streamlit scrolls inside stMain, so the window is made as tall as the content."""
    height = page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
    page.set_viewport_size({"width": width, "height": max(900, int(height))})
    page.wait_for_timeout(900)
    page.screenshot(path=str(SHOTS / f"{name}.png"), full_page=True)
    page.set_viewport_size({"width": width, "height": 900})
    print("  saved", f"docs/screenshots/_scratch/{name}.png")


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    for old in SHOTS.glob("*.png"):
        old.unlink()
    log_path = SHOTS / "server_log.txt"
    with open(log_path, "w", encoding="utf-8") as log_file:
        server = start_server(log_file)
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")

                print("Overview")
                page.goto(URL + "/")
                idle(page)
                check(page, "Overview")
                shot(page, "01_overview")
                page.locator(".st-key-filters input[type='range']").first.focus()
                for _ in range(10):                         # start year 2005 -> 2015
                    page.keyboard.press("ArrowRight")
                idle(page)
                states = page.locator(".st-key-filters [data-testid='stMultiSelect'] input").first
                for state in ["PA", "FL", "LA"]:
                    states.click()
                    states.fill(state)
                    page.keyboard.press("Enter")
                    idle(page)
                page.keyboard.press("Escape")
                page.locator(".st-key-filters [data-testid='stSelectbox']").first.click()
                page.keyboard.type("Fast Food")
                page.keyboard.press("Enter")
                idle(page)
                check(page, "Overview (filtered)")
                shot(page, "02_overview_filtered")

                for name, slug in [("03_model_results", "model-results"), ("04_about", "about")]:
                    print(name)
                    page.goto(f"{URL}/{slug}")
                    idle(page)
                    check(page, name)
                    shot(page, name)

                print("Try It Yourself")
                page.goto(f"{URL}/try-it")
                idle(page)
                for m, (mode_label, mode_name) in enumerate(MODES.items()):
                    page.locator(".st-key-mode-wrap button", has_text=mode_label).first.click()
                    idle(page)
                    for c, (chip, chip_name) in enumerate(CHIPS.items(), start=1):
                        page.locator(".st-key-examples button", has_text=chip).first.click()
                        idle(page)
                        page.locator(".st-key-analyze button").first.click()
                        idle(page, 240)
                        page.keyboard.press("Escape")            # close the result pop-up if it is open
                        page.wait_for_timeout(400)
                        check(page, f"Try It / {mode_name} / {chip}")
                        shot(page, f"1{m}_{mode_name}_{c:02d}_{chip_name}")

                print("Narrow screen (768 px)")
                page.set_viewport_size({"width": 768, "height": 900})
                for name, slug in PAGES.items():
                    page.goto(f"{URL}/{slug}")
                    idle(page)
                    check(page, f"768px / {name}")
                    overflow = page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollWidth"
                                             " - document.querySelector('[data-testid=\"stMain\"]').clientWidth")
                    if overflow > 4:
                        problems.append(f"768px / {name}: content is {overflow}px wider than the screen")
                    shot(page, f"20_narrow_{name}", width=768)
                browser.close()
        finally:
            server.terminate()
            server.wait(timeout=20)

    log = log_path.read_text(encoding="utf-8", errors="replace")
    # On Windows, asyncio logs a harmless ConnectionResetError (10054) when the browser disconnects.
    real = [block for block in log.split("Traceback")[1:] if "ConnectionResetError" not in block]
    if real:
        problems.append(f"{len(real)} traceback(s) in docs/screenshots/_scratch/server_log.txt")

    print("\nNotes (expected warnings):")
    for note in notes:
        print("  -", note)
    print("\nProblems:", "none" if not problems else "")
    for problem in problems:
        print("  -", problem)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
