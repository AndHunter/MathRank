"""Browser test against real HTTP and versioned indexes, without research data."""

from __future__ import annotations

import copy
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest
import yaml
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from src.serving.config import ROOT, load_settings


@pytest.fixture(scope="module")
def demo_url(tmp_path_factory):
    work = tmp_path_factory.mktemp("demo-ui")
    values = copy.deepcopy(load_settings().values)
    values["corpus"]["path"] = str(ROOT / "data/demo/problems_v1.jsonl")
    values["index"]["root"] = str(work / "indices")
    config = work / "production.yaml"
    config.write_text(yaml.safe_dump(values), encoding="utf-8")
    env = os.environ.copy()
    env["MATHRANK_CONFIG"] = str(config)
    env["PYTHONHASHSEED"] = "0"
    subprocess.run(
        [sys.executable, "scripts/build_index.py", "--config", str(config)],
        cwd=ROOT,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-access-log",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            if process.poll() is not None:
                raise RuntimeError("Demo server exited before readiness")
            try:
                with urlopen(url + "/ready", timeout=1) as response:
                    if response.status == 200:
                        break
            except URLError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Demo server did not become ready")
        yield url
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def test_demo_search_compare_and_latex(demo_url):
    with sync_playwright() as playwright:
        channel = os.environ.get("MATHRANK_BROWSER_CHANNEL")
        try:
            browser = playwright.chromium.launch(channel=channel, headless=True)
        except PlaywrightError as exc:
            if channel or "Executable doesn't exist" not in str(exc):
                raise
            # Local Windows machines may have Chrome but no Playwright bundle.
            browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(
            viewport={"width": 1440, "height": 1100}, device_scale_factor=1
        )
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(demo_url, wait_until="networkidle")
        assert page.title() == "MathRank · Mathematical problem search"
        assert page.locator("#status-chip").inner_text() == "Ready"
        assert page.locator("#method option:not([disabled])").count() == 2
        page.get_by_role("button", name="Quadratic equation").click()
        assert page.locator("#math-preview .katex").count() == 1
        page.get_by_role("button", name="Search problems").click()
        page.locator(".method-group .result-card").first.wait_for(timeout=15000)
        assert page.locator(".method-group").count() == 1
        assert page.locator(".result-card").count() == 5
        assert "ms" in page.locator(".method-meta").first.inner_text()
        assert page.locator(".result-card .katex").count() > 0
        page.locator("#compare").check()
        page.get_by_role("button", name="Search problems").click()
        page.wait_for_function(
            "document.querySelectorAll('.method-group').length === 2"
        )
        assert page.locator(".result-card").count() == 10
        assert "2 of 2 methods returned results" in page.locator("#status").inner_text()
        assert not errors
        if os.environ.get("MATHRANK_CAPTURE_SCREENSHOT") == "1":
            path = Path(ROOT) / "docs" / "assets" / "demo.png"
            page.screenshot(path=str(path), full_page=True)
        browser.close()
