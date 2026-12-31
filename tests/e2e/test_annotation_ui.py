"""The local annotation UI exports a complete, explicitly unverified review."""

import json
import os
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]


def test_annotation_export_in_browser(tmp_path):
    with sync_playwright() as playwright:
        channel = os.environ.get("MATHRANK_BROWSER_CHANNEL")
        try:
            browser = playwright.chromium.launch(channel=channel, headless=True)
        except PlaywrightError as exc:
            if channel or "Executable doesn't exist" not in str(exc):
                raise
            browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        page.goto((ROOT / "docs/annotation.html").as_uri())
        page.locator("#queue").set_input_files(ROOT / "data/annotation/pilot_v0.json")
        page.locator("#reviewer").fill("browser_fixture")
        for index in range(36):
            expect(page.locator("#progress")).to_contain_text(f"Pair {index + 1}/36")
            page.get_by_label("Equivalent", exact=True).check()
            page.get_by_label("Same", exact=True).check()
            page.locator("#reason").fill("Browser fixture only; not an expert judgment")
            page.get_by_role("button", name="Save and next").click()
        with page.expect_download() as download_info:
            page.get_by_role("button", name="Export review JSON").click()
        target = tmp_path / "review.json"
        download_info.value.save_as(target)
        review = json.loads(target.read_text(encoding="utf-8"))
        assert review["queue_version"] == "pilot-v0"
        assert len(review["reviews"]) == 36
        browser.close()
