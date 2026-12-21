"""Drives the interface of a running server in a real browser.

Skipped unless ADIE_BROWSER_URL points to a server in demo mode. CI runs it on the Docker image.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

URL = os.environ.get("ADIE_BROWSER_URL", "").rstrip("/")
pytestmark = pytest.mark.skipif(not URL, reason="ADIE_BROWSER_URL is not set")

DESKTOP = {"width": 1440, "height": 900}
PHONE = {"width": 390, "height": 844}


@pytest.fixture(params=[DESKTOP, PHONE], ids=["desktop", "phone"])
def page(request: pytest.FixtureRequest) -> Iterator:
    """A page that fails the test if the browser reports any error."""
    problems: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport=request.param)
        page.set_default_timeout(30_000)
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
        yield page
        browser.close()
    assert problems == []


def fits(page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def panel(page, name: str) -> None:
    page.locator(".menu:visible").get_by_role("button", name=name).click()
    expect(page.locator(".drawer:visible h2").first).to_have_text(name)


def faster(page) -> None:
    page.locator(".transport:visible").get_by_role("button", name="4×").click()


def test_person_reviews_plan_then_mission_replays_identically(page) -> None:
    page.goto(URL)
    review = page.get_by_role("button", name="Review plan")
    status = page.locator(".transport:visible output")
    expect(review).to_be_visible(timeout=30_000)
    expect(status).to_have_text("Waiting for approval")
    expect(page.locator(".drawer")).to_have_count(0)  # nothing covers the graph at first
    assert fits(page)

    faster(page)
    for _ in range(4):  # one decision per epoch, each may ask
        review.or_(status.filter(has_text="Step 24 of 24")).first.wait_for(timeout=60_000)
        if not review.is_visible():
            break
        review.click()
        page.get_by_role("button", name="Approve plan").click()
        expect(page.locator(".drawer")).to_have_count(0)
    expect(status).to_have_text("Step 24 of 24", timeout=60_000)

    for name in ("Legend", "Decision", "Agents", "Numbers", "Setup"):
        panel(page, name)
    page.get_by_role("button", name="Verify replay").click()
    expect(page.get_by_text("Identical trace on a second execution")).to_be_visible(timeout=30_000)
    page.keyboard.press("Escape")
    expect(page.locator(".drawer")).to_have_count(0)


def test_audit_shows_where_an_attack_spreads(page) -> None:
    page.goto(URL)
    page.get_by_role("button", name="Review plan").wait_for()
    panel(page, "Audit")
    exposed = page.locator(".audit tbody .link")
    expect(exposed.first).to_be_visible(timeout=60_000)
    exposed.first.click()
    expect(page.get_by_text("If an attack starts on")).to_be_visible()
    for entry in page.locator(".menu:visible button").all():
        box = entry.bounding_box()
        assert box["x"] + box["width"] <= page.viewport_size["width"]


def test_strategies_are_compared_side_by_side(page) -> None:
    page.goto(f"{URL}/#compare")
    expect(page.locator(".arena .graph svg")).to_have_count(4, timeout=60_000)
    faster(page)
    expect(page.locator(".transport:visible output")).to_have_text("Step 24 of 24", timeout=90_000)
    panel(page, "Numbers")
    expect(page.locator(".drawer tbody tr")).to_have_count(4)
    assert fits(page)


def test_research_page_says_that_no_language_model_took_part(page) -> None:
    page.goto(f"{URL}/#research")
    expect(page.get_by_text("No language model took part.")).to_be_visible()
    # The rows arrive with the data, after the fixed text: wait for them.
    expect(page.locator(".rank-row").first).to_be_visible()
    assert fits(page)
