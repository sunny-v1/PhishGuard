"""PhishTank lookups and remote urlscan.io sandbox integration."""

from __future__ import annotations

import io
import time
from html.parser import HTMLParser

import requests
from PIL import Image

from .config import (
    HTTP_TIMEOUT_S, PHISHTANK_ENDPOINT, URLSCAN_DOM, URLSCAN_MAX_WAIT_S,
    URLSCAN_RESULT, URLSCAN_SCREENSHOT, URLSCAN_SUBMIT,
)
from .secrets import get_secret

# =============================================================================
# Threat intelligence & sandbox: PhishTank and urlscan.io
# =============================================================================

def check_phishtank(url: str) -> dict:
    """Ask PhishTank whether `url` is a known phishing URL.

    Returns {"status": verified_phish | in_database | not_found | unavailable,
             "message": str, "detail_url": str | None}.
    Works without a key but is heavily rate-limited; set PHISHTANK_APP_KEY to help.
    """
    data = {"url": url, "format": "json"}
    app_key = get_secret("PHISHTANK_APP_KEY")
    if app_key:
        data["app_key"] = app_key
    try:
        resp = requests.post(PHISHTANK_ENDPOINT, data=data, timeout=HTTP_TIMEOUT_S,
                             headers={"User-Agent": "phishtank/phishguard-local"})
        if resp.status_code in (403, 429, 509):
            return {"status": "unavailable", "message": "PhishTank rate limit reached",
                    "detail_url": None}
        resp.raise_for_status()
        results = resp.json().get("results", {})
    except (requests.RequestException, ValueError) as exc:
        return {"status": "unavailable", "message": f"PhishTank lookup failed ({type(exc).__name__})",
                "detail_url": None}

    detail = results.get("phish_detail_page")
    if results.get("in_database") and results.get("verified") and results.get("valid", True):
        return {"status": "verified_phish", "message": "PhishTank flagged URL as verified threat",
                "detail_url": detail}
    if results.get("in_database"):
        return {"status": "in_database",
                "message": "PhishTank has a report for this URL (not yet verified)",
                "detail_url": detail}
    return {"status": "not_found",
            "message": "PhishTank has no record of this URL (not proof it is safe)",
            "detail_url": None}



class ScanUnavailable(Exception):
    """Raised when urlscan.io cannot provide a screenshot; triggers the fallback."""


class _VisibleTextExtractor(HTMLParser):
    """Collect visible text and the <title> from HTML, skipping scripts/styles."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg") and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        text = data.strip()
        if not text or self._skip:
            return
        if self._in_title:
            self.title += text
        else:
            self.parts.append(text)


def urlscan_scan(url: str, api_key: str) -> dict:
    """Submit `url` to urlscan.io, poll until done, return screenshot + text.

    Returns {"image": PIL.Image, "title": str, "text": str,
             "malicious": bool, "report_url": str}.
    Raises ScanUnavailable with a user-friendly reason on any failure.
    """
    headers = {"API-Key": api_key, "Content-Type": "application/json"}
    try:
        resp = requests.post(URLSCAN_SUBMIT, headers=headers, timeout=HTTP_TIMEOUT_S,
                             json={"url": url, "visibility": "unlisted"})
    except requests.RequestException as exc:
        raise ScanUnavailable(f"Could not reach urlscan.io ({type(exc).__name__}).") from exc
    if resp.status_code == 429:
        raise ScanUnavailable("urlscan.io rate limit reached.")
    if resp.status_code in (401, 403):
        raise ScanUnavailable("urlscan.io rejected the API key.")
    if resp.status_code != 200:
        try:
            reason = resp.json().get("message") or resp.json().get("description")
        except ValueError:
            reason = None
        raise ScanUnavailable(f"urlscan.io refused the scan: {reason or resp.status_code}.")

    uuid = resp.json()["uuid"]
    report_url = f"https://urlscan.io/result/{uuid}/"
    deadline = time.monotonic() + URLSCAN_MAX_WAIT_S
    time.sleep(min(10, max(0, deadline - time.monotonic())))

    # Poll the result endpoint: 404 means "still running".
    result = None
    while time.monotonic() < deadline:
        try:
            r = requests.get(URLSCAN_RESULT.format(uuid=uuid), timeout=HTTP_TIMEOUT_S)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            result = r.json()
            break
        if r is not None and r.status_code == 410:
            raise ScanUnavailable("urlscan.io could not load the page (site offline?).")
        time.sleep(3)
    if result is None:
        wait_minutes = URLSCAN_MAX_WAIT_S // 60
        raise ScanUnavailable(
            f"urlscan.io scan timed out after {wait_minutes} minutes. "
            f"[Check the report]({report_url})."
        )

    # Screenshot (may lag the result by a second or two).
    image = None
    for _ in range(3):
        try:
            s = requests.get(URLSCAN_SCREENSHOT.format(uuid=uuid), timeout=HTTP_TIMEOUT_S)
            if s.status_code == 200:
                image = Image.open(io.BytesIO(s.content)).convert("RGB")
                break
        except (requests.RequestException, OSError):
            pass
        time.sleep(2)
    if image is None:
        raise ScanUnavailable("urlscan.io produced no screenshot (site may be offline).")

    # Rendered DOM -> visible text.
    extractor = _VisibleTextExtractor()
    try:
        d = requests.get(URLSCAN_DOM.format(uuid=uuid), timeout=HTTP_TIMEOUT_S)
        if d.status_code == 200:
            extractor.feed(d.text)
    except requests.RequestException:
        pass

    page = result.get("page", {}) or {}
    verdict = (result.get("verdicts", {}) or {}).get("overall", {}) or {}
    return {
        "image": image,
        "title": page.get("title") or extractor.title,
        "text": " ".join(extractor.parts)[:5000],
        "malicious": bool(verdict.get("malicious")),
        "report_url": report_url,
        "final_url": page.get("url", ""),
    }


