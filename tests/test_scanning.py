import io
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from PIL import Image

from phishguard.scanning import urlscan_scan


class _Clock:
    def __init__(self) -> None:
        self.now = 0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class UrlscanScanTests(unittest.TestCase):
    def test_scan_can_finish_after_one_minute(self) -> None:
        image_buffer = io.BytesIO()
        Image.new("RGB", (1, 1)).save(image_buffer, format="PNG")

        pending = SimpleNamespace(status_code=404)
        completed = SimpleNamespace(
            status_code=200,
            json=lambda: {"page": {"title": "Example"}, "verdicts": {}},
        )
        screenshot = SimpleNamespace(status_code=200, content=image_buffer.getvalue())
        dom = SimpleNamespace(status_code=404, text="")
        responses = [pending] * 21 + [completed, screenshot, dom]
        clock = _Clock()
        post_response = SimpleNamespace(
            status_code=200, json=lambda: {"uuid": "scan-id"}
        )

        with (
            patch("phishguard.scanning.requests.post", return_value=post_response),
            patch("phishguard.scanning.requests.get", side_effect=responses),
            patch("phishguard.scanning.time.monotonic", side_effect=clock.monotonic),
            patch("phishguard.scanning.time.sleep", side_effect=clock.sleep),
        ):
            result = urlscan_scan("https://example.com", "test-key")

        self.assertEqual(result["report_url"], "https://urlscan.io/result/scan-id/")
        self.assertEqual(result["title"], "Example")


if __name__ == "__main__":
    unittest.main()
