"""Tests for vision-provider routing and shared quota protection."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vision.manager import extract_vision_text
from vision.providers import VisionProviderError
from vision.quota import ProviderQuota, quota_tracker


class _Adapter:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result, {}


class ProviderQuotaTests(unittest.TestCase):
    def test_rpm_limit_is_shared_and_thread_safe_gate(self):
        quota = ProviderQuota()
        self.assertTrue(quota.reserve("provider", rpm=2))
        self.assertTrue(quota.reserve("provider", rpm=2))
        self.assertFalse(quota.reserve("provider", rpm=2))

    def test_rpd_limit_is_enforced(self):
        quota = ProviderQuota()
        self.assertTrue(quota.reserve("provider", rpd=1))
        self.assertFalse(quota.reserve("provider", rpd=1))

    def test_cooldown_blocks_requests(self):
        quota = ProviderQuota()
        quota.rate_limited("provider", retry_after=60)
        self.assertFalse(quota.reserve("provider"))
        quota.clear_cooldown("provider")
        self.assertTrue(quota.reserve("provider"))


class VisionFallbackTests(unittest.TestCase):
    def test_rate_limited_primary_falls_back_to_next_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "sample.png"
            image.write_bytes(b"fake image bytes")
            primary = _Adapter(error=VisionProviderError("rate limit exceeded", 429))
            fallback = _Adapter(result="Recognized receipt total ₹500")
            configs = {
                "gemini": (True, ["key-a"], "gemini-model", 15, 500, primary),
                "groq": (True, ["key-b"], "groq-model", 30, 1000, fallback),
            }
            with (
                patch("vision.manager.settings.VISION_PROVIDER_ORDER", "gemini,groq"),
                patch("vision.manager.settings.VISION_REQUEST_TIMEOUT_SECONDS", 5),
                patch("vision.manager._provider_config", side_effect=lambda name: configs.get(name)),
                patch.object(quota_tracker, "reserve", return_value=True),
                patch.object(quota_tracker, "rate_limited") as limited,
                patch.object(quota_tracker, "clear_cooldown"),
            ):
                text, provider, model = extract_vision_text(str(image))

        self.assertEqual(text, "Recognized receipt total ₹500")
        self.assertEqual(provider, "groq")
        self.assertEqual(model, "groq-model")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 1)
        limited.assert_called_once()

    def test_disabled_or_missing_provider_config_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "sample.png"
            image.write_bytes(b"fake image bytes")
            with (
                patch("vision.manager.settings.VISION_PROVIDER_ORDER", "gemini"),
                patch("vision.manager.settings.VISION_REQUEST_TIMEOUT_SECONDS", 5),
                patch("vision.manager._provider_config", return_value=(False, [], "", 0, 0, None)),
            ):
                with self.assertRaisesRegex(VisionProviderError, "No configured vision provider"):
                    extract_vision_text(str(image))


if __name__ == "__main__":
    unittest.main()
