"""Tests for vision-provider routing and account-level quota fallback."""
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


class _SequenceAdapter:
    def __init__(self, adapters):
        self.adapters = iter(adapters)

    def generate(self, *args, **kwargs):
        return next(self.adapters).generate(*args, **kwargs)


class ProviderQuotaTests(unittest.TestCase):
    def test_rpm_limit_is_isolated_per_account(self):
        quota = ProviderQuota()
        self.assertTrue(quota.reserve("provider:account-1", rpm=2))
        self.assertTrue(quota.reserve("provider:account-1", rpm=2))
        self.assertFalse(quota.reserve("provider:account-1", rpm=2))
        self.assertTrue(quota.reserve("provider:account-2", rpm=2))

    def test_rpd_limit_is_isolated_per_account(self):
        quota = ProviderQuota()
        self.assertTrue(quota.reserve("provider:account-1", rpd=1))
        self.assertFalse(quota.reserve("provider:account-1", rpd=1))
        self.assertTrue(quota.reserve("provider:account-2", rpd=1))

    def test_cooldown_is_isolated_per_account(self):
        quota = ProviderQuota()
        quota.rate_limited("provider:account-1", retry_after=60)
        self.assertFalse(quota.reserve("provider:account-1"))
        self.assertTrue(quota.reserve("provider:account-2"))
        quota.clear_cooldown("provider:account-1")
        self.assertTrue(quota.reserve("provider:account-1"))


class VisionFallbackTests(unittest.TestCase):
    def test_rate_limit_rotates_to_next_account_before_next_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "sample.png"
            image.write_bytes(b"fake image bytes")
            first = _Adapter(error=VisionProviderError("rate limit exceeded", 429))
            second = _Adapter(result="Recognized receipt total ₹500")
            groq = _Adapter(result="Groq should not be called")
            configs = {
                "gemini": (True, ["gemini-key-1", "gemini-key-2"], "gemini-model", 15, 500,
                           _SequenceAdapter([first, second])),
                "groq": (True, ["groq-key"], "groq-model", 30, 1000, groq),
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
        self.assertEqual(provider, "gemini")
        self.assertEqual(model, "gemini-model")
        self.assertEqual(first.calls, 1)
        self.assertEqual(second.calls, 1)
        self.assertEqual(groq.calls, 0)
        limited.assert_called_once()
        self.assertTrue(limited.call_args.args[0].startswith("gemini:"))

    def test_all_accounts_are_exhausted_before_next_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "sample.png"
            image.write_bytes(b"fake image bytes")
            gemini_accounts = [
                _Adapter(error=VisionProviderError("rate limit exceeded", 429)),
                _Adapter(error=VisionProviderError("quota exceeded per day", 429)),
                _Adapter(error=VisionProviderError("rate limit exceeded", 429)),
            ]
            groq_first = _Adapter(error=VisionProviderError("rate limit exceeded", 429))
            groq_second = _Adapter(result="Groq fallback succeeded")
            configs = {
                "gemini": (True, ["g1", "g2", "g3"], "gemini-model", 15, 500,
                           _SequenceAdapter(gemini_accounts)),
                "groq": (True, ["r1", "r2"], "groq-model", 30, 1000,
                         _SequenceAdapter([groq_first, groq_second])),
            }
            with (
                patch("vision.manager.settings.VISION_PROVIDER_ORDER", "gemini,groq,openrouter,ollama"),
                patch("vision.manager.settings.VISION_REQUEST_TIMEOUT_SECONDS", 5),
                patch("vision.manager._provider_config", side_effect=lambda name: configs.get(name)),
                patch.object(quota_tracker, "reserve", return_value=True),
                patch.object(quota_tracker, "rate_limited") as limited,
                patch.object(quota_tracker, "clear_cooldown"),
            ):
                text, provider, model = extract_vision_text(str(image))

        self.assertEqual(text, "Groq fallback succeeded")
        self.assertEqual(provider, "groq")
        self.assertEqual(model, "groq-model")
        self.assertEqual([adapter.calls for adapter in gemini_accounts], [1, 1, 1])
        self.assertEqual(groq_first.calls, 1)
        self.assertEqual(groq_second.calls, 1)
        self.assertEqual(limited.call_count, 4)

    def test_local_quota_exhaustion_skips_only_current_account(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "sample.png"
            image.write_bytes(b"fake image bytes")
            first = _Adapter(result="Should not be called")
            second = _Adapter(result="Second account succeeded")
            configs = {
                "gemini": (True, ["key-1", "key-2"], "gemini-model", 1, 10,
                           _SequenceAdapter([first, second])),
            }
            with (
                patch("vision.manager.settings.VISION_PROVIDER_ORDER", "gemini"),
                patch("vision.manager.settings.VISION_REQUEST_TIMEOUT_SECONDS", 5),
                patch("vision.manager._provider_config", side_effect=lambda name: configs.get(name)),
                patch.object(quota_tracker, "reserve", side_effect=[False, True]),
                patch.object(quota_tracker, "clear_cooldown"),
            ):
                text, provider, model = extract_vision_text(str(image))

        self.assertEqual(text, "Second account succeeded")
        self.assertEqual(provider, "gemini")
        self.assertEqual(first.calls, 0)
        self.assertEqual(second.calls, 1)

    def test_authentication_failure_rotates_account(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "sample.png"
            image.write_bytes(b"fake image bytes")
            first = _Adapter(error=VisionProviderError("invalid API key", 401))
            second = _Adapter(result="Authenticated with second account")
            configs = {
                "gemini": (True, ["key-1", "key-2"], "gemini-model", 15, 500,
                           _SequenceAdapter([first, second])),
            }
            with (
                patch("vision.manager.settings.VISION_PROVIDER_ORDER", "gemini"),
                patch("vision.manager.settings.VISION_REQUEST_TIMEOUT_SECONDS", 5),
                patch("vision.manager._provider_config", side_effect=lambda name: configs.get(name)),
                patch.object(quota_tracker, "reserve", return_value=True),
                patch.object(quota_tracker, "clear_cooldown"),
            ):
                text, provider, _ = extract_vision_text(str(image))

        self.assertEqual(text, "Authenticated with second account")
        self.assertEqual(provider, "gemini")
        self.assertEqual(first.calls, 1)
        self.assertEqual(second.calls, 1)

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
