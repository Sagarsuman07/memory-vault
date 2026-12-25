import json
import unittest
from unittest.mock import patch

from memory.gemini_summary import _api_keys, _parse_response
from config.settings import settings


class GeminiSummaryResponseTests(unittest.TestCase):
    def test_allowed_response_requires_title_and_summary(self):
        response = type(
            "Response",
            (),
            {
                "text": json.dumps(
                    {
                        "safety_status": "ALLOW",
                        "safety_reason": "",
                        "title": "Project Meeting",
                        "summary": "Notes about the project meeting.",
                    }
                )
            },
        )()
        result = _parse_response(response)
        self.assertEqual(result["safety_status"], "ALLOW")
        self.assertEqual(result["title"], "Project Meeting")
        self.assertEqual(result["summary"], "Notes about the project meeting.")

    def test_blocked_response_never_returns_a_summary(self):
        response = type(
            "Response",
            (),
            {
                "text": json.dumps(
                    {
                        "safety_status": "BLOCK",
                        "safety_reason": "Contains gambling-related content.",
                        "title": "",
                        "summary": "",
                    }
                )
            },
        )()
        result = _parse_response(response)
        self.assertEqual(result["safety_status"], "BLOCK")
        self.assertEqual(result["title"], "")
        self.assertEqual(result["summary"], "")

    def test_invalid_safety_status_is_rejected(self):
        response = type(
            "Response",
            (),
            {
                "text": json.dumps(
                    {
                        "safety_status": "MAYBE",
                        "safety_reason": "",
                        "title": "Title",
                        "summary": "Summary",
                    }
                )
            },
        )()
        with self.assertRaises(ValueError):
            _parse_response(response)

    def test_empty_summary_is_rejected(self):
        response = type(
            "Response",
            (),
            {
                "text": json.dumps(
                    {
                        "safety_status": "ALLOW",
                        "safety_reason": "",
                        "title": "Title",
                        "summary": "",
                    }
                )
            },
        )()
        with self.assertRaises(ValueError):
            _parse_response(response)

    def test_api_keys_are_split_trimmed_and_deduplicated(self):
        with patch.object(settings, "GEMINI_SUMMARY_API_KEYS", " key-one, key-two,key-one ,,"):
            self.assertEqual(_api_keys(), ["key-one", "key-two"])


if __name__ == "__main__":
    unittest.main()
