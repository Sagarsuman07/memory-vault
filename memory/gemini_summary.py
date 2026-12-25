"""Single-call Gemini content-safety evaluation and memory summarization."""

import json
import math
import re
from urllib.parse import quote, urlencode

from config.settings import settings
from prompts.summary import COMBINED_SUMMARY_PROMPT
from vision.providers import _post_json


class GeminiSummaryError(RuntimeError):
    """Raised when Gemini cannot produce a valid safety/summary response."""


def _api_keys() -> list[str]:
    raw = settings.VISION_GEMINI_API_KEYS or ""
    return list(dict.fromkeys(
        key.strip()
        for key in raw.replace("\\n", ",").split(",")
        if key.strip()
    ))


def _status_code(error: Exception) -> int | None:
    for candidate in (
        getattr(error, "status_code", None),
        getattr(error, "code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        try:
            if candidate is not None:
                return int(candidate)
        except (TypeError, ValueError):
            continue
    match = re.search(r"\\b(400|401|403|408|429|500|502|503|504)\\b", str(error))
    return int(match.group(1)) if match else None


def _parse_response(data: dict) -> dict[str, str]:
    try:
        parts = data["candidates"][0]["content"]["parts"]
        raw = "\\n".join(
            part.get("text", "") for part in parts if part.get("text")
        ).strip()
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Gemini returned no usable text candidate.") from error

    if not raw:
        raise ValueError("Gemini returned an empty response.")

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Gemini returned invalid JSON.") from error

    if not isinstance(result, dict):
        raise ValueError("Gemini response must be a JSON object.")

    status = str(result.get("safety_status", "")).strip().upper()
    if status not in {"ALLOW", "BLOCK"}:
        raise ValueError("Gemini returned an invalid safety status.")

    reason = result.get("safety_reason", "")
    title = result.get("title", "")
    summary = result.get("summary", "")
    if not all(isinstance(value, str) for value in (reason, title, summary)):
        raise ValueError("Gemini response fields must be strings.")

    if status == "BLOCK":
        return {
            "safety_status": "BLOCK",
            "safety_reason": reason.strip(),
            "title": "",
            "summary": "",
        }

    if not title.strip() or not summary.strip():
        raise ValueError("Gemini returned an empty title or summary.")

    return {
        "safety_status": "ALLOW",
        "safety_reason": reason.strip(),
        "title": title.strip(),
        "summary": summary.strip(),
    }


def generate_summary_with_safety(extracted_text: str) -> dict[str, str]:
    """Evaluate safety and summarize the complete text in one Gemini request."""
    if not isinstance(extracted_text, str) or not extracted_text.strip():
        raise ValueError("No extracted content is available for summarization.")

    if not settings.VISION_GEMINI_ENABLED:
        raise GeminiSummaryError(
            "Gemini is disabled. Set VISION_GEMINI_ENABLED=true to generate summaries."
        )

    keys = _api_keys()
    if not keys:
        raise GeminiSummaryError(
            "VISION_GEMINI_API_KEYS is not configured. Add one or more comma-separated API keys."
        )

    # Local conservative estimate avoids a separate token-count API request.
    # This is an estimate, not Google's exact tokenizer.
    estimated_tokens = math.ceil(len(extracted_text) / 3)
    prompt_overhead = 2000
    if estimated_tokens + prompt_overhead > settings.GEMINI_SUMMARY_MAX_INPUT_TOKENS:
        raise GeminiSummaryError(
            "This memory is too large for the configured Gemini summary input budget. "
            "No content was truncated and no summary was saved."
        )

    prompt = COMBINED_SUMMARY_PROMPT.invoke(
        {
            "safety_enabled": str(bool(settings.SAFETY_ENABLED)).lower(),
            "extracted_text": extracted_text,
        }
    ).to_string()

    model = settings.VISION_GEMINI_MODEL
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + quote(model, safe="")
        + ":generateContent?"
    )
    timeout = float(settings.VISION_REQUEST_TIMEOUT_SECONDS)
    failures = []

    for key_index, api_key in enumerate(keys, start=1):
        request_url = endpoint + urlencode({"key": api_key})
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }

        for attempt in range(2):
            try:
                response, _headers = _post_json(
                    request_url, {}, payload, timeout
                )
                try:
                    return _parse_response(response)
                except ValueError as error:
                    if attempt == 0:
                        continue
                    raise GeminiSummaryError(str(error)) from error
            except GeminiSummaryError:
                raise
            except Exception as error:
                status = _status_code(error)
                if status == 400:
                    raise GeminiSummaryError(
                        "Gemini rejected the summary request (400). Check the model and request configuration."
                    ) from error
                if status in {401, 403, 429}:
                    failures.append(f"key {key_index}: HTTP {status}")
                    break
                if status is not None and status < 500 and status != 408:
                    raise GeminiSummaryError(
                        f"Gemini request failed with HTTP {status}."
                    ) from error
                if attempt == 0:
                    continue
                failures.append(
                    f"key {key_index}: "
                    + (f"HTTP {status}" if status else type(error).__name__)
                )
                break

    details = ", ".join(failures) if failures else "No key completed the request."
    raise GeminiSummaryError(
        "Gemini summary generation failed for all configured API keys. " + details
    )
