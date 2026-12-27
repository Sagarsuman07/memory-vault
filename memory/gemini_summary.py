"""Independent Gemini HTTP client for memory safety checks and summaries."""

import json

from langsmith import traceable
import math
import re
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from config.settings import settings
from prompts.summary import COMBINED_SUMMARY_PROMPT


class GeminiSummaryError(RuntimeError):
    """Raised when Gemini cannot produce a valid safety/summary response."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _api_keys() -> list[str]:
    raw = settings.GEMINI_SUMMARY_API_KEYS or ""
    return list(dict.fromkeys(
        key.strip()
        for key in raw.replace("\n", ",").split(",")
        if key.strip()
    ))


def _post_gemini_json(url: str, payload: dict, timeout: float) -> dict:
    """POST JSON directly to Gemini; deliberately independent of vision/OCR."""
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except HTTPError as error:
        try:
            detail = error.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        raise GeminiSummaryError(
            f"Gemini HTTP {error.code}: {detail[:500]}",
            status_code=error.code,
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        raise GeminiSummaryError(
            f"Gemini summary request failed: {type(error).__name__}: {error}"
        ) from error

    try:
        data = json.loads(body)
    except (TypeError, json.JSONDecodeError) as error:
        raise GeminiSummaryError("Gemini returned an invalid JSON response.") from error
    if not isinstance(data, dict):
        raise GeminiSummaryError("Gemini returned an unexpected response format.")
    return data


def _status_code(error: Exception) -> int | None:
    candidate = getattr(error, "status_code", None)
    if candidate is not None:
        try:
            return int(candidate)
        except (TypeError, ValueError):
            pass
    match = re.search(r"\b(400|401|403|408|429|500|502|503|504)\b", str(error))
    return int(match.group(1)) if match else None


def _parse_response(data: dict) -> dict[str, str]:
    try:
        parts = data["candidates"][0]["content"]["parts"]
        raw = "\n".join(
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

    reason, title, summary = (
        result.get("safety_reason", ""),
        result.get("title", ""),
        result.get("summary", ""),
    )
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


@traceable(name="generate_summary_with_safety")
def generate_summary_with_safety(extracted_text: str) -> dict[str, str]:
    """Evaluate safety and summarize the complete text in one Gemini request."""
    if not isinstance(extracted_text, str) or not extracted_text.strip():
        raise ValueError("No extracted content is available for summarization.")

    if not settings.GEMINI_SUMMARY_ENABLED:
        raise GeminiSummaryError("Gemini summarization is disabled. Set GEMINI_SUMMARY_ENABLED=true.")

    keys = _api_keys()
    if not keys:
        raise GeminiSummaryError(
            "GEMINI_SUMMARY_API_KEYS is not configured. Add one or more comma-separated API keys."
        )

    estimated_tokens = math.ceil(len(extracted_text) / 3)
    if estimated_tokens + 2000 > settings.GEMINI_SUMMARY_MAX_INPUT_TOKENS:
        raise GeminiSummaryError(
            "This memory is too large for the configured Gemini summary input budget. "
            "No content was truncated and no summary was saved."
        )

    prompt = COMBINED_SUMMARY_PROMPT.invoke({
        "safety_enabled": str(bool(settings.SAFETY_ENABLED)).lower(),
        "extracted_text": extracted_text,
    }).to_string()

    model = settings.GEMINI_SUMMARY_MODEL
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + quote(model, safe="")
        + ":generateContent?"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    failures = []

    for key_index, api_key in enumerate(keys, start=1):
        request_url = endpoint + urlencode({"key": api_key})
        for attempt in range(2):
            try:
                response = _post_gemini_json(
                    request_url, payload, float(settings.GEMINI_SUMMARY_REQUEST_TIMEOUT_SECONDS)
                )
                try:
                    return _parse_response(response)
                except ValueError as error:
                    if attempt == 0:
                        continue
                    raise GeminiSummaryError(str(error)) from error
            except GeminiSummaryError as error:
                status = _status_code(error)
                if status == 400:
                    raise GeminiSummaryError(
                        "Gemini rejected the summary request (400). Check the summary model and request configuration."
                    ) from error
                if status in {401, 403, 429}:
                    failures.append(f"key {key_index}: HTTP {status}")
                    break
                if status is not None and status < 500 and status != 408:
                    raise GeminiSummaryError(f"Gemini request failed with HTTP {status}.") from error
                if attempt == 0:
                    continue
                failures.append(
                    f"key {key_index}: " + (f"HTTP {status}" if status else str(error))
                )
                break

    details = ", ".join(failures) if failures else "No key completed the request."
    raise GeminiSummaryError(
        "Gemini summary generation failed for all configured API keys. " + details
    )
