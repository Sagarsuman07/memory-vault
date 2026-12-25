"""Single-call Gemini content-safety evaluation and memory summarization."""

import json
import math
import re
from typing import Any

from config.settings import settings
from prompts.summary import COMBINED_SUMMARY_PROMPT


class GeminiSummaryError(RuntimeError):
    """Raised when Gemini cannot produce a valid safety/summary response."""


def _api_keys() -> list[str]:
    raw = settings.GEMINI_SUMMARY_API_KEYS or ""
    return list(dict.fromkeys(key.strip() for key in raw.split(",") if key.strip()))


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
    match = re.search(r"\b(400|401|403|408|429|500|502|503|504)\b", str(error))
    return int(match.group(1)) if match else None


def _parse_response(response: Any) -> dict[str, str]:
    raw = getattr(response, "text", None)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Gemini returned an empty response.")

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Gemini returned invalid JSON.") from error

    if not isinstance(data, dict):
        raise ValueError("Gemini response must be a JSON object.")

    status = str(data.get("safety_status", "")).strip().upper()
    if status not in {"ALLOW", "BLOCK"}:
        raise ValueError("Gemini returned an invalid safety status.")

    reason = data.get("safety_reason", "")
    title = data.get("title", "")
    summary = data.get("summary", "")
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

    keys = _api_keys()
    if not keys:
        raise GeminiSummaryError(
            "GEMINI_SUMMARY_API_KEYS is not configured. Add one or more comma-separated API keys."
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

    try:
        from google import genai
    except ImportError as error:
        raise GeminiSummaryError(
            "The google-genai package is missing. Install the project requirements."
        ) from error

    failures = []
    for key_index, api_key in enumerate(keys, start=1):
        client = None
        try:
            client = genai.Client(api_key=api_key)
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=settings.GEMINI_SUMMARY_MODEL,
                        contents=prompt,
                        config={
                            "temperature": 0,
                            "response_mime_type": "application/json",
                        },
                    )
                    return _parse_response(response)
                except ValueError as error:
                    # A malformed response gets one controlled retry on this key.
                    if attempt == 0:
                        continue
                    raise GeminiSummaryError(str(error)) from error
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
                        f"key {key_index}: " + (f"HTTP {status}" if status else type(error).__name__)
                    )
                    break
        except GeminiSummaryError:
            raise
        except Exception as error:
            status = _status_code(error)
            if status == 400:
                raise GeminiSummaryError(
                    "Gemini rejected the summary request (400). Check the model and request configuration."
                ) from error
            failures.append(
                f"key {key_index}: " + (f"HTTP {status}" if status else type(error).__name__)
            )
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    details = ", ".join(failures) if failures else "No key completed the request."
    raise GeminiSummaryError(
        "Gemini summary generation failed for all configured API keys. " + details
    )
