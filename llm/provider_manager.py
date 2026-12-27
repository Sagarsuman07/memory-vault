"""Task-based LLM provider selection for Memory Vault Q&A."""

import json
import logging
import math
from functools import lru_cache
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq

from config.settings import settings


logger = logging.getLogger(__name__)

GROQ_TASKS = {
    "agent_tool_selection",
}

GEMINI_TASKS = {
    "query_understanding",
    "conversation_summarization",
    "final_answer",
}


class LLMProviderError(RuntimeError):
    """Provider failure with an explicit decision about safe fallback."""

    def __init__(self, message, *, status_code=None, fallback_allowed=True):
        super().__init__(message)
        self.status_code = status_code
        self.fallback_allowed = fallback_allowed


def parse_api_keys(raw_value) -> list[str]:
    """Parse comma/newline-separated API keys without duplicates."""
    raw = str(raw_value or "")
    return list(dict.fromkeys(
        key.strip()
        for key in raw.replace("\\n", ",").replace("\n", ",").split(",")
        if key.strip()
    ))


def estimate_message_tokens(messages) -> int:
    """Conservative character-based estimate used only to guard Groq fallback."""
    total_chars = 0
    message_count = 0
    for message in messages or []:
        content = getattr(message, "content", message)
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total_chars += len(str(part.get("text") or ""))
                else:
                    total_chars += len(str(part or ""))
        else:
            total_chars += len(str(content or ""))
        total_chars += len(str(getattr(message, "type", "user"))) + 4
        message_count += 1
    # Three characters per token is deliberately conservative. Include
    # per-message overhead; never truncate the prompt to fit a provider.
    return math.ceil(total_chars / 3) + (message_count * 16)


def _message_text(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                value = item.get("text")
                if value:
                    parts.append(str(value))
            elif item:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content or "")


def _build_gemini_payload(messages, temperature: float) -> dict:
    """Convert LangChain messages to Gemini generateContent request format."""
    system_parts = []
    contents = []

    for message in messages or []:
        message_type = str(getattr(message, "type", "human")).lower()
        content = _message_text(message)
        if not content:
            continue
        if message_type == "system":
            system_parts.append({"text": content})
            continue

        role = "model" if message_type in {"ai", "assistant"} else "user"
        contents.append({
            "role": role,
            "parts": [{"text": content}],
        })

    if not contents:
        contents = [{"role": "user", "parts": [{"text": "Please answer the request."}]}]

    payload = {
        "contents": contents,
        "generationConfig": {"temperature": float(temperature)},
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    return payload


def _post_gemini_request(model: str, api_key: str, payload: dict) -> str:
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + quote(model, safe="")
        + ":generateContent?"
        + urlencode({"key": api_key})
    )
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(
            request,
            timeout=float(settings.GEMINI_QA_REQUEST_TIMEOUT_SECONDS),
        ) as response:
            response_body = response.read().decode("utf-8")
    except HTTPError as error:
        # Do not include request URLs or API keys in logs/error messages.
        raise LLMProviderError(
            f"Gemini returned HTTP {error.code}.",
            status_code=error.code,
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        raise LLMProviderError(
            f"Gemini request failed ({type(error).__name__})."
        ) from error

    try:
        data = json.loads(response_body)
    except (TypeError, json.JSONDecodeError) as error:
        raise LLMProviderError("Gemini returned invalid JSON.") from error

    if not isinstance(data, dict):
        raise LLMProviderError("Gemini returned an unexpected response.")

    prompt_feedback = data.get("promptFeedback") or {}
    if prompt_feedback.get("blockReason"):
        # Do not bypass a provider safety block by switching providers.
        raise LLMProviderError(
            "Gemini blocked the request for safety reasons.",
            fallback_allowed=False,
        )

    try:
        candidate = data["candidates"][0]
        finish_reason = str(candidate.get("finishReason") or "").upper()
        if finish_reason in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"}:
            raise LLMProviderError(
                "Gemini blocked the response for safety reasons.",
                fallback_allowed=False,
            )
        if finish_reason == "MAX_TOKENS":
            raise LLMProviderError(
                "Gemini stopped because the answer reached its output-token limit."
            )
        parts = candidate["content"]["parts"]
        answer = "\n".join(
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and part.get("text")
        ).strip()
    except LLMProviderError:
        raise
    except (KeyError, IndexError, TypeError) as error:
        raise LLMProviderError("Gemini returned no usable answer candidate.") from error

    if not answer:
        raise LLMProviderError("Gemini returned an empty answer.")
    return answer


def _invoke_gemini(messages, temperature: float = 0, task: str = "final_answer"):
    if not settings.GEMINI_QA_ENABLED:
        raise LLMProviderError("Gemini Q&A is disabled.")

    estimated_tokens = estimate_message_tokens(messages)
    max_tokens = int(settings.GEMINI_QA_MAX_INPUT_TOKENS)
    if max_tokens <= 0:
        raise LLMProviderError("GEMINI_QA_MAX_INPUT_TOKENS must be greater than zero.")
    if estimated_tokens > max_tokens:
        raise LLMProviderError(
            "The complete answer context exceeds the configured Gemini input budget."
        )

    api_keys = parse_api_keys(settings.GEMINI_QA_API_KEYS)
    if not api_keys:
        raise LLMProviderError("GEMINI_QA_API_KEYS is not configured.")

    payload = _build_gemini_payload(messages, temperature)
    model = str(settings.GEMINI_QA_MODEL or "").strip()
    if not model:
        raise LLMProviderError("GEMINI_QA_MODEL is not configured.")

    failures = []
    for key_index, api_key in enumerate(api_keys, start=1):
        for attempt in range(2):
            try:
                answer = _post_gemini_request(model, api_key, payload)
                logger.info(
                    "LLM provider selected task=%s provider=Gemini model=%s key_index=%s",
                    task,
                    model,
                    key_index,
                )
                return AIMessage(content=answer)
            except LLMProviderError as error:
                if not error.fallback_allowed:
                    raise
                failures.append(
                    f"key {key_index}: "
                    + (f"HTTP {error.status_code}" if error.status_code else str(error))
                )
                # Authentication/quota failures should move to the next key.
                if error.status_code in {401, 403, 429}:
                    break
                # Retry transient failures once. Other client errors are
                # configuration/request failures and should fail over promptly.
                if error.status_code is not None and 400 <= error.status_code < 500:
                    break
                if attempt == 0:
                    continue
                break

    detail = "; ".join(failures) if failures else "No configured key completed the request."
    raise LLMProviderError(
        "Gemini final-answer generation failed for all configured attempts. " + detail
    )


@lru_cache(maxsize=8)
def _build_groq_model(model_name: str, temperature: float, api_key: str):
    return ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
    )


def get_groq_chat_model(temperature: float = 0):
    """Return the cached Groq chat model used for small decision tasks."""
    if not settings.GROQ_API_KEY:
        raise LLMProviderError("GROQ_API_KEY is not configured.")
    return _build_groq_model(
        settings.GROQ_LLM_MODEL,
        float(temperature),
        settings.GROQ_API_KEY,
    )


def get_task_model(task: str, temperature: float = 0):
    """Return the model assigned to a task that requires a bindable chat model."""
    if task not in GROQ_TASKS:
        raise ValueError(f"Task does not use a directly bindable Groq model: {task}")
    logger.info(
        "LLM provider selected task=%s provider=Groq model=%s",
        task,
        settings.GROQ_LLM_MODEL,
    )
    return get_groq_chat_model(temperature)


def invoke_task(task: str, messages, temperature: float = 0):
    """Invoke the provider assigned to a Q&A task, with guarded Groq fallback."""
    if task in GROQ_TASKS:
        return get_task_model(task, temperature).invoke(messages)

    if task not in GEMINI_TASKS:
        raise ValueError(f"Unsupported LLM task: {task}")

    try:
        return _invoke_gemini(messages, temperature, task=task)
    except LLMProviderError as error:
        if not error.fallback_allowed:
            raise

        if not settings.GROQ_API_KEY:
            raise LLMProviderError(
                f"Gemini {task} failed and Groq fallback is unavailable."
            ) from error

        estimated_tokens = estimate_message_tokens(messages)
        fallback_limit = int(settings.GROQ_QA_FALLBACK_MAX_INPUT_TOKENS)
        if fallback_limit <= 0 or estimated_tokens > fallback_limit:
            raise LLMProviderError(
                f"Gemini {task} failed. Groq fallback was not attempted "
                "because the complete context exceeds the configured Groq fallback limit; "
                "no evidence was truncated."
            ) from error

        logger.warning(
            "LLM provider fallback task=%s from=Gemini to=Groq "
            "estimated_input_tokens=%s configured_limit=%s",
            task,
            estimated_tokens,
            fallback_limit,
        )
        return get_groq_chat_model(temperature).invoke(messages)
