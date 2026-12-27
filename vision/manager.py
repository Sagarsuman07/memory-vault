"""Provider-independent vision routing, key rotation, and fallback."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from langsmith import traceable
import logging
import time

from config.logging_config import get_logger, log_event
from config.settings import settings
from vision.providers import (
    GeminiAdapter, OllamaAdapter, OpenAICompatibleAdapter, VisionProviderError,
)
from vision.quota import quota_tracker

logger = get_logger(__name__)
DEFAULT_PROMPT = (
    "You are extracting searchable information from a personal-memory image. "
    "Describe visible content factually and self-containedly. Transcribe readable "
    "text exactly, including names, dates, amounts, identifiers, addresses, and labels. "
    "Preserve relationships in tables/forms. For photos, describe relevant objects, "
    "setting, and actions. Do not guess unreadable content or invent facts; mark unclear "
    "text as illegible. Return plain text only."
)


def _keys(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").replace("\n", ",").split(",") if item.strip()]


def _account_scope(provider_name: str, api_key: str) -> str:
    """Return a stable, non-secret quota identity for one provider account/key."""
    fingerprint = sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return f"{provider_name}:{fingerprint}"


def _provider_config(name: str):
    if name == "gemini":
        return (bool(settings.VISION_GEMINI_ENABLED), _keys(settings.VISION_GEMINI_API_KEYS),
                settings.VISION_GEMINI_MODEL, settings.VISION_GEMINI_RPM_LIMIT,
                settings.VISION_GEMINI_RPD_LIMIT, GeminiAdapter())
    if name == "groq":
        keys = _keys(settings.VISION_GROQ_API_KEYS) or _keys(settings.GROQ_API_KEY)
        return (bool(settings.VISION_GROQ_ENABLED), keys, settings.VISION_GROQ_MODEL,
                settings.VISION_GROQ_RPM_LIMIT, settings.VISION_GROQ_RPD_LIMIT,
                OpenAICompatibleAdapter("groq", settings.VISION_GROQ_BASE_URL))
    if name == "openrouter":
        return (bool(settings.VISION_OPENROUTER_ENABLED), _keys(settings.VISION_OPENROUTER_API_KEYS),
                settings.VISION_OPENROUTER_MODEL, settings.VISION_OPENROUTER_RPM_LIMIT,
                settings.VISION_OPENROUTER_RPD_LIMIT,
                OpenAICompatibleAdapter("openrouter", settings.VISION_OPENROUTER_BASE_URL))
    if name == "ollama":
        keys = _keys(settings.OLLAMA_API_KEY) or [""]
        return (bool(settings.VISION_OLLAMA_ENABLED), keys, settings.OLLAMA_MODEL,
                settings.VISION_OLLAMA_RPM_LIMIT, settings.VISION_OLLAMA_RPD_LIMIT,
                OllamaAdapter(settings.OLLAMA_HOST))
    return None


@traceable(name="extract_vision_text")
def extract_vision_text(file_path: str, prompt: str = DEFAULT_PROMPT) -> tuple[str, str, str]:
    """Return (text, provider_name, model_name), trying every account before fallback."""
    path = Path(file_path)
    image_bytes = path.read_bytes()
    order = [item.strip().lower() for item in settings.VISION_PROVIDER_ORDER.split(",") if item.strip()]
    failures: list[Exception] = []
    timeout = float(settings.VISION_REQUEST_TIMEOUT_SECONDS)

    for provider_name in order:
        config = _provider_config(provider_name)
        if config is None:
            continue
        enabled, api_keys, model, rpm, rpd, adapter = config
        if not enabled or not api_keys or not model:
            continue
        provider_started = time.perf_counter()

        # Exhaust this provider's configured accounts before provider fallback.
        for key_index, api_key in enumerate(api_keys):
            account_scope = _account_scope(provider_name, api_key)

            # A locally exhausted account must not prevent trying another account.
            if not quota_tracker.reserve(account_scope, int(rpm), int(rpd)):
                log_event(logger, "INGEST_VISION_ACCOUNT_SKIPPED", logging.WARNING,
                          provider=provider_name, account_index=key_index,
                          reason="local_quota_or_cooldown")
                continue

            try:
                text, response_headers = adapter.generate(
                    image_bytes, str(path), prompt, model, api_key, timeout
                )
                quota_tracker.clear_cooldown(account_scope)
                log_event(logger, "INGEST_VISION_PROVIDER_SUCCESS", file=path.name,
                          provider=provider_name, model=model, account_index=key_index,
                          seconds=time.perf_counter() - provider_started)
                return text, provider_name, model
            except VisionProviderError as error:
                failures.append(error)
                status = error.status_code
                log_event(logger, "INGEST_VISION_PROVIDER_ERROR", logging.WARNING,
                          file=path.name, provider=provider_name,
                          account_index=key_index, status=status,
                          error=type(error).__name__, error_message=str(error))
                if status in {401, 403}:
                    # Authentication/permission failures are account-specific.
                    continue
                if status == 429:
                    # Cool down only this account, then try the next configured key.
                    message = str(error).lower()
                    daily = any(token in message for token in (
                        "per day", "per_day", "daily", "requests/day"
                    ))
                    retry_after = None
                    try:
                        retry_after = float(error.headers.get("Retry-After", 0)) or None
                    except (TypeError, ValueError):
                        pass
                    quota_tracker.rate_limited(account_scope, retry_after, daily)
                    continue
                # Preserve existing behavior for errors not fixed by key rotation.
                if status in {400, 404, 413, 415, 422}:
                    raise
                break
            except Exception as error:
                failures.append(error)
                log_event(logger, "INGEST_VISION_PROVIDER_ERROR", logging.WARNING,
                          file=path.name, provider=provider_name,
                          account_index=key_index, error=type(error).__name__,
                          error_message=str(error))
                break

    if failures:
        raise failures[-1]
    raise VisionProviderError(
        "No configured vision provider is currently available. Check provider order, "
        "enabled flags, API keys, model names, and quota settings."
    )
