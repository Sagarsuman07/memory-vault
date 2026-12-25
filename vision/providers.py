"""Provider-specific HTTP adapters for multimodal vision extraction."""
from __future__ import annotations

import base64
import json
import mimetypes
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


class VisionProviderError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None,
                 headers: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}
        self.response = self


def _post_json(url: str, headers: dict[str, str], payload: dict,
               timeout: float) -> tuple[dict, dict]:
    body = json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, headers={
        "Content-Type": "application/json", **headers
    }, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            response_headers = dict(response.headers.items())
    except HTTPError as error:
        raw = error.read()
        response_body = raw.decode("utf-8", errors="replace").strip()
        try:
            detail = json.loads(response_body) if response_body else None
        except json.JSONDecodeError:
            detail = None

        if isinstance(detail, dict):
            message = detail.get("error", detail)
            if isinstance(message, dict):
                message = message.get("message") or message.get("detail") or str(message)
            elif message is None:
                message = response_body
        elif detail is not None:
            message = detail
        else:
            message = response_body or "Provider returned an empty error response."

        raise VisionProviderError(
            f"Vision provider request failed (HTTP {error.code}): {str(message)[:1000]}",
            status_code=error.code,
            headers=dict(error.headers.items()) if error.headers else {},
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        # Avoid logging the full exception: URL errors can contain credential-bearing URLs.
        reason = getattr(error, "reason", None)
        detail = f": {reason}" if reason is not None else ""
        raise VisionProviderError(
            f"Vision provider transport failure ({type(error).__name__}){detail}"
        ) from error
    try:
        return json.loads(raw.decode("utf-8")), response_headers
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise VisionProviderError("Vision provider returned invalid JSON.") from error


def _image_data(image_bytes: bytes, mime_type: str) -> str:
    return base64.b64encode(image_bytes).decode("ascii")


def _mime_type(file_path: str) -> str:
    return mimetypes.guess_type(file_path)[0] or "image/png"


class GeminiAdapter:
    name = "gemini"

    def generate(self, image_bytes: bytes, file_path: str, prompt: str,
                 model: str, api_key: str, timeout: float) -> tuple[str, dict]:
        mime = _mime_type(file_path)
        url = "https://generativelanguage.googleapis.com/v1beta/models/" + quote(model, safe="") + ":generateContent?" + urlencode({"key": api_key})
        payload = {"contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": mime, "data": _image_data(image_bytes, mime)}},
        ]}]}
        data, headers = _post_json(url, {}, payload, timeout)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "\n".join(part.get("text", "") for part in parts if part.get("text"))
        except (KeyError, IndexError, TypeError) as error:
            raise VisionProviderError("Gemini returned no usable text candidate.") from error
        return text, headers


class OpenAICompatibleAdapter:
    """Adapter for Groq/OpenRouter-compatible chat-completions APIs."""

    def __init__(self, name: str, base_url: str):
        self.name = name
        self.base_url = base_url.rstrip("/")

    def generate(self, image_bytes: bytes, file_path: str, prompt: str,
                 model: str, api_key: str, timeout: float) -> tuple[str, dict]:
        mime = _mime_type(file_path)
        data_url = f"data:{mime};base64,{_image_data(image_bytes, mime)}"
        payload = {"model": model, "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}], "temperature": 0}
        request_headers = {"Authorization": f"Bearer {api_key}"}
        if self.name == "groq":
            # Groq's Cloudflare edge may reject urllib's default Python-urllib
            # client signature; identify this application with a descriptive UA.
            request_headers["User-Agent"] = "MemoryVault/1.0"
        data, headers = _post_json(
            self.base_url + "/chat/completions",
            request_headers,
            payload, timeout,
        )
        try:
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                text = "\n".join(item.get("text", "") for item in content if item.get("type") == "text")
            else:
                text = str(content or "")
        except (KeyError, IndexError, TypeError) as error:
            raise VisionProviderError(f"{self.name} returned no usable text choice.") from error
        return text, headers


class OllamaAdapter:
    name = "ollama"

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def generate(self, image_bytes: bytes, file_path: str, prompt: str,
                 model: str, api_key: str, timeout: float) -> tuple[str, dict]:
        payload = {"model": model, "stream": False, "messages": [{
            "role": "user", "content": prompt,
            "images": [_image_data(image_bytes, _mime_type(file_path))],
        }]}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        data, response_headers = _post_json(
            self.base_url + "/api/chat", headers, payload, timeout
        )
        try:
            return str(data["message"]["content"] or ""), response_headers
        except (KeyError, TypeError) as error:
            raise VisionProviderError("Ollama returned no usable message content.") from error
