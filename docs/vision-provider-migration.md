# Provider-independent vision ingestion

Uploaded images and scanned-PDF pages use the same provider manager:
`ingestion.image_processor.extract_image_content` calls
`vision.manager.extract_vision_text`. The PDF renderer, bounded worker pool,
retry behavior, page failure isolation, and final page-order assembly remain in
`ingestion/document_processor.py`.

## Provider order and account-level fallback

Set `VISION_PROVIDER_ORDER` to a comma-separated list. Providers are attempted
in the configured order. For each provider, every configured API key/account is
tried before moving to the next provider.

With `VISION_PROVIDER_ORDER=gemini,groq,openrouter,ollama`:

1. Try Gemini account/key 1.
2. If it is locally quota-exhausted, rate-limited (HTTP 429), or rejected for
   authentication/permission (HTTP 401/403), try the next Gemini key.
3. Continue until all configured Gemini keys have been attempted.
4. Only then move to Groq and exhaust its keys in the same way.
5. Continue to OpenRouter, then Ollama.

A successful account ends the fallback sequence. Request/model errors that
cannot be fixed by changing credentials (400/404/413/415/422) retain the
existing fail-fast behavior. Other non-retryable provider errors retain the
existing provider-level fallback behavior.

Supported adapters:

- `gemini`: Gemini generateContent API.
- `groq`: OpenAI-compatible chat completions with image URL input.
- `openrouter`: OpenAI-compatible chat completions with image URL input.
- `ollama`: Ollama chat API (cloud or self-hosted).

## Quota behavior and limitations

The in-process quota tracker is thread-safe and shared by PDF OCR workers and
image uploads within the same Python process. RPM/RPD estimates and cooldowns
are tracked per provider API key/account identity, not globally per provider.
API keys are fingerprinted for quota identity; raw keys are not used as tracker
identifiers or written to logs. A 429 cools down only the affected account and
the manager immediately tries the next configured key. The provider is skipped
only after its configured accounts have been exhausted.

The tracker enforces configured RPM and a rolling 24-hour RPD estimate, and
honors a provider's Retry-After header when supplied. Local limits are
guardrails, not an authoritative copy of vendor quotas. Leave a provider limit
at 0 to disable local prediction and rely on response headers and HTTP 429
fallback. Free-tier limits may change; update the .env values to match the
current provider console. The tracker is process-local, so deploy a single
application replica (as the current background worker architecture expects);
multiple replicas need a shared quota store such as Redis.

The adapters normalize provider responses to plain text and return provider
and model identifiers in image metadata. No provider-specific SDK is required
for the adapters; they use Python's standard-library HTTP client.

## Suggested local .env configuration

```dotenv
PDF_OCR_ENABLED=true
PDF_OCR_WORKERS=2

VISION_PROVIDER_ORDER=gemini,groq,openrouter,ollama
VISION_REQUEST_TIMEOUT_SECONDS=90

VISION_GEMINI_ENABLED=true
VISION_GEMINI_API_KEYS=your_gemini_key_1,your_gemini_key_2
VISION_GEMINI_MODEL=gemini-3.5-flash-lite
VISION_GEMINI_RPM_LIMIT=15
VISION_GEMINI_RPD_LIMIT=500

VISION_GROQ_ENABLED=true
VISION_GROQ_API_KEYS=your_groq_key_1,your_groq_key_2
VISION_GROQ_MODEL=qwen/qwen3.8-27b
VISION_GROQ_RPM_LIMIT=0
VISION_GROQ_RPD_LIMIT=0

VISION_OPENROUTER_ENABLED=false
VISION_OPENROUTER_API_KEYS=
VISION_OPENROUTER_MODEL=
VISION_OPENROUTER_RPM_LIMIT=0
VISION_OPENROUTER_RPD_LIMIT=0

VISION_OLLAMA_ENABLED=false
OLLAMA_HOST=https://ollama.com
OLLAMA_API_KEY=
OLLAMA_MODEL=
VISION_OLLAMA_RPM_LIMIT=0
VISION_OLLAMA_RPD_LIMIT=0
```

The model names above are examples. Confirm exact model IDs and account quotas
in each provider console. Never commit real API keys. For Streamlit Community
Cloud, add the same settings to Streamlit Secrets rather than relying on a
local .env file.

## Regression tests

```bash
python -m unittest discover -s tests -p "test_vision_provider_manager.py"
python -m unittest discover -s tests -p "test_phase3_processing.py"
python -m unittest discover -s tests -p "test_parallel_pdf_ocr.py"
python -m unittest discover -s tests -p "test_ingestion_logging.py"
```
