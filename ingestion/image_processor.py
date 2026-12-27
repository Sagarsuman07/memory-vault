"""Provider-independent vision extraction for uploaded images and PDF OCR pages."""
from __future__ import annotations

from pathlib import Path

from langsmith import traceable
import logging
import time
from typing import Any

from config.logging_config import get_logger, log_event
from ingestion.processing import clean_and_normalize_text
from ingestion.processing_models import ExtractionError, ProcessedContent
from vision.manager import extract_vision_text

logger = get_logger(__name__)


@traceable(name="extract_image_content")
def extract_image_content(file_path: str) -> ProcessedContent:
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError("Image file does not exist or is not a regular file.")

    image_metadata: dict[str, Any] = {
        "document_type": "image",
        "extraction_method": "vision_provider",
        "file_extension": path.suffix.lower(),
        "file_size_bytes": path.stat().st_size,
    }
    try:
        from PIL import Image
        with Image.open(path) as image:
            image_metadata["image_format"] = image.format
            image_metadata["image_width"] = image.width
            image_metadata["image_height"] = image.height
    except Exception:
        # Some supported provider formats may not be inspectable by Pillow.
        image_metadata["image_dimensions_available"] = False

    provider_started = time.perf_counter()
    try:
        extracted, provider_name, model_name = extract_vision_text(str(path))
    except Exception as error:
        log_event(logger, "INGEST_PROVIDER_ERROR", logging.WARNING, stage="image_vision",
                  file=path.name, error=type(error).__name__, error_message=str(error),
                  seconds=time.perf_counter() - provider_started)
        raise ExtractionError(
            "Image vision extraction failed with all configured providers."
        ) from error

    log_event(logger, "INGEST_TIMING", stage="image_vision_provider", file=path.name,
              seconds=time.perf_counter() - provider_started, status="success",
              provider=provider_name, model=model_name)
    text = clean_and_normalize_text(extracted or "")
    if not text:
        raise ExtractionError("The vision model returned no usable image content.")

    image_metadata["character_count"] = len(text)
    image_metadata["vision_provider"] = provider_name
    image_metadata["vision_model"] = model_name
    log_event(logger, "INGEST_IMAGE_EXTRACTION_SUCCESS", file=path.name,
              bytes=image_metadata["file_size_bytes"], chars=len(text),
              provider=provider_name, model=model_name)
    return ProcessedContent(text=text, metadata=image_metadata)


def extract_text_from_image(file_path: str) -> str:
    """Backward-compatible entry point returning text only."""
    return extract_image_content(file_path).text
