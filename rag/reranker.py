"""Local cross-encoder reranking for Memory Vault retrieval candidates.

The model is loaded lazily so application startup and non-memory tools do not
pay the model-loading cost. Any loading or inference failure falls back to the
original RRF order; dense distances and source metadata are never rewritten.
"""

import logging

from langsmith import traceable
import math
from threading import Lock

from config.settings import settings

logger = logging.getLogger(__name__)

_MODEL_LOCK = Lock()
_MODEL = None


def _get_reranker():
    """Load and cache the configured cross-encoder on first use."""
    global _MODEL

    if _MODEL is not None:
        return _MODEL

    with _MODEL_LOCK:
        if _MODEL is None:
            # Import lazily to avoid loading PyTorch for unrelated app paths.
            from sentence_transformers import CrossEncoder

            _MODEL = CrossEncoder(
                settings.RERANKER_MODEL,
                max_length=settings.RERANKER_MAX_LENGTH,
            )

    return _MODEL


@traceable(name="rerank_results")
def rerank_results(question: str, results):
    """Sort (Document, dense_distance) results by cross-encoder relevance.

    The incoming RRF order is retained if reranking is disabled, returns
    invalid scores, or raises during model loading/inference.
    """
    original_results = list(results or [])

    if not settings.RERANKER_ENABLED or not question or not question.strip():
        return original_results

    if len(original_results) < 2:
        return original_results

    pairs = [
        (question.strip(), str(document.page_content or ""))
        for document, _distance in original_results
    ]

    try:
        model = _get_reranker()
        scores = model.predict(
            pairs,
            batch_size=settings.RERANKER_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        if not isinstance(scores, (list, tuple)) or len(scores) != len(original_results):
            raise ValueError("Reranker returned an unexpected number of scores.")

        numeric_scores = [float(score) for score in scores]
        if not all(math.isfinite(score) for score in numeric_scores):
            raise ValueError("Reranker returned a non-finite relevance score.")

        ranked = sorted(
            zip(numeric_scores, range(len(original_results)), original_results),
            key=lambda item: (-item[0], item[1]),
        )
        return [result for _score, _index, result in ranked]

    except Exception:
        logger.warning(
            "Memory reranking failed; retaining original RRF order.",
            exc_info=True,
        )
        return original_results
