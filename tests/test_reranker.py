import unittest
from unittest.mock import patch

from langchain_core.documents import Document

import rag.reranker as reranker


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = None
        self.kwargs = None

    def predict(self, pairs, **kwargs):
        self.pairs = pairs
        self.kwargs = kwargs
        return self.scores


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.original_model = reranker._MODEL
        reranker._MODEL = None
        self.results = [
            (Document(page_content="first", metadata={"memory_id": "m1"}), 0.2),
            (Document(page_content="second", metadata={"memory_id": "m2"}), 0.8),
            (Document(page_content="third", metadata={"memory_id": "m3"}), 1.1),
        ]

    def tearDown(self):
        reranker._MODEL = self.original_model

    def test_reranks_by_cross_encoder_score_and_preserves_distances(self):
        model = FakeCrossEncoder([0.1, 0.9, 0.4])
        with patch.object(reranker.settings, "RERANKER_ENABLED", True), \
             patch.object(reranker, "_get_reranker", return_value=model):
            ranked = reranker.rerank_results("my question", self.results)

        self.assertEqual(
            [document.page_content for document, _distance in ranked],
            ["second", "third", "first"],
        )
        self.assertEqual(
            [distance for _document, distance in ranked],
            [0.8, 1.1, 0.2],
        )
        self.assertEqual(
            [document.metadata["memory_id"] for document, _distance in ranked],
            ["m2", "m3", "m1"],
        )
        self.assertEqual(model.pairs[0], ("my question", "first"))
        self.assertFalse(model.kwargs["show_progress_bar"])

    def test_disabled_reranker_keeps_original_order_without_loading(self):
        with patch.object(reranker.settings, "RERANKER_ENABLED", False), \
             patch.object(reranker, "_get_reranker", side_effect=AssertionError("must not load")):
            ranked = reranker.rerank_results("my question", self.results)

        self.assertEqual(ranked, self.results)

    def test_model_failure_falls_back_to_original_rrf_order(self):
        with patch.object(reranker.settings, "RERANKER_ENABLED", True), \
             patch.object(reranker, "_get_reranker", side_effect=RuntimeError("model unavailable")):
            ranked = reranker.rerank_results("my question", self.results)

        self.assertEqual(ranked, self.results)

    def test_invalid_score_count_falls_back_to_original_order(self):
        model = FakeCrossEncoder([0.5])
        with patch.object(reranker.settings, "RERANKER_ENABLED", True), \
             patch.object(reranker, "_get_reranker", return_value=model):
            ranked = reranker.rerank_results("my question", self.results)

        self.assertEqual(ranked, self.results)

    def test_empty_question_or_single_result_does_not_load_model(self):
        with patch.object(reranker.settings, "RERANKER_ENABLED", True), \
             patch.object(reranker, "_get_reranker", side_effect=AssertionError("must not load")):
            self.assertEqual(reranker.rerank_results(" ", self.results), self.results)
            self.assertEqual(reranker.rerank_results("question", self.results[:1]), self.results[:1])
            self.assertEqual(reranker.rerank_results("question", []), [])

    def test_equal_scores_keep_input_order(self):
        model = FakeCrossEncoder([0.5, 0.5, 0.5])
        with patch.object(reranker.settings, "RERANKER_ENABLED", True), \
             patch.object(reranker, "_get_reranker", return_value=model):
            ranked = reranker.rerank_results("my question", self.results)

        self.assertEqual(ranked, self.results)


if __name__ == "__main__":
    unittest.main()
