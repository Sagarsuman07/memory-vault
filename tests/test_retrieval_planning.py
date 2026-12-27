import unittest

from langchain_core.documents import Document

from agent.nodes import _normalize_retrieval_queries
from rag.retriever import merge_query_results


class RetrievalPlanningTests(unittest.TestCase):
    def test_normalizes_deduplicates_and_limits_queries(self):
        queries = _normalize_retrieval_queries(
            [
                "  projects   I built ",
                "projects I built",
                "technologies used in projects",
                "project outcomes",
                "ignored fourth query",
            ],
            "fallback question",
            needs_tools=True,
            intent="memory_lookup",
        )

        self.assertEqual(
            queries,
            [
                "projects I built",
                "technologies used in projects",
                "project outcomes",
            ],
        )

    def test_invalid_plan_falls_back_to_rewritten_question(self):
        queries = _normalize_retrieval_queries(
            ["", None, 123],
            "What projects did I build?",
            needs_tools=True,
            intent="memory_lookup",
        )

        self.assertEqual(queries, ["What projects did I build?"])

    def test_non_memory_intent_does_not_create_retrieval_plan(self):
        self.assertEqual(
            _normalize_retrieval_queries(
                ["search this"],
                "calculate 10 plus 20",
                needs_tools=True,
                intent="calculation",
            ),
            [],
        )

    def test_direct_answer_route_has_no_retrieval_plan(self):
        self.assertEqual(
            _normalize_retrieval_queries(
                ["unused query"],
                "hello",
                needs_tools=False,
                intent="chit_chat",
            ),
            [],
        )


class MultiQueryFusionTests(unittest.TestCase):
    def _item(self, chunk_id, text, distance):
        return (
            Document(
                page_content=text,
                metadata={
                    "chunk_id": chunk_id,
                    "memory_id": "memory-1",
                    "chunk_index": int(chunk_id.rsplit("_", 1)[1]),
                },
            ),
            distance,
        )

    def test_fuses_rankings_and_deduplicates_chunks(self):
        first_query = [
            self._item("memory-1_0", "A", 0.1),
            self._item("memory-1_1", "B", 0.2),
            self._item("memory-1_2", "C", 0.3),
        ]
        second_query = [
            self._item("memory-1_0", "A", 0.15),
            self._item("memory-1_3", "D", 0.4),
            self._item("memory-1_1", "B", 0.25),
        ]

        merged = merge_query_results(
            [first_query, second_query],
            limit=10,
        )

        self.assertEqual(
            [document.page_content for document, _ in merged],
            ["A", "B", "D", "C"],
        )
        self.assertEqual(
            [document.metadata["chunk_id"] for document, _ in merged],
            ["memory-1_0", "memory-1_1", "memory-1_3", "memory-1_2"],
        )
        # Keep the distance associated with the best-ranked representation.
        self.assertEqual(merged[0][1], 0.1)

    def test_limit_is_applied_after_fusion(self):
        results = [
            [self._item("memory-1_0", "A", 0.1),
             self._item("memory-1_1", "B", 0.2)],
            [self._item("memory-1_1", "B", 0.25),
             self._item("memory-1_2", "C", 0.3)],
        ]

        merged = merge_query_results(results, limit=2)

        self.assertEqual(
            [document.page_content for document, _ in merged],
            ["B", "A"],
        )

    def test_invalid_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            merge_query_results([], limit=0)
        with self.assertRaises(ValueError):
            merge_query_results([], rank_constant=0)


if __name__ == "__main__":
    unittest.main()
