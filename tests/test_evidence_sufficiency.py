import unittest

from langchain_core.documents import Document

from rag.grounding import assess_evidence_sufficiency


class EvidenceSufficiencyTests(unittest.TestCase):
    def _result(self, content):
        return (Document(page_content=content, metadata={"memory_id": "memory-1"}), 0.4)

    def test_all_requirements_covered_by_evidence(self):
        result = assess_evidence_sufficiency(
            ["projects I built", "technologies used in projects"],
            [self._result("I built two projects using Python and LangGraph.")],
        )

        self.assertTrue(result["sufficient"])
        self.assertEqual(result["missing_requirements"], [])

    def test_missing_requirement_is_reported(self):
        result = assess_evidence_sufficiency(
            ["projects I built", "technologies used in projects"],
            [self._result("I built two projects for my portfolio.")],
        )

        self.assertFalse(result["sufficient"])
        self.assertEqual(
            result["missing_requirements"],
            ["technologies used in projects"],
        )

    def test_common_terminology_variants_are_normalized(self):
        result = assess_evidence_sufficiency(
            ["marriage influence on women's labour market participation"],
            [self._result("Married women participated in the labour market during industrialization.")],
        )

        self.assertTrue(result["sufficient"])

    def test_evidence_terms_are_combined_across_chunks(self):
        result = assess_evidence_sufficiency(
            ["education and employment history"],
            [
                self._result("My education includes a computer science degree."),
                self._result("My employment history includes two engineering roles."),
            ],
        )

        self.assertTrue(result["sufficient"])

    def test_empty_requirements_do_not_block_existing_flow(self):
        result = assess_evidence_sufficiency([], [])

        self.assertTrue(result["sufficient"])
        self.assertEqual(result["requirements"], [])

    def test_invalid_coverage_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            assess_evidence_sufficiency(["project details"], [], min_coverage=0)


if __name__ == "__main__":
    unittest.main()
