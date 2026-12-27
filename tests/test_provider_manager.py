import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config.settings import settings
from llm.provider_manager import (
    LLMProviderError,
    _build_gemini_payload,
    estimate_message_tokens,
    invoke_task,
    parse_api_keys,
)


class ProviderManagerTests(unittest.TestCase):
    def test_parse_api_keys_accepts_commas_and_newlines_and_deduplicates(self):
        self.assertEqual(
            parse_api_keys(" key-one,\nkey-two,key-one "),
            ["key-one", "key-two"],
        )

    def test_gemini_payload_separates_system_instruction(self):
        payload = _build_gemini_payload(
            [
                SystemMessage(content="Follow the grounding rules."),
                HumanMessage(content="What did I save?"),
                AIMessage(content="A prior assistant message."),
            ],
            temperature=0.2,
        )
        self.assertEqual(
            payload["systemInstruction"]["parts"][0]["text"],
            "Follow the grounding rules.",
        )
        self.assertEqual(
            [item["role"] for item in payload["contents"]],
            ["user", "model"],
        )
        self.assertEqual(payload["generationConfig"]["temperature"], 0.2)

    def test_token_estimate_includes_message_overhead(self):
        messages = [HumanMessage(content="a" * 300)]
        self.assertGreaterEqual(estimate_message_tokens(messages), 116)

    @patch("llm.provider_manager._invoke_gemini")
    @patch("llm.provider_manager.get_groq_chat_model")
    def test_final_answer_uses_gemini_first(self, groq_model, gemini):
        gemini.return_value = AIMessage(content="Gemini answer")
        result = invoke_task("final_answer", [HumanMessage(content="Question")])
        self.assertEqual(result.content, "Gemini answer")
        gemini.assert_called_once()
        groq_model.assert_not_called()

    @patch("llm.provider_manager._invoke_gemini")
    @patch("llm.provider_manager.get_groq_chat_model")
    def test_groq_fallback_is_used_when_context_fits(self, groq_model, gemini):
        gemini.side_effect = LLMProviderError("Gemini unavailable.")
        groq_instance = Mock()
        groq_instance.invoke.return_value = AIMessage(content="Fallback answer")
        groq_model.return_value = groq_instance
        with patch.object(settings, "GROQ_API_KEY", "groq-test-key"), patch.object(
            settings, "GROQ_QA_FALLBACK_MAX_INPUT_TOKENS", 1000
        ):
            result = invoke_task("final_answer", [HumanMessage(content="Question")])
        self.assertEqual(result.content, "Fallback answer")
        groq_instance.invoke.assert_called_once()

    @patch("llm.provider_manager._invoke_gemini")
    @patch("llm.provider_manager.get_groq_chat_model")
    def test_oversized_context_is_not_sent_to_groq(self, groq_model, gemini):
        gemini.side_effect = LLMProviderError("Gemini unavailable.")
        with patch.object(settings, "GROQ_API_KEY", "groq-test-key"), patch.object(
            settings, "GROQ_QA_FALLBACK_MAX_INPUT_TOKENS", 1
        ):
            with self.assertRaisesRegex(LLMProviderError, "no evidence was truncated"):
                invoke_task("final_answer", [HumanMessage(content="A long complete context")])
        groq_model.assert_not_called()

    @patch("llm.provider_manager._invoke_gemini")
    @patch("llm.provider_manager.get_groq_chat_model")
    def test_safety_block_does_not_fallback(self, groq_model, gemini):
        gemini.side_effect = LLMProviderError(
            "Safety block.", fallback_allowed=False
        )
        with patch.object(settings, "GROQ_API_KEY", "groq-test-key"):
            with self.assertRaisesRegex(LLMProviderError, "Safety block"):
                invoke_task("final_answer", [HumanMessage(content="Question")])
        groq_model.assert_not_called()

    @patch("llm.provider_manager._invoke_gemini")
    @patch("llm.provider_manager.get_groq_chat_model")
    def test_query_understanding_uses_gemini(self, groq_model, gemini):
        gemini.return_value = AIMessage(content='{"intent":"memory_lookup"}')
        result = invoke_task(
            "query_understanding",
            [HumanMessage(content="Classify this question.")],
        )
        self.assertEqual(result.content, '{"intent":"memory_lookup"}')
        gemini.assert_called_once()
        groq_model.assert_not_called()

    @patch("llm.provider_manager._invoke_gemini")
    @patch("llm.provider_manager.get_groq_chat_model")
    def test_conversation_summarization_uses_gemini(self, groq_model, gemini):
        gemini.return_value = AIMessage(content="Summary")
        result = invoke_task(
            "conversation_summarization",
            [HumanMessage(content="Summarize these turns.")],
        )
        self.assertEqual(result.content, "Summary")
        gemini.assert_called_once()
        groq_model.assert_not_called()

    @patch("llm.provider_manager.get_groq_chat_model")
    def test_agent_tool_selection_remains_on_groq(self, groq_model):
        groq_instance = Mock()
        groq_instance.invoke.return_value = AIMessage(content="Decision")
        groq_model.return_value = groq_instance
        with patch.object(settings, "GROQ_API_KEY", "groq-test-key"):
            result = invoke_task(
                "agent_tool_selection",
                [HumanMessage(content="Choose a tool.")],
            )
        self.assertEqual(result.content, "Decision")
        groq_instance.invoke.assert_called_once()


if __name__ == "__main__":
    unittest.main()
