"""Regressions for policy text and clarification response boundaries."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document

import rag


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.doc = Document(id="policy", page_content="Expect a response within 48 hours (timing may vary by timezone).",
                            metadata={"title": "Policy", "section": "Process", "scope": "global"})

    def respond(self, decision, **context):
        model = Mock()
        model.invoke.return_value = SimpleNamespace(text=json.dumps(decision))
        with patch.object(rag, "chat_model", return_value=model):
            result = rag.respond({"question": "What is the process?", "documents": [self.doc], **context})
        return result["response"], model

    def test_model_policy_paraphrase_cannot_reach_the_browser(self):
        result, model = self.respond({"status": "answered", "answer": "You are guaranteed a reply in 48 hours.", "citations": [1]})
        self.assertIn(self.doc.page_content, result["answer"])
        self.assertNotIn("guaranteed", result["answer"])
        self.assertEqual(result["sources"][0]["excerpt"], self.doc.page_content)
        self.assertEqual(model.invoke.call_count, 1)

    def test_invalid_or_missing_citations_fail_closed(self):
        for citations in ([], [0], [-1], [2], [1, 2]):
            with self.subTest(citations=citations):
                result, _ = self.respond({"status": "answered", "answer": "Invented policy", "citations": citations})
                self.assertEqual(result["status"], "insufficient_evidence")
                self.assertEqual(result["sources"], [])

    def test_duplicate_citations_do_not_repeat_the_policy(self):
        result, _ = self.respond({"status": "answered", "citations": [1, 1]})
        self.assertEqual(result["answer"].count(self.doc.page_content), 1)
        self.assertEqual(len(result["sources"]), 1)

    def test_clarification_cannot_carry_policy_citations(self):
        result, _ = self.respond({"status": "clarify", "answer": "Where do you work?", "citations": [1]})
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_partial_answer_discloses_the_remaining_gap(self):
        result, _ = self.respond({"status": "answered", "citations": [1], "partial_answer": True})
        self.assertIn(self.doc.page_content, result["answer"])
        self.assertIn("do not verify the remaining part", result["answer"])

    def test_followup_context_reaches_the_selector(self):
        result, model = self.respond({"status": "clarify", "answer": "What type of leave do you need?"},
                                     question="California", previous_question="I need two weeks off.")
        context = json.loads(model.invoke.call_args.args[0][1][1])
        self.assertEqual(context["question"], "California")
        self.assertEqual(context["previous_question"], "I need two weeks off.")
        self.assertEqual(result["status"], "clarify")
        self.assertEqual(result["sources"], [])

    def test_evidence_only_mode_remains_available(self):
        with patch.object(rag, "chat_model", return_value=None):
            result = rag.respond({"question": "Process?", "documents": [self.doc]})["response"]
        self.assertEqual(result["status"], "evidence_only")

    def test_router_clarification_skips_retrieval_in_the_graph(self):
        model = Mock()
        model.invoke.return_value = SimpleNamespace(text=json.dumps({
            "status": "clarify", "missing_details": ["leave_reason"], "requested_facts": []}))
        with patch.object(rag, "chat_model", return_value=model), patch.object(rag, "retrieve_variant") as retrieve:
            result = rag.chat_graph.invoke({"question": "California", "previous_question": "Which local leave law applies to me?"})
        self.assertEqual(result["response"]["status"], "clarify")
        self.assertEqual(result["response"]["answer"], "Could you provide the reason for your leave?")
        self.assertEqual(result["response"]["sources"], [])
        retrieve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
