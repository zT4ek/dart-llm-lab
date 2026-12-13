"""No model weights, PDF files or network access required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from rag_core import RagService
from rag_core.settings import RagSettings
from rag_core.vllm_client import VllmChatClient


class ServiceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.service = RagService(RagSettings(faiss_dir=Path(temp.name)))
        self.service.chat_client.complete_prompt = Mock(return_value="10억 원")

    def test_missing_index(self):
        self.assertFalse(self.service.is_database_ready())
        result = self.service.query("매출은?")
        self.assertEqual(result["sources"], [])
        self.assertIn("PDF", result["answer"])
        self.service.chat_client.complete_prompt.assert_not_called()

    def test_empty_retrieval(self):
        self.service.retriever.retrieve = Mock(return_value=([], {}))
        self.assertFalse(self.service.query("매출은?")["sources"])
        self.service.chat_client.complete_prompt.assert_not_called()

    def test_follow_up_and_citation(self):
        doc = SimpleNamespace(page_content="매출액 10억 원", metadata={"source": "test/공시.pdf", "page": 7})
        retrieve = self.service.retriever.retrieve = Mock(return_value=([doc], {}))
        history = [{"role": "user", "content": "가상기업의 실적은?"}]
        result = self.service.query("매출은?", history)
        self.assertIn("가상기업", retrieve.call_args.args[0])
        self.assertIn(doc.page_content, str(self.service.chat_client.complete_prompt.call_args))
        self.assertEqual(result, {"answer": "10억 원", "sources": [
            {"file": "공시.pdf", "page": 7, "content": doc.page_content}
        ]})

    def test_clean_output(self):
        self.assertEqual(VllmChatClient.clean_output("<think>초안</think>답변<|im_end|>"), "답변")
