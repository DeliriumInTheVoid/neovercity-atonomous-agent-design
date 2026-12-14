"""Перевірка контракту RAG без Docker, завантаження MiniLM та викликів LLM."""

import json
import os
import unittest
from array import array
from unittest.mock import Mock, patch

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from .knowledge import KnowledgeBase
from .settings import PROJECT_DIR
from .tools import read_only_tools


class KnowledgeTest(unittest.TestCase):
    def setUp(self):
        self.knowledge = KnowledgeBase()
        self.knowledge.client = QdrantClient(":memory:")
        self.addCleanup(self.knowledge.client.close)
        self.knowledge.model = Mock()
        self.knowledge.model.embed.side_effect = self.embed
        self.tool = read_only_tools(self.knowledge)["search_knowledge"]

    @staticmethod
    def embed(texts):
        # Три різні кути з вектором запиту дають передбачуваний порядок і відстані.
        for text in texts:
            if "insurance" in text:
                xy = [1, 0]
            elif text.startswith("Vehicle registration"):
                xy = [4, 3]
            elif text.startswith("Driving licences"):
                xy = [3, 4]
            else:
                xy = [0, 1]
            yield array("f", xy + [0] * 382)

    def test_top_three_payload_distance_and_reuse(self):
        result = self.tool.invoke({"query": "motor insurance"})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["provider"], "Qdrant")
        self.assertEqual(result["collection_size"], 10)
        self.assertEqual(
            [(doc["id"], doc["distance"]) for doc in result["documents"]],
            [("motor-insurance", 0), ("vehicle-registration", 0.2), ("driving-licence", 0.4)],
        )
        self.assertTrue(all(doc["source"].startswith("https://") and doc["text"] and doc["title"]
                            for doc in result["documents"]))
        self.assertEqual(self.tool.invoke({"query": "motor insurance"}), result)
        calls = self.knowledge.model.embed.call_args_list
        self.assertEqual([len(call.args[0]) for call in calls], [10, 1, 1])

    def test_retry_after_interrupted_indexing(self):
        with patch.object(self.knowledge.client, "upsert", side_effect=ResponseHandlingException(TimeoutError())):
            self.assertEqual(self.tool.invoke({"query": "motor insurance"})["status"], "error")
        recovered = self.tool.invoke({"query": "motor insurance"})
        self.assertEqual(recovered["collection_size"], 10)
        self.assertEqual(recovered["documents"][0]["id"], "motor-insurance")
        self.assertEqual(len(self.knowledge.client.get_collections().collections), 1)

    def test_updated_corpus_uses_another_collection(self):
        original = self.tool.invoke({"query": "motor insurance"})
        documents = json.loads((PROJECT_DIR / "knowledge.json").read_bytes())
        insurance = next(doc for doc in documents if doc["id"] == "motor-insurance")
        insurance["title"] = "Updated motor insurance"
        with patch("hw2_plan_and_execute.knowledge.PROJECT_DIR") as folder:
            (folder / "knowledge.json").read_bytes.return_value = json.dumps(documents).encode()
            updated = self.tool.invoke({"query": "motor insurance"})
        self.assertEqual(updated["documents"][0]["title"], insurance["title"])
        self.assertEqual(len(self.knowledge.client.get_collections().collections), 2)
        self.assertEqual(self.tool.invoke({"query": "motor insurance"}), original)

    def test_unavailable_server_returns_tool_error_before_embedding(self):
        with patch.object(self.knowledge.client, "collection_exists",
                          side_effect=ResponseHandlingException(ConnectionError())):
            result = self.tool.invoke({"query": "motor insurance"})
        self.assertEqual(result["status"], "error")
        self.assertIn("Qdrant", result["message"])
        self.knowledge.model.embed.assert_not_called()

    def test_lazy_client_and_endpoint_override(self):
        with (
            patch.dict(os.environ, HW2_QDRANT_PORT="9999", HW2_QDRANT_URL=""),
            patch("hw2_plan_and_execute.knowledge.QdrantClient") as connect,
        ):
            knowledge = KnowledgeBase()
            read_only_tools(knowledge)
            connect.assert_not_called()
            self.assertIs(knowledge.client, connect.return_value)
            self.assertEqual(connect.call_args.kwargs["url"], "http://127.0.0.1:9999")
            os.environ["HW2_QDRANT_URL"] = "http://qdrant:6333"
            self.assertIs(KnowledgeBase().client, connect.return_value)
            self.assertEqual(connect.call_args.kwargs["url"], "http://qdrant:6333")
