"""Нормовані TF-IDF вектори символьних триграм для невеликого українського корпусу."""

import hashlib
import json
import math
import os
import re
from collections import Counter
from functools import cached_property
from pathlib import Path


def trigrams(text: str) -> Counter:
    words = re.findall(r"\w+", text.casefold())
    return Counter(word[i:i+3] for word in words for i in range(max(1, len(word) - 2)) if len(word) > 1)


class KnowledgeBase:
    def __init__(self, client=None):
        self.client = client
        raw = Path(__file__).with_name("knowledge.json").read_bytes()
        self.documents = json.loads(raw)
        self.name = "hw3-shopping-tfidf-v1-" + hashlib.sha256(raw).hexdigest()[:12]
        frequency = Counter(term for doc in self.documents.values() for term in trigrams(doc))
        self.weights = {
            term: 1 + math.log((1 + len(self.documents)) / (1 + count))
            for term, count in sorted(frequency.items())
        }

    def vector(self, text: str) -> list[float]:
        counts = trigrams(text)
        values = [counts[t] * weight for t, weight in self.weights.items()]
        norm = math.hypot(*values)
        if not norm:
            raise ValueError("Немає спільних термінів з базою знань. Уточніть запит українською.")
        return [v / norm for v in values]

    @cached_property
    def collection(self):
        import chromadb

        if self.client is None:
            self.client = chromadb.HttpClient(host="127.0.0.1", port=int(os.getenv("HW3_CHROMA_PORT", "8088")))
        collection = self.client.get_or_create_collection(name=self.name, embedding_function=None)
        if collection.count() != len(self.documents):
            texts = list(self.documents.values())
            collection.upsert(ids=list(self.documents), documents=texts, embeddings=list(map(self.vector, texts)))
        if collection.count() != len(self.documents):
            raise RuntimeError("Неповний індекс ChromaDB.")
        return collection

    def search(self, query: str) -> dict:
        vector = self.vector(query)
        result = self.collection.query(query_embeddings=[vector], n_results=3, include=["documents", "distances"])
        return {"collection": self.name, "count": len(self.documents), "documents": [
            {"id": key, "text": doc, "distance": round(distance, 4)}
            for key, doc, distance in zip(result["ids"][0], result["documents"][0], result["distances"][0], strict=True)
        ]}
