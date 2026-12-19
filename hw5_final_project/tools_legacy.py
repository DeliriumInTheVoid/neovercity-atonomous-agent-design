"""Адаптери схем і функцій попередніх ДЗ. Клієнт Qdrant не створюється."""

import hashlib
import json
import os
from functools import cached_property

from hw1_react_agent.tools import CurrentDateInput, FuelBudgetInput, estimate_fuel_budget, get_current_date
from hw2_plan_and_execute.knowledge import MODEL_NAME, PROJECT_DIR, KnowledgeBase
from hw2_plan_and_execute.schemas import BookingInput, KnowledgeInput, RouteInput, WebInput
from hw2_plan_and_execute.tools import plan_route, read_only_tools, search_web

from .settings import RUNTIME

SCHEMAS = {
    "estimate_fuel_budget": FuelBudgetInput, "get_current_date": CurrentDateInput,
    "plan_route": RouteInput, "search_web": WebInput,
    "book_stay": BookingInput, "search_knowledge": KnowledgeInput,
}


def read_tool(name, args):
    data = SCHEMAS[name].model_validate(args).model_dump()
    if name == "estimate_fuel_budget":
        return estimate_fuel_budget.invoke(data)
    return {"get_current_date": get_current_date, "plan_route": plan_route, "search_web": search_web}[name](**data)


class ChromaKnowledge(KnowledgeBase):
    @cached_property
    def client(self):
        import chromadb
        return chromadb.HttpClient(host="127.0.0.1", port=int(os.getenv("HW5_CHROMA_PORT", "8090")))

    @cached_property
    def model(self):
        from fastembed import TextEmbedding
        return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(RUNTIME / "models"), threads=2)

    def _ensure_collection(self):
        raw = (PROJECT_DIR / "knowledge.json").read_bytes()
        docs = json.loads(raw)
        version = hashlib.sha256(MODEL_NAME.encode() + raw).hexdigest()[:16]
        collection = self.client.get_or_create_collection(
            name=f"hw5-road-trip-{version}", embedding_function=None, metadata={"hnsw:space": "cosine"})
        if collection.count() != len(docs):
            texts = [f'{d["title"]}. {d["text"]}' for d in docs]
            collection.upsert(ids=[d["id"] for d in docs], documents=[d["text"] for d in docs],
                              metadatas=[{"title": d["title"], "source": d["source"]} for d in docs],
                              embeddings=[v.tolist() for v in self.model.embed(texts)])
        if collection.count() != len(docs):
            raise ValueError("Неповний індекс ChromaDB.")
        return collection, len(docs)

    def search_knowledge(self, query: str) -> dict:
        """Знайти три довідки про автоподорож. Сформулюй query англійською."""
        collection, count = self._ensure_collection()
        hits = collection.query(query_embeddings=[next(self.model.embed([query])).tolist()], n_results=3)
        documents = [{"id": key, "text": text, **meta, "distance": round(distance, 4)}
                     for key, text, meta, distance in zip(
                         *(hits[k][0] for k in ("ids", "documents", "metadatas", "distances")), strict=True)]
        return {"status": "ok", "provider": "ChromaDB", "query": query,
                "collection_size": count, "documents": documents}


knowledge_tool = read_only_tools(ChromaKnowledge())["search_knowledge"]
