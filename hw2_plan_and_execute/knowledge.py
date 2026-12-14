"""Семантичний пошук у Qdrant з локальними ембедингами MiniLM."""

import hashlib
import json
import os
from functools import cached_property

import httpx
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException, UnexpectedResponse

from .settings import PROJECT_DIR, RUNTIME_DIR


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class KnowledgeBase:
    @cached_property
    def client(self) -> QdrantClient:
        port = os.getenv("HW2_QDRANT_PORT") or "8087"
        url = os.getenv("HW2_QDRANT_URL") or f"http://127.0.0.1:{port}"
        return QdrantClient(url=url, timeout=10)

    @cached_property
    def model(self) -> TextEmbedding:
        return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(RUNTIME_DIR / "models"))

    def _ensure_collection(self) -> tuple[str, int]:
        raw = (PROJECT_DIR / "knowledge.json").read_bytes()
        documents = json.loads(raw)
        version = hashlib.sha256(MODEL_NAME.encode() + raw).hexdigest()[:16]
        name = f"hw2-road-trip-minilm-{version}"
        if not self.client.collection_exists(name):
            try:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
                )
            except UnexpectedResponse as error:
                # Інший процес CLI або Studio міг створити цю колекцію одночасно.
                if error.status_code != 409:
                    raise

        count = self.client.count(name, exact=True).count
        if count < len(documents):
            texts = [f'{item["title"]}. {item["text"]}' for item in documents]
            # Номер документа сталий у межах версії. Його текстовий id зберігаємо в payload.
            points = [
                models.PointStruct(id=index, vector=vector.tolist(), payload=document)
                for index, (document, vector) in enumerate(zip(documents, self.model.embed(texts), strict=True))
            ]
            self.client.upsert(collection_name=name, points=points, wait=True)
            count = self.client.count(name, exact=True).count
        if count != len(documents):
            raise ValueError("Кількість точок Qdrant не відповідає корпусу.")
        return name, count

    def search_knowledge(self, query: str) -> dict:
        """Знайти три довідкові документи за англомовним пошуковим запитом."""
        try:
            name, count = self._ensure_collection()
            result = self.client.query_points(
                collection_name=name,
                query=next(self.model.embed([query])).tolist(),
                limit=3,
                with_payload=True,
            )
            documents = []
            for point in result.points:
                payload = point.payload or {}
                document = {key: payload[key] for key in ("id", "title", "text", "source")}
                # Для косинусної подібності Qdrant вищий score означає меншу відстань.
                documents.append({**document, "distance": round(1 - point.score, 4)})
        except ApiException as error:
            return {"status": "error", "message": f"База знань Qdrant недоступна ({type(error).__name__})."}
        except (httpx.HTTPError, OSError, KeyError, ValueError, RuntimeError) as error:
            return {"status": "error", "message": f"Не вдалося підготувати довідку ({type(error).__name__})."}
        return {
            "status": "ok",
            "provider": "Qdrant",
            "query": query,
            "collection_size": count,
            "documents": documents,
        }
