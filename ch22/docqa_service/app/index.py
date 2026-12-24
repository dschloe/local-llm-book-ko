from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchAny, PointStruct, VectorParams


class VectorIndex:
    def __init__(self, path: Path, collection: str = "chunks") -> None:
        self.path = path
        self.collection = collection
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(path))
        self.size: int | None = None

    def close(self) -> None:
        self.client.close()

    def ensure(self, size: int) -> None:
        self.size = size
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            current = info.config.params.vectors.size  # type: ignore[union-attr]
            if int(current) != int(size):
                self.client.delete_collection(self.collection)
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=size, distance=Distance.COSINE),
            )

    def replace_doc(self, doc_id: str, points: list[PointStruct]) -> None:
        self.delete_doc(doc_id)
        if points:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def delete_doc(self, doc_id: str) -> None:
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchAny(any=[doc_id]))]
            ),
        )

    def search(self, vector: list[float], allowed: set[str], limit: int) -> list[tuple[float, str]]:
        if not self.client.collection_exists(self.collection):
            return []
        query_filter = Filter(
            must=[FieldCondition(key="access", match=MatchAny(any=sorted(allowed)))]
        )
        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=query_filter,
            with_payload=True,
            limit=limit,
        )
        hits = []
        for point in result.points:
            payload = point.payload or {}
            chunk_id = str(payload.get("chunk_id", ""))
            hits.append((float(point.score), chunk_id))
        return hits
