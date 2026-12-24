import hashlib

from qdrant_client.models import PointStruct

from app.auth import allowed_access
from app.bm25 import bm25_rank, build_bm25, chunk_text, rrf_fuse
from app.index import VectorIndex
from app.settings import Settings
from app.store import DocStore, doc_stamp
from app.upstream import UpstreamClient


def as_query(text: str) -> str:
    return f"task: search result | query: {text.strip()}"


def as_document(title: str, text: str) -> str:
    return f"title: {title.strip()} | text: {text.strip()}"


class Retriever:
    def __init__(self, settings: Settings, store: DocStore, index: VectorIndex, client: UpstreamClient) -> None:
        self.settings = settings
        self.store = store
        self.index = index
        self.client = client
        self._chunks: list[dict] = []
        self._bm25 = build_bm25([])
        self.meta_error = False

    def reload(self) -> None:
        self._chunks = self.store.list_chunks()
        self._bm25 = build_bm25(self._chunks)

    def check_meta(self) -> None:
        meta = self.store.get_meta()
        if not meta:
            self.meta_error = False
            return
        expected = {
            "embed_model": self.settings.embed_model,
            "chunk_size": str(self.settings.chunk_size),
            "chunk_overlap": str(self.settings.chunk_overlap),
        }
        for key, value in expected.items():
            if meta.get(key) and meta.get(key) != value:
                self.meta_error = True
                raise ValueError("색인 설정이 달라 거절함")
        self.meta_error = False

    def write_meta(self) -> None:
        self.store.set_meta(
            {
                "embed_model": self.settings.embed_model,
                "chunk_size": str(self.settings.chunk_size),
                "chunk_overlap": str(self.settings.chunk_overlap),
            }
        )

    async def ingest(self, doc: dict) -> str:
        if self.meta_error:
            raise ValueError("색인 설정이 달라 거절함")
        self.check_meta()
        if self.store.is_unchanged(doc):
            return "unchanged"
        chunks = chunk_text(doc["text"], self.settings.chunk_size, self.settings.chunk_overlap)
        # 임베딩을 먼저 하고, 색인까지 끝난 뒤에만 완료로 표시함
        vectors = await self.client.embed([as_document(doc["title"], chunk) for chunk in chunks] or [as_document(doc["title"], "")])
        if not vectors:
            raise ValueError("임베딩이 비어 있음")
        status = self.store.upsert_document(doc, chunks)
        self.index.ensure(len(vectors[0]))
        points = []
        stored = [row for row in self.store.list_chunks() if row["doc_id"] == doc["doc_id"]]
        # indexed=0이면 list_chunks에 안 나오므로 방금 넣은 청크를 직접 읽음
        if not stored:
            stored = []
            current = self.store.get_document(doc["doc_id"])
            for i, chunk in enumerate(chunks):
                stored.append(
                    {
                        "chunk_id": f"{doc['doc_id']}::{i}",
                        "doc_id": doc["doc_id"],
                        "title": doc["title"],
                        "text": chunk,
                        "access": doc["access"],
                        "department": doc["department"],
                        "version": (current or {}).get("version", 1),
                    }
                )
        for row, vector in zip(stored, vectors):
            point_id = int(hashlib.sha256(row["chunk_id"].encode("utf-8")).hexdigest()[:15], 16)
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "chunk_id": row["chunk_id"],
                        "doc_id": row["doc_id"],
                        "title": row["title"],
                        "access": row["access"],
                        "department": row["department"],
                        "text": row["text"],
                    },
                )
            )
        self.index.replace_doc(doc["doc_id"], points)
        self.store.mark_indexed(doc["doc_id"])
        self.write_meta()
        self.reload()
        return status

    async def delete(self, doc_id: str) -> bool:
        ok = self.store.delete_document(doc_id)
        if ok:
            self.index.delete_doc(doc_id)
            self.reload()
        return ok

    async def search(self, query: str, role: str, top_k: int | None = None) -> list[dict]:
        allowed = set(allowed_access(role))
        k = top_k or self.settings.top_k
        if k <= 0:
            return []
        # 임베딩을 기다리는 동안 색인이 바뀔 수 있어 먼저 기다린 뒤 한 번에 찾음
        vectors = await self.client.embed([as_query(query)])
        if not self._chunks:
            self.reload()
        bm25_hits = bm25_rank(self._bm25, self._chunks, query, allowed, topn=max(k * 3, 8))
        vector_hits_raw = self.index.search(vectors[0], allowed, limit=max(k * 3, 8))
        id_to_idx = {row["chunk_id"]: i for i, row in enumerate(self._chunks)}
        vector_hits = []
        for score, chunk_id in vector_hits_raw:
            idx = id_to_idx.get(chunk_id)
            if idx is None:
                continue
            if self._chunks[idx]["access"] not in allowed:
                continue
            vector_hits.append((score, idx))
        fused = rrf_fuse([vector_hits, bm25_hits], topn=k)
        results = []
        for score, idx in fused:
            row = self._chunks[idx]
            if row["access"] not in allowed:
                continue
            results.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "text": row["text"],
                    "access": row["access"],
                    "stamp": doc_stamp(row),
                    "score": score,
                }
            )
        return results

    def still_allowed(self, stamps: dict[str, str], role: str) -> bool:
        # 보여 준 문서의 권한과 판이 그대로인지 지금 저장된 값으로 봄
        allowed = allowed_access(role)
        for doc_id, stamp in stamps.items():
            current = self.store.get_document(doc_id)
            if current is None or int(current.get("indexed") or 0) != 1:
                return False
            if current["access"] not in allowed or doc_stamp(current) != stamp:
                return False
        return True
