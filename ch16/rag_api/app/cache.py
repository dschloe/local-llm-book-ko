import re

import numpy as np

TOKEN_RE = re.compile(r"\d+|[가-힣]+|[A-Za-z]+")


def cache_keys(text: str) -> frozenset[str]:
    # 핵심 단어와 숫자를 뽑아 캐시 적중을 한 번 더 봄
    return frozenset(TOKEN_RE.findall((text or "").lower()))


class SemanticCache:
    def __init__(self, threshold: float, max_items: int = 32) -> None:
        self.threshold = threshold
        self.max_items = max(1, max_items)
        self.items: list[dict] = []

    def lookup(
        self,
        vector: np.ndarray,
        question: str,
        top_k: int,
        use_rerank: bool,
    ) -> dict | None:
        best = None
        best_sim = -1.0
        q_keys = cache_keys(question)
        for item in self.items:
            if item["top_k"] != top_k or item["use_rerank"] != use_rerank:
                continue
            sim = float(np.dot(vector, item["vector"]))
            if sim > best_sim:
                best_sim = sim
                best = item
        if best is None or best_sim < self.threshold:
            return None
        # 유사도만으로 돌려주지 않고 단어·숫자가 같은지 봄
        if best["keys"] != q_keys:
            return None
        return best

    def add(
        self,
        question: str,
        vector: np.ndarray,
        payload: dict,
        top_k: int,
        use_rerank: bool,
        index_version: int,
    ) -> None:
        self.items.append(
            {
                "question": question,
                "vector": vector,
                "payload": payload,
                "top_k": top_k,
                "use_rerank": use_rerank,
                "keys": cache_keys(question),
                "index_version": index_version,
            }
        )
        if len(self.items) > self.max_items:
            self.items = self.items[-self.max_items :]

    def clear(self) -> None:
        # 문서가 바뀌면 옛 답을 버림
        self.items = []

    def __len__(self) -> int:
        return len(self.items)
