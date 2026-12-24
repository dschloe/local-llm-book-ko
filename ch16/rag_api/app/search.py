import math
from collections import Counter, defaultdict

import numpy as np
from kiwipiepy import Kiwi

KEEP_TAGS = {"NNG", "NNP", "NNB", "NR", "NP", "VV", "VA", "SL", "SH", "SN", "XR"}
USER_WORDS = ["다온ERP", "세이프박스", "게이트키퍼", "헬프나우", "다온테크"]


def make_kiwi() -> Kiwi:
    kiwi = Kiwi()
    for word in USER_WORDS:
        kiwi.add_user_word(word, "NNP")
    return kiwi


def tokenize(kiwi: Kiwi, text: str) -> list[str]:
    tokens = []
    for tok in kiwi.tokenize(text):
        if tok.tag in KEEP_TAGS or tok.tag.startswith("SL"):
            form = tok.form.lower()
            if form:
                tokens.append(form)
    return tokens


def build_stats(kiwi: Kiwi, chunks: list[dict]) -> dict:
    tokenized = [tokenize(kiwi, c["text"]) for c in chunks]
    df = Counter()
    for toks in tokenized:
        df.update(set(toks))
    lengths = [len(toks) for toks in tokenized]
    avgdl = float(np.mean(lengths)) if lengths else 0.0
    return {
        "tfs": [Counter(toks) for toks in tokenized],
        "df": df,
        "lengths": lengths,
        "avgdl": avgdl,
        "n": len(chunks),
    }


class HybridIndex:
    def __init__(
        self,
        kiwi: Kiwi | None = None,
        chunks: list[dict] | None = None,
        vectors: np.ndarray | None = None,
        stats: dict | None = None,
        version: int = 0,
    ) -> None:
        self.kiwi = kiwi or make_kiwi()
        self.chunks: list[dict] = list(chunks or [])
        self.vectors: np.ndarray | None = None if vectors is None else np.array(vectors, dtype=np.float32)
        self.stats: dict | None = stats
        self.version = version

    def tokenize(self, text: str) -> list[str]:
        return tokenize(self.kiwi, text)

    def build(self, chunks: list[dict], vectors: np.ndarray) -> "HybridIndex":
        # 새 색인 객체를 만들어 통째로 갈아 끼움
        built_chunks = list(chunks)
        built_vectors = np.array(vectors, dtype=np.float32)
        stats = build_stats(self.kiwi, built_chunks)
        return HybridIndex(
            kiwi=self.kiwi,
            chunks=built_chunks,
            vectors=built_vectors,
            stats=stats,
            version=self.version + 1,
        )

    def clear(self) -> "HybridIndex":
        return HybridIndex(kiwi=self.kiwi, version=self.version + 1)

    def bm25_rank(self, query: str, topn: int = 8) -> list[tuple[float, int]]:
        if not self.stats:
            return []
        q_toks = self.tokenize(query)
        scored = []
        for i in range(self.stats["n"]):
            score = 0.0
            tf = self.stats["tfs"][i]
            dl = self.stats["lengths"][i]
            avgdl = self.stats["avgdl"] if self.stats["avgdl"] else 1.0
            for term in q_toks:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                n_q = self.stats["df"].get(term, 0)
                idf = math.log(1.0 + (self.stats["n"] - n_q + 0.5) / (n_q + 0.5))
                denom = freq + 1.5 * (1.0 - 0.75 + 0.75 * dl / avgdl)
                score += idf * (freq * 2.5 / denom)
            # 점수 0인 조각은 뺌
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[:topn]

    def vector_rank(self, query_vector: np.ndarray, topn: int = 8) -> list[tuple[float, int]]:
        if self.vectors is None or len(self.chunks) == 0:
            return []
        scores = self.vectors @ query_vector
        order = np.argsort(-scores)
        return [(float(scores[i]), int(i)) for i in order[:topn]]

    def hybrid(self, query: str, query_vector: np.ndarray, topn: int = 5) -> list[tuple[float, int]]:
        fused = defaultdict(float)
        for ranked in (self.vector_rank(query_vector, topn=8), self.bm25_rank(query, topn=8)):
            for rank, item in enumerate(ranked, start=1):
                fused[item[1]] += 1.0 / (60 + rank)
        items = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
        return [(score, idx) for idx, score in items[:topn]]
