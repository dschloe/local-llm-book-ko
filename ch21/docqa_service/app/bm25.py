import math
import re
from collections import Counter

from kiwipiepy import Kiwi

KEEP_TAGS = {"NNG", "NNP", "NNB", "NR", "NP", "VV", "VA", "SL", "SH", "SN", "XR"}
REG_NO = re.compile(r"DT-[A-Z]{2,3}-\d{3}", re.IGNORECASE)

_KIWI = None


def _kiwi() -> Kiwi:
    global _KIWI
    if _KIWI is None:
        kiwi = Kiwi()
        for word in ["다온ERP", "세이프박스", "게이트키퍼", "바로페이", "헬프나우", "다온테크"]:
            kiwi.add_user_word(word, "NNP")
        _KIWI = kiwi
    return _KIWI


def tokenize(text: str) -> list[str]:
    tokens = [match.group(0).lower() for match in REG_NO.finditer(text)]
    masked = REG_NO.sub(" ", text)
    for tok in _kiwi().tokenize(masked):
        if tok.tag in KEEP_TAGS or tok.tag.startswith("SL"):
            form = tok.form.lower()
            if form:
                tokens.append(form)
    return tokens


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    cleaned = re.sub(r"\n{2,}", "\n", text.strip())
    if len(cleaned) <= size:
        return [cleaned] if cleaned else []
    chunks = []
    start = 0
    step = max(1, size - overlap)
    while start < len(cleaned):
        piece = cleaned[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(cleaned):
            break
        start += step
    return chunks


def build_bm25(chunks: list[dict]) -> dict:
    tokenized = [tokenize(f"{row['reg_no']} {row['title']} {row['text']}") for row in chunks]
    df = Counter()
    for toks in tokenized:
        df.update(set(toks))
    lengths = [len(toks) for toks in tokenized]
    avgdl = float(sum(lengths) / len(lengths)) if lengths else 0.0
    tfs = [Counter(toks) for toks in tokenized]
    return {"tfs": tfs, "df": df, "lengths": lengths, "avgdl": avgdl, "n": len(chunks)}


def _idf(df: Counter, n_docs: int, term: str) -> float:
    n_q = df.get(term, 0)
    return math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))


def bm25_score(stats: dict, query_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
    score = 0.0
    tf = stats["tfs"][doc_idx]
    dl = stats["lengths"][doc_idx]
    avgdl = stats["avgdl"] if stats["avgdl"] else 1.0
    for term in query_tokens:
        freq = tf.get(term, 0)
        if freq == 0:
            continue
        idf = _idf(stats["df"], stats["n"], term)
        denom = freq + k1 * (1.0 - b + b * dl / avgdl)
        score += idf * (freq * (k1 + 1.0) / denom)
    return score


def bm25_rank(stats: dict, chunks: list[dict], query: str, allowed: set[str], topn: int = 10) -> list[tuple[float, int]]:
    q_toks = tokenize(query)
    scored = []
    for i, row in enumerate(chunks):
        if row["access"] not in allowed:
            continue
        score = bm25_score(stats, q_toks, i)
        # 점수가 0인 문단은 순위에서 뺌
        if score > 0:
            scored.append((score, i))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[:topn]


def rrf_fuse(rank_lists: list[list[tuple[float, int]]], k: int = 60, topn: int = 10) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked in rank_lists:
        for rank, item in enumerate(ranked, start=1):
            idx = item[1]
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [(score, idx) for idx, score in fused[:topn]]
