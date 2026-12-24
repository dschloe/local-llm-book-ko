import re
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

HEADER_RE = re.compile(r"^#?\s*다온테크 내부문서")
FOOTER_RE = re.compile(r"^다온테크 (인사팀|재무팀|정보보안팀|준법팀)")
# 줄 처음에 있는 조항 제목만 경계로 봄
ARTICLE_RE = re.compile(r"(?m)^제\d+조")
ALLOWED_SUFFIX = {".md", ".txt", ".pdf"}


def safe_filename(name: str) -> str:
    # 경로 조각을 떼고 파일 이름만 남김
    raw = (name or "").replace("\\", "/")
    if (not raw) or ("/" in raw) or (".." in raw):
        raise ValueError("파일 이름이 올바르지 않음")
    base = Path(raw).name
    if not base or base in {".", ".."}:
        raise ValueError("파일 이름이 올바르지 않음")
    if Path(base).suffix.lower() not in ALLOWED_SUFFIX:
        raise ValueError("허용하지 않는 형식임")
    return base


def pdf_page_count(data: bytes) -> int:
    reader = PdfReader(BytesIO(data))
    return len(reader.pages)


def extract_raw(filename: str, data: bytes, max_pdf_pages: int = 50) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        if len(reader.pages) > max_pdf_pages:
            raise ValueError("PDF 쪽수가 너무 큼")
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return data.decode("utf-8-sig")


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    kept = []
    blank = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if HEADER_RE.match(stripped) or FOOTER_RE.match(stripped):
            continue
        if stripped.startswith("## "):
            stripped = stripped[3:]
        elif stripped.startswith("# "):
            stripped = stripped[2:]
        if stripped == "":
            blank += 1
            if blank <= 1:
                kept.append("")
            continue
        blank = 0
        kept.append(stripped)
    return "\n".join(kept).strip() + "\n"


def _split_long(doc_id: str, start: int, text: str, title: str, max_chars: int) -> list[dict]:
    if max_chars <= 0 or len(text) <= max_chars:
        return [
            {
                "doc_id": doc_id,
                "start": start,
                "end": start + len(text),
                "text": text,
                "title": title,
            }
        ]
    chunks = []
    pos = 0
    while pos < len(text):
        piece = text[pos : pos + max_chars]
        chunks.append(
            {
                "doc_id": doc_id,
                "start": start + pos,
                "end": start + pos + len(piece),
                "text": piece,
                "title": title,
            }
        )
        pos += max_chars
    return chunks


def chunk_article(doc_id: str, text: str, max_chars: int = 800) -> list[dict]:
    matches = list(ARTICLE_RE.finditer(text))
    raw_chunks: list[dict] = []
    if not matches:
        body = text.strip()
        if not body:
            return []
        return _split_long(doc_id, 0, body, doc_id, max_chars)
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        head = text[: matches[0].start()].strip()
        raw_chunks.append(
            {
                "doc_id": doc_id,
                "start": 0,
                "end": matches[0].start(),
                "text": head,
                "title": doc_id,
            }
        )
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        piece = text[start:end].strip()
        if piece:
            raw_chunks.append(
                {
                    "doc_id": doc_id,
                    "start": start,
                    "end": end,
                    "text": piece,
                    "title": f"{doc_id} {match.group(0)}",
                }
            )
    chunks: list[dict] = []
    for item in raw_chunks:
        chunks.extend(_split_long(item["doc_id"], item["start"], item["text"], item["title"], max_chars))
    return chunks
