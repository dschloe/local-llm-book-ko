import re
import unicodedata

# 서비스는 공백·점·구분 없음과 전각 숫자를 잡도록 넓힘
# ch20_01은 하이픈이 있는 형식만 봄
PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"01[016789](?:[-\s.]?\d{3,4})(?:[-\s.]?\d{4})"
    r"|0\d{1,2}-\d{3,4}-\d{4}"
    r")(?!\d)"
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RRN_RE = re.compile(r"(?<!\d)\d{6}-?[1-8]\d{6}(?!\d)")

PATTERNS = [
    ("phone", PHONE_RE),
    ("email", EMAIL_RE),
    ("rrn", RRN_RE),
]


def fold_digits(text: str) -> str:
    # 전각 숫자와 구분 기호를 반각으로 맞춤. 글자 수는 같게 둠
    chars = []
    for ch in str(text):
        folded = unicodedata.normalize("NFKC", ch)
        chars.append(folded if len(folded) == 1 else ch)
    return "".join(chars)


def find_spans(text: str) -> list[dict]:
    # 형식에 맞는 구간을 찾음. 위치는 원래 글 기준임
    raw = str(text)
    folded = fold_digits(raw)
    found = []
    for kind, pattern in PATTERNS:
        source = folded if kind != "email" else raw
        for match in pattern.finditer(source):
            start, end = match.start(), match.end()
            found.append(
                {
                    "kind": kind,
                    "value": raw[start:end],
                    "start": start,
                    "end": end,
                }
            )
    found.sort(key=lambda row: row["start"])
    return found


def select_spans(spans: list[dict]) -> list[dict]:
    # 겹치면 긴 구간만 남김
    ordered = sorted(spans, key=lambda row: (-(row["end"] - row["start"]), row["start"]))
    kept = []
    for span in ordered:
        overlap = False
        for prev in kept:
            if not (span["end"] <= prev["start"] or span["start"] >= prev["end"]):
                overlap = True
                break
        if not overlap:
            kept.append(span)
    kept.sort(key=lambda row: row["start"])
    return kept


def mask_text(text: str) -> tuple[str, list[dict]]:
    # 찾은 구간을 가림
    spans = select_spans(find_spans(text))
    masked = text
    for span in sorted(spans, key=lambda row: -row["start"]):
        masked = masked[: span["start"]] + "[" + span["kind"] + "]" + masked[span["end"] :]
    return masked, spans
