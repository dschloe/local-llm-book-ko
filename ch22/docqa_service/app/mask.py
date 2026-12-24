import re
import unicodedata

# 공백·점·구분 없음과 전각 숫자를 잡도록 넓힘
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


def mask_text(text: str) -> str:
    # 찾은 구간을 가림
    raw = text or ""
    spans = select_spans(find_spans(raw))
    masked = raw
    for span in sorted(spans, key=lambda row: -row["start"]):
        masked = masked[: span["start"]] + "[" + span["kind"] + "]" + masked[span["end"] :]
    return masked


def mask_obj(value):
    # 사전과 목록 안의 글, 숫자, 열쇠까지 가림
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, dict):
        return {mask_text(str(key)): mask_obj(item) for key, item in value.items()}
    if isinstance(value, list):
        return [mask_obj(item) for item in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        masked = mask_text(str(value))
        return masked if masked != str(value) else value
    return value


def contains_pii(text: str) -> bool:
    return bool(find_spans(text or ""))


def _is_email_char(ch: str) -> bool:
    return ch.isalnum() or ch in "._%+-@"


def _is_phoneish(ch: str) -> bool:
    folded = fold_digits(ch)
    return folded.isdigit() or folded in "-." or folded.isspace()


class StreamMasker:
    def __init__(self) -> None:
        self._raw = ""
        self._emitted = ""

    def push(self, chunk: str) -> str:
        # 조각 경계에 걸친 개인정보를 보류함
        self._raw += chunk or ""
        return self._emit(final=False)

    def finish(self) -> str:
        return self._emit(final=True)

    def _emit(self, final: bool) -> str:
        cut = len(self._raw) if final else self._safe_cut(self._raw)
        stable = mask_text(self._raw[:cut])
        if not stable.startswith(self._emitted):
            # 보류 구간이 줄어들며 앞부분이 바뀌면 아직 내보내지 않음
            return ""
        piece = stable[len(self._emitted) :]
        self._emitted = stable
        if final:
            self._raw = ""
            self._emitted = ""
        return piece

    def _safe_cut(self, text: str) -> int:
        if not text:
            return 0
        hold_from = len(text)
        spans = select_spans(find_spans(text))
        for span in spans:
            # 완성된 개인정보가 끝에 있으면 다음 글자에 따라 구간이 바뀔 수 있음
            if span["end"] == len(text):
                hold_from = min(hold_from, span["start"])
        i = len(text)
        while i > 0 and _is_phoneish(text[i - 1]):
            i -= 1
        if i < len(text) and any(fold_digits(ch).isdigit() for ch in text[i:]):
            hold_from = min(hold_from, i)
        j = len(text)
        while j > 0 and _is_email_char(text[j - 1]):
            j -= 1
        if j < len(text):
            # 메일 후보가 이어질 수 있으면 그 시작부터 보류함
            hold_from = min(hold_from, j)
        # 자르는 자리가 찾은 구간 안이면 그 구간 앞으로 물림
        for span in reversed(spans):
            if span["start"] < hold_from < span["end"]:
                hold_from = span["start"]
        return hold_from
