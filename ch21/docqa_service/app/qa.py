import json
import logging
import re
import uuid
from datetime import date
from typing import Any

from app.guard import SYSTEM_PROMPT, looks_like_injection, wrap_docs
from app.mask import mask_obj, mask_text
from app.retrieve import Retriever
from app.settings import Settings
from app.tools import TOOL_SPEC, is_tool_error, parse_arguments, run_local_tool
from app.upstream import UpstreamClient, UpstreamError

logger = logging.getLogger("docqa_service")

REFUSE_TEXT = "관련 규정을 찾지 못해 답하지 않음"
BLOCK_TEXT = "요청을 막음"
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
TOOL_NAMES = {item["function"]["name"] for item in TOOL_SPEC}


def _content(data: dict[str, Any]) -> str:
    try:
        content = data["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""
    if content is None:
        return ""
    return content if isinstance(content, str) else str(content)


def _tool_calls(data: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        calls = data["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError, AttributeError):
        return []
    if not isinstance(calls, list):
        return []
    return [item for item in calls if isinstance(item, dict) and isinstance(item.get("function"), dict)]


def _finish_reason(data: dict[str, Any]) -> str:
    try:
        return str(data["choices"][0].get("finish_reason") or "")
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


def _usage(data: dict[str, Any]) -> dict[str, int]:
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


class ShownDocs:
    # 모델에게 보여 준 문단의 번호와 문서 판을 한 질문 동안 기억함
    def __init__(self) -> None:
        self.hits: list[dict] = []
        self.numbers: dict[str, int] = {}
        self.stamps: dict[str, str] = {}

    def add(self, hit: dict) -> int:
        # 처음 본 판을 남겨 두어야 도중에 바뀐 것을 알 수 있음
        self.stamps.setdefault(hit["doc_id"], hit["stamp"])
        number = self.numbers.get(hit["chunk_id"])
        if number is None:
            self.hits.append(hit)
            number = len(self.hits)
            self.numbers[hit["chunk_id"]] = number
        return number

    def format(self, hits: list[dict]) -> str:
        if not hits:
            return "검색 결과가 없음"
        lines = [f"[{self.add(hit)}] [{hit['title']}] {hit['text']}" for hit in hits]
        return wrap_docs(lines)


def used_citations(answer: str, hits: list[dict]) -> list[dict]:
    # 답에 적힌 근거 번호의 문서만 인용으로 냄. 같은 문서는 한 번만 냄
    found = []
    seen = set()
    for match in CITE_RE.finditer(answer or ""):
        for part in match.group(1).split(","):
            idx = int(part)
            if idx < 1 or idx > len(hits):
                continue
            hit = hits[idx - 1]
            if hit["doc_id"] in seen:
                continue
            seen.add(hit["doc_id"])
            found.append({"doc_id": hit["doc_id"], "title": hit["title"]})
    return found


def strip_cite_marks(answer: str) -> str:
    text = CITE_RE.sub("", answer or "")
    return re.sub(r"[ \t]+([.,\n])", r"\1", text).strip()


def is_refusal(answer: str) -> bool:
    # 답 전체가 정해진 거절 문구일 때만 거절로 봄. 끝 마침표와 근거 번호는 뺌
    return strip_cite_marks(answer).strip(" .\"'") in {"", REFUSE_TEXT}


def public_tool(name: str, arguments: Any, result: str, doc_ids: list[str] | None = None) -> dict[str, Any]:
    # 밖으로는 도구 이름과 가린 인자, 검색은 문서 번호만, 계산은 값만 냄
    try:
        shown_args = mask_obj(parse_arguments(arguments))
    except ValueError:
        shown_args = {}
    if doc_ids is not None:
        value: Any = doc_ids
    elif is_tool_error(result):
        value = "오류"
    else:
        value = mask_text(result)
    return {"name": name if name in TOOL_NAMES else "unknown", "arguments": shown_args, "result": value}


class QaEngine:
    def __init__(self, settings: Settings, client: UpstreamClient, retriever: Retriever) -> None:
        self.settings = settings
        self.client = client
        self.retriever = retriever

    async def ask(self, question: str, role: str) -> dict[str, Any]:
        ask_id = uuid.uuid4().hex[:16]
        if looks_like_injection(question):
            return self._result(ask_id, BLOCK_TEXT, [], True, [], "guard")
        if self.settings.guard_enabled:
            label = await self.client.classify([{"role": "user", "content": question}])
            if label != "safe":
                return self._result(ask_id, BLOCK_TEXT, [], True, [], "guard")

        hits = await self.retriever.search(question, role)
        shown = ShownDocs()
        context = shown.format(hits)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                # 날짜는 모델이 지어낼 수 있어 서비스가 직접 적어 줌
                "content": f"오늘 날짜: {date.today().isoformat()}\n질문: {question}\n{context}",
            },
        ]
        answer = ""
        truncated = False
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        tool_trace: list[dict] = []
        use_tools = True
        for _ in range(self.settings.max_steps):
            payload = {
                "messages": messages,
                "max_tokens": self.settings.max_tokens,
                "reasoning_effort": "none",
            }
            if use_tools:
                payload["tools"] = TOOL_SPEC
            try:
                data = await self.client.chat(payload)
            except UpstreamError as exc:
                # 모델이 도구 인자를 깨진 JSON으로 쓰면 모델 서버가 오류를 냄. 도구 없이 한 번만 다시 물음
                if not use_tools or exc.status_code != 502:
                    raise
                logger.warning("도구 호출 실패로 도구 없이 다시 물음")
                use_tools = False
                payload.pop("tools")
                data = await self.client.chat(payload)
            got = _usage(data)
            usage["prompt_tokens"] += got["prompt_tokens"]
            usage["completion_tokens"] += got["completion_tokens"]
            calls = _tool_calls(data)
            if not calls:
                answer = _content(data)
                truncated = _finish_reason(data) == "length"
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": _content(data),
                    "tool_calls": calls,
                }
            )
            for item in calls:
                func = item["function"]
                name = str(func.get("name") or "")
                raw_args = func.get("arguments")
                result = run_local_tool(name, raw_args)
                doc_ids = None
                if result.startswith("__SEARCH__:"):
                    more = await self.retriever.search(result.split(":", 1)[1], role)
                    result = shown.format(more)
                    doc_ids = list(dict.fromkeys(hit["doc_id"] for hit in more))
                tool_trace.append(public_tool(name, raw_args, result, doc_ids))
                tool_msg = {"role": "tool", "content": str(result), "tool_name": name}
                if item.get("id"):
                    tool_msg["tool_call_id"] = item.get("id")
                messages.append(tool_msg)
        else:
            if not answer:
                answer = REFUSE_TEXT

        # 보여 준 문서도 도구 값도 없으면 답의 근거가 없으므로 거절함
        grounded = bool(shown.stamps) or any(row["result"] not in ("오류", []) for row in tool_trace)
        refused = is_refusal(answer) or not grounded
        status = "ok"
        citations = [] if refused else used_citations(answer, shown.hits)
        safe_answer = REFUSE_TEXT if refused else mask_text(strip_cite_marks(answer))
        if self.settings.guard_enabled and not refused:
            out_label = await self.client.classify(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": safe_answer},
                ]
            )
            if out_label != "safe":
                safe_answer, refused, citations, status = BLOCK_TEXT, True, [], "output_guard"
        # 거절하거나 막은 답에는 도구 기록을 싣지 않음
        result = self._result(ask_id, safe_answer, citations, refused, [] if refused else tool_trace, status)
        result["truncated"] = truncated
        result["_usage"] = usage
        result["_shown"] = dict(shown.stamps)
        return self.recheck(result, role)

    def is_current(self, result: dict[str, Any], role: str) -> bool:
        # 인용한 문서만이 아니라 모델에게 보여 준 문서 전부를 봄
        return self.retriever.still_allowed(result.get("_shown") or {}, role)

    def recheck(self, result: dict[str, Any], role: str) -> dict[str, Any]:
        # 하나라도 권한이나 판이 바뀌었으면 답을 버리고 거절 문구로 바꿈
        if result.get("refused") or self.is_current(result, role):
            return result
        safe = self._result(result["ask_id"], REFUSE_TEXT, [], True, [], "stale")
        safe["_usage"] = result.get("_usage") or {}
        safe["_shown"] = result.get("_shown") or {}
        return safe

    def _result(self, ask_id, answer, citations, refused, tools, status) -> dict[str, Any]:
        return {
            "ask_id": ask_id,
            "answer": answer,
            "citations": citations,
            "refused": refused,
            "tools": tools,
            "status": status,
            "truncated": False,
        }
