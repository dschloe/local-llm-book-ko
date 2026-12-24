import json

import httpx
import pytest

from app.mask import mask_obj
from tests.conftest import (
    ADMIN_KEY,
    EMP_KEY,
    HR_KEY,
    auth_header,
    completion,
    default_handler,
    make_client,
    make_settings,
)
from tests.test_review import _ingest

SECRET = "비밀값은 777임"
# 질문 번호에 777이 우연히 나올 수 있어 앞 단어까지 봄
LEAK = "비밀값은 777"
REFUSE = "관련 규정을 찾지 못해 답하지 않음"


def _is_answer_call(request: httpx.Request) -> bool:
    if not request.url.path.endswith("/chat/completions"):
        return False
    return "llama-guard" not in json.loads(request.content.decode("utf-8"))["model"]


def _tool_call(name: str, args) -> dict:
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return completion("", [{"id": "c1", "type": "function", "function": {"name": name, "arguments": raw}}])


def _raise_access(client, doc_id: str = "d1", access: str = "hr") -> None:
    # 답을 만드는 동안 문서 등급이 바뀐 상황을 저장소에서 바로 만듦
    state = client.app.state
    doc = state.store.get_document(doc_id)
    doc["access"] = access
    state.store.upsert_document(doc, [doc["text"]])
    state.store.mark_indexed(doc_id)
    state.retriever.reload()
    state.cache.clear()


def _scripted(replies: list, box: dict):
    # 생성 요청이 올 때마다 준비한 답을 차례로 냄. 함수면 불러서 답을 받음
    def handler(request: httpx.Request) -> httpx.Response:
        if not _is_answer_call(request):
            return default_handler(request)
        reply = replies[min(box.setdefault("n", 0), len(replies) - 1)]
        box["n"] += 1
        if callable(reply):
            reply = reply(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=reply)

    return handler


def _ask(client, question: str, key: str = EMP_KEY) -> httpx.Response:
    return client.post("/ask", json={"question": question}, headers=auth_header(key))


@pytest.mark.parametrize("answer", [SECRET, SECRET + " [1]", SECRET + " [9]"])
def test_z1_access_change_blocks_even_without_citation(tmp_path, answer):
    box = {}

    def first(_payload):
        _raise_access(box["client"])
        return completion(answer)

    with make_client(tmp_path, _scripted([first, completion(answer)], box)) as client:
        box["client"] = client
        assert _ingest(client, doc_id="d1", title="비밀", text="비밀값은 777이다.").status_code == 200
        one = _ask(client, "비밀값은 얼마인가")
        two = _ask(client, "비밀값은 얼마인가")
        saved = client.app.state.store.get_ask(one.json()["ask_id"])
    assert one.json()["status"] == "stale"
    assert one.json()["answer"] == REFUSE
    assert LEAK not in one.text and LEAK not in two.text
    assert LEAK not in saved["answer"]


def test_z1_access_change_of_document_found_by_tool(tmp_path):
    box = {}

    def second(_payload):
        _raise_access(box["client"], "bus")
        return completion("셔틀은 8시에 출발함")

    replies = [_tool_call("search_docs", {"query": "셔틀 버스 시간"}), second]
    with make_client(tmp_path, _scripted(replies, box), make_settings(tmp_path, top_k=1)) as client:
        box["client"] = client
        _ingest(client, doc_id="meal", title="식당", text="구내식당 점심 메뉴 안내")
        _ingest(client, doc_id="bus", title="셔틀", text="셔틀 버스 시간 은 8시 출발")
        response = _ask(client, "구내식당 점심 메뉴 안내")
    data = response.json()
    assert data["status"] == "stale"
    assert data["tools"] == []
    assert "8시" not in response.text and "bus" not in response.text


def test_z1_stream_is_checked_before_sending(tmp_path):
    box = {}

    def first(_payload):
        _raise_access(box["client"])
        return completion(SECRET)

    with make_client(tmp_path, _scripted([first], box)) as client:
        box["client"] = client
        _ingest(client, doc_id="d1", title="비밀", text="비밀값은 777이다.")
        response = client.post(
            "/ask",
            json={"question": "비밀값은 얼마인가", "stream": True},
            headers=auth_header(),
        )
    assert response.status_code == 200
    assert LEAK not in response.text
    assert '"refused": true' in response.text


def test_z1_cache_is_checked_when_read(tmp_path):
    box = {}
    with make_client(tmp_path, _scripted([completion(SECRET), completion(REFUSE)], box)) as client:
        _ingest(client, doc_id="d1", title="비밀", text="비밀값은 777이다.")
        assert LEAK in _ask(client, "비밀값은 얼마인가").text
        # 캐시를 비우지 않고 등급만 바꿈
        state = client.app.state
        kept = dict(state.cache._items)
        _raise_access(client)
        state.cache._items.update(kept)
        assert LEAK not in _ask(client, "비밀값은 얼마인가").text
    assert box["n"] == 2


def test_z1_reinserted_document_is_a_new_edition(tmp_path):
    # 지웠다 다시 넣으면 판 번호가 1로 돌아가도 다른 문서로 봐야 함
    box = {}

    def first(_payload):
        state = box["client"].app.state
        doc = state.store.get_document("d1")
        state.store.delete_document("d1")
        doc["text"] = "비밀값은 비어 있다."
        state.store.upsert_document(doc, [doc["text"]])
        state.store.mark_indexed("d1")
        state.retriever.reload()
        return completion(SECRET)

    with make_client(tmp_path, _scripted([first], box)) as client:
        box["client"] = client
        _ingest(client, doc_id="d1", title="비밀", text="비밀값은 777이다.")
        response = _ask(client, "비밀값은 얼마인가")
    assert response.json()["status"] == "stale"
    assert LEAK not in response.text


def test_z1_answer_without_any_ground_is_refused(tmp_path):
    with make_client(tmp_path, _scripted([completion(SECRET)], {})) as client:
        data = _ask(client, "비밀값은 얼마인가").json()
    assert data["refused"] is True
    assert data["answer"] == REFUSE


def test_z2_tool_record_has_no_document_text(tmp_path):
    replies = [
        _tool_call("search_docs", {"query": "연락처 010-3333-4444"}),
        _tool_call("calculator", {"expr": "12*3"}),
        _tool_call("calculator", "깨진 인자 010-5555-6666"),
        completion("담당자에게 문의함 [1]"),
    ]
    with make_client(tmp_path, _scripted(replies, {})) as client:
        _ingest(client, doc_id="d1", title="연락처", text="담당자 휴대전화는 010-1111-2222 이다.")
        response = _ask(client, "담당자 연락처")
    for raw in ("010-1111-2222", "010-3333-4444", "010-5555-6666", "휴대전화"):
        assert raw not in response.text
    assert response.json()["tools"] == [
        {"name": "search_docs", "arguments": {"query": "연락처 [phone]"}, "result": ["d1"]},
        {"name": "calculator", "arguments": {"expr": "12*3"}, "result": "36"},
        {"name": "calculator", "arguments": {}, "result": "오류"},
    ]


def test_z2_refused_answer_has_no_tool_record(tmp_path):
    replies = [_tool_call("search_docs", {"query": "연락처"}), completion(REFUSE)]
    with make_client(tmp_path, _scripted(replies, {})) as client:
        _ingest(client, doc_id="d1", title="연락처", text="담당자 휴대전화는 010-1111-2222 이다.")
        data = _ask(client, "담당자 연락처").json()
    assert data["refused"] is True
    assert data["tools"] == [] and data["citations"] == []


def test_z2_mask_obj_covers_numbers_and_keys():
    masked = mask_obj({"010-1111-2222": [9001011234567, True, 3, {"a": "01012345678"}]})
    assert masked == {"[phone]": ["[rrn]", True, 3, {"a": "[phone]"}]}


def test_z3_citation_numbers_continue_in_one_question(tmp_path):
    seen = {}

    def number_of(payload, title):
        # 모델이 실제로 받은 글에서 그 문단의 번호를 읽음
        text = payload["messages"][-1]["content"]
        return text.split(f"] [{title}]")[0].rsplit("[", 1)[1]

    def second(payload):
        seen["meal"] = number_of(payload, "식당")
        return _tool_call("search_docs", {"query": "셔틀 버스 시간"})

    def third(payload):
        seen["bus"] = number_of(payload, "셔틀")
        return completion(f"셔틀은 8시에 출발함 [{seen['bus']}]")

    replies = [_tool_call("search_docs", {"query": "구내식당 점심 메뉴"}), second, third]
    with make_client(tmp_path, _scripted(replies, {}), make_settings(tmp_path, top_k=1)) as client:
        _ingest(client, doc_id="meal", title="식당", text="구내식당 점심 메뉴 안내")
        _ingest(client, doc_id="bus", title="셔틀", text="셔틀 버스 시간 은 8시 출발")
        data = _ask(client, "구내식당 점심 메뉴 안내").json()
    # 이미 보여 준 식당 문단은 1번을 다시 쓰고 셔틀 문단은 2번을 받음
    assert seen == {"meal": "1", "bus": "2"}
    assert data["citations"] == [{"doc_id": "bus", "title": "셔틀"}]


def test_z3_several_numbers_in_one_bracket(tmp_path):
    with make_client(tmp_path, _scripted([completion("함께 적용함 [1, 2]")], {})) as client:
        _ingest(client, doc_id="a", title="하나", text="출장 규정 하나")
        _ingest(client, doc_id="b", title="둘", text="출장 규정 둘")
        data = _ask(client, "출장 규정").json()
    assert {row["doc_id"] for row in data["citations"]} == {"a", "b"}
    assert data["answer"] == "함께 적용함"


FORBIDDEN_CALLS = [
    ("POST", "/documents", {"doc_id": "x", "title": "x", "text": "x", "department": "x", "access": "public"}),
    ("DELETE", "/documents/hr_leave", None),
    ("GET", "/audit/verify", None),
]


@pytest.mark.parametrize("method,path,body", FORBIDDEN_CALLS)
def test_z4_forbidden_is_audited(client, method, path, body):
    response = client.request(method, path, json=body, headers=auth_header(EMP_KEY))
    assert response.status_code == 403
    rows = [row for row in client.app.state.audit.rows() if row["detail"].get("reason") == "forbidden"]
    assert len(rows) == 1
    assert rows[0]["role"] == "employee"
    assert rows[0]["detail"]["path"] == path


def test_z4_feedback_on_other_ask_is_audited(client):
    _ingest(client)
    asked = _ask(client, "연차 신청은 며칠 전까지인가").json()
    denied = client.post(
        "/feedback",
        json={"ask_id": asked["ask_id"], "vote": "down"},
        headers=auth_header(HR_KEY),
    )
    assert denied.status_code == 403
    last = client.app.state.audit.rows()[-1]
    assert last["event"] == "deny" and last["role"] == "hr"
    assert last["detail"]["reason"] == "forbidden"


def test_cached_answer_gets_its_own_ask_id(tmp_path):
    # 같은 역할의 다른 사람이 캐시된 답을 받아도 자기 질문으로 피드백을 남길 수 있음
    keys = f"{EMP_KEY}:employee,other-key:employee,{ADMIN_KEY}:admin"
    with make_client(tmp_path, settings=make_settings(tmp_path, api_keys=keys)) as client:
        _ingest(client)
        one = _ask(client, "연차 신청은 며칠 전까지인가").json()
        two = _ask(client, "연차 신청은 며칠 전까지인가", "other-key").json()
        assert one["answer"] == two["answer"] and one["ask_id"] != two["ask_id"]
        saved = client.post(
            "/feedback",
            json={"ask_id": two["ask_id"], "vote": "up"},
            headers=auth_header("other-key"),
        )
        rows = [row for row in client.app.state.audit.rows() if row["event"] == "ask"]
    assert saved.status_code == 200
    assert [row["detail"]["cached"] for row in rows] == [False, True]
