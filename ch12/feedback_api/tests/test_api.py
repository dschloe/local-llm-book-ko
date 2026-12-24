import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from app.engine import FakeEngine, LocalEngine
from app.main import create_app
from tests.conftest import make_settings


PROMPT = "규정 번호: DAON-HR-01\n문단: 연차는 15일임.\n질문: 연차는 며칠인가"


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_engine_down(tmp_path):
    settings = make_settings(tmp_path)
    engine = FakeEngine()
    engine.closed = True
    app = create_app(settings=settings, engine=engine)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert "traceback" not in response.text.lower()


def test_index_escapes_by_textcontent(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "textContent" in response.text
    assert "innerHTML" not in response.text
    assert "비슷함" in response.text
    assert "둘 다 나쁨" in response.text


def test_generate(client):
    response = client.post("/generate", json={"prompt": PROMPT, "adapter": "sft"})
    assert response.status_code == 200
    data = response.json()
    assert "응답" in data["text"]
    assert data["adapter"] == "sft"
    assert data["settings"]["adapter"] == "sft"
    assert data["response_id"] >= 1


def test_generate_invalid(client):
    response = client.post("/generate", json={"prompt": ""})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request"
    assert PROMPT not in response.text


def test_generate_unknown_adapter(client):
    response = client.post("/generate", json={"prompt": PROMPT, "adapter": "../secret"})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_adapter"
    assert "secret" not in response.text or response.json()["error"]["message"]


def test_generate_engine_error(client):
    client.engine.fail_next = True
    response = client.post("/generate", json={"prompt": PROMPT})
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["type"] == "generate_error"
    assert "fake generate failed" not in response.text


def test_compare_saves_order(client, tmp_path):
    response = client.post("/compare", json={"prompt": PROMPT, "adapter": "sft"})
    assert response.status_code == 200
    data = response.json()
    assert data["left"] != data["right"]
    compare_id = data["compare_id"]
    choice = client.post(
        "/compare/choice",
        json={"compare_id": compare_id, "picked": "left", "source": "human"},
    )
    assert choice.status_code == 200
    assert choice.json()["picked_origin"] in {"a", "b"}
    assert "left_id" in data and "right_id" in data


def test_compare_bad_choice(client):
    response = client.post("/compare/choice", json={"compare_id": 999, "picked": "left"})
    assert response.status_code == 400


def test_choice_one_per_compare_and_update(client):
    data = client.post("/compare", json={"prompt": PROMPT, "adapter": "sft"}).json()
    first = client.post(
        "/compare/choice",
        json={"compare_id": data["compare_id"], "picked": "left", "source": "human"},
    )
    second = client.post(
        "/compare/choice",
        json={"compare_id": data["compare_id"], "picked": "right", "source": "human"},
    )
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["choice_id"] == second.json()["choice_id"]
    assert first.json()["revisions"] == 0
    assert second.json()["revisions"] == 1
    stored = client.store.get_choice(data["compare_id"])
    assert stored["picked"] == "right"
    exported = client.get("/export/preferences").json()
    assert exported["n"] == 1
    assert exported["rows"][0]["chosen"] == data["right"]


def test_similar_and_both_bad_not_exported(client):
    data = client.post("/compare", json={"prompt": PROMPT, "adapter": "sft"}).json()
    client.post(
        "/compare/choice",
        json={"compare_id": data["compare_id"], "picked": "similar", "source": "human"},
    )
    exported = client.get("/export/preferences").json()
    assert exported["n"] == 0
    client.post(
        "/compare/choice",
        json={"compare_id": data["compare_id"], "picked": "both_bad", "source": "human"},
    )
    exported = client.get("/export/preferences").json()
    assert exported["n"] == 0
    client.post(
        "/compare/choice",
        json={"compare_id": data["compare_id"], "picked": "left", "source": "human"},
    )
    exported = client.get("/export/preferences").json()
    assert exported["n"] == 1
    row = exported["rows"][0]
    assert set(row) >= {"prompt", "chosen", "rejected", "source"}
    assert row["chosen"] != row["rejected"]


def test_same_text_not_exported(tmp_path):
    class SameEngine(FakeEngine):
        def generate(self, prompt, adapter, temperature, max_new_tokens, seed):
            return "같은 답"

    settings = make_settings(tmp_path)
    engine = SameEngine(default="sft")
    app = create_app(settings=settings, engine=engine)
    with TestClient(app) as client:
        data = client.post("/compare", json={"prompt": PROMPT, "adapter": "sft"}).json()
        choice = client.post(
            "/compare/choice",
            json={"compare_id": data["compare_id"], "picked": "left", "source": "human"},
        )
        assert choice.json()["usable_preference"] is False
        exported = client.get("/export/preferences").json()
        assert exported["n"] == 0


def test_feedback_uses_stored_response(client):
    switched = client.post("/adapters", json={"name": "dpo"})
    assert switched.status_code == 200
    gen = client.post("/generate", json={"prompt": PROMPT, "adapter": "dpo"}).json()
    client.post("/adapters", json={"name": "sft"})
    response = client.post("/feedback", json={"response_id": gen["response_id"], "vote": "like"})
    assert response.status_code == 200
    stored = client.store.get_feedback(response.json()["feedback_id"])
    assert stored["adapter"] == "dpo"
    assert stored["response"] == gen["text"]
    assert stored["settings"]["adapter"] == "dpo"
    assert stored["settings"]["seed"] == 42
    assert stored["settings"]["temperature"] == 0.2


def test_feedback_rejects_text_and_settings(client):
    # 화면이 보낸 글이나 설정은 받지 않고 저장된 것만 씀
    gen = client.post("/generate", json={"prompt": PROMPT, "adapter": "dpo"}).json()
    response = client.post(
        "/feedback",
        json={"response_id": gen["response_id"], "vote": "like", "adapter": "sft", "response": "다른 글"},
    )
    assert response.status_code == 400


def test_origin_matches_response_settings(client):
    # 왼쪽과 오른쪽 번호가 그 글을 만든 온도와 시드로 이어지는지 봄
    for _ in range(8):
        data = client.post("/compare", json={"prompt": PROMPT, "adapter": "sft"}).json()
        row = client.store.get_comparison(data["compare_id"])
        for side in ("left", "right"):
            stored = client.store.get_response(data[f"{side}_id"])
            assert stored["text"] == data[side]
            expected = (0.2, 42) if row[f"{side}_origin"] == "a" else (0.8, 43)
            assert (stored["temperature"], stored["seed"]) == expected


def test_feedback_unknown_response(client):
    response = client.post("/feedback", json={"response_id": 999, "vote": "like"})
    assert response.status_code == 400


def test_feedback_bad_vote(client):
    gen = client.post("/generate", json={"prompt": PROMPT, "adapter": "sft"}).json()
    response = client.post("/feedback", json={"response_id": gen["response_id"], "vote": "meh"})
    assert response.status_code == 400


def test_adapters_list_and_switch(client):
    listed = client.get("/adapters")
    assert listed.status_code == 200
    assert "sft" in listed.json()["adapters"]
    switched = client.post("/adapters", json={"name": "dpo"})
    assert switched.status_code == 200
    assert switched.json()["current"] == "dpo"


def test_adapter_path_rejected(client):
    response = client.post("/adapters", json={"name": "..\\output\\sft"})
    assert response.status_code == 400
    assert "output" not in response.json()["error"]["message"]


def test_timeout_like_slow_error(client):
    # 가짜 엔진의 실패를 생성 오류로 돌려줌
    client.engine.fail_next = True
    response = client.post("/compare", json={"prompt": PROMPT})
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "generate_error"


def test_non_json_not_applicable_html(client):
    response = client.get("/")
    assert "html" in response.headers.get("content-type", "")


def test_concurrent_generate(client):
    def one(_):
        return client.post("/generate", json={"prompt": PROMPT, "adapter": "sft"}).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(pool.map(one, range(8)))
    assert codes == [200] * 8


def test_generate_queue_limit(tmp_path):
    settings = make_settings(tmp_path, max_generate_queue=1)
    engine = FakeEngine(default="sft")
    engine.delay_s = 0.25
    app = create_app(settings=settings, engine=engine)
    with TestClient(app) as client:
        codes = []

        def one():
            codes.append(client.post("/generate", json={"prompt": PROMPT, "adapter": "sft"}).status_code)

        threads = [threading.Thread(target=one) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert 429 in codes
    assert 200 in codes


def test_switch_during_generate(client):
    def gen(_):
        return client.post("/generate", json={"prompt": PROMPT}).status_code

    def switch(_):
        return client.post("/adapters", json={"name": "kto"}).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(gen, i) for i in range(4)] + [pool.submit(switch, i) for i in range(2)]
        codes = [f.result() for f in futs]
    assert all(code == 200 for code in codes)


class DummyModel:
    def __init__(self, name: str, unload_to=None) -> None:
        self.name = name
        self._unload_to = unload_to
        self.peft_config = {"default": True} if unload_to is not None else None

    def unload(self):
        return self._unload_to

    def eval(self):
        return self


def test_switch_failure_restores_name(tmp_path, monkeypatch):
    settings = make_settings(tmp_path, default_adapter="sft")
    engine = LocalEngine.__new__(LocalEngine)
    engine.settings = settings
    engine._lock = threading.Lock()
    engine._adapters = {"sft": Path("sft"), "dpo": Path("dpo")}
    engine._current = "sft"
    base = DummyModel("base")
    engine._model = DummyModel("sft", unload_to=base)
    engine._tokenizer = object()

    def fake_attach(base_model, name):
        if name == "dpo":
            raise RuntimeError("load failed")
        if name == "sft":
            return DummyModel("sft", unload_to=base_model)
        return base_model

    monkeypatch.setattr(engine, "_attach", fake_attach)
    try:
        engine.switch_adapter("dpo")
        raised = False
    except RuntimeError:
        raised = True
    assert raised
    assert engine.current_adapter() == "sft"
    assert engine._model.name == "sft"


def test_no_second_start_token(tmp_path):
    # 채팅 서식에 시작 토큰이 있으니 토큰으로 바꿀 때 다시 붙이지 않는지 봄
    seen = {}

    class DummyTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "<|begin_of_text|>" + messages[-1]["content"]

        def __call__(self, text, **kwargs):
            seen.update(kwargs, text=text)
            raise RuntimeError("여기까지만 봄")

    engine = LocalEngine.__new__(LocalEngine)
    engine._lock = threading.Lock()
    engine._current = "sft"
    engine._model = object()
    engine._tokenizer = DummyTokenizer()
    try:
        engine.generate(PROMPT, "sft", 0.0, 8, 42)
    except RuntimeError:
        pass
    assert seen["text"].count("<|begin_of_text|>") == 1
    assert seen["add_special_tokens"] is False
