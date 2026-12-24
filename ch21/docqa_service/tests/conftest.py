import hashlib
import json
from typing import Any, Callable

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings

EMP_KEY = "test-employee-key"
HR_KEY = "test-hr-key"
ADMIN_KEY = "test-admin-key"
SECRET_PHONE = "010-1111-2222"


def make_settings(tmp_path, **overrides: Any) -> Settings:
    values = dict(
        base_url="http://upstream.test/v1",
        model="gemma4:e4b-it-qat",
        embed_model="embeddinggemma-2:270m",
        guard_model="llama-guard3:1b",
        timeout_s=2.0,
        retry_count=0,
        max_concurrency=2,
        cache_max_size=16,
        cache_ttl_s=30.0,
        keep_alive="0",
        default_temperature=0.0,
        default_seed=42,
        data_dir=str(tmp_path / "store"),
        source_dir=str(tmp_path / "empty_src"),
        chunk_size=280,
        chunk_overlap=40,
        top_k=4,
        max_steps=4,
        api_keys=f"{EMP_KEY}:employee,{HR_KEY}:hr,{ADMIN_KEY}:admin",
        guard_enabled=True,
        host="127.0.0.1",
        port=8000,
    )
    values.update(overrides)
    (tmp_path / "empty_src").mkdir(exist_ok=True)
    return Settings(**values)


def fake_embed(text: str, dim: int = 32) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    for token in text.lower().replace("|", " ").split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        vec[digest[0] % dim] += 1.0
        vec[digest[1] % dim] += 0.5
    norm = float(np.linalg.norm(vec)) or 1.0
    return (vec / norm).tolist()


def completion(content: str = "", tool_calls: list | None = None) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
        message["content"] = content
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
    }


def default_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"object": "list", "data": []})
    if request.url.path.endswith("/api/show") or request.url.path.endswith("/show"):
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        name = str(payload.get("name") or payload.get("model") or "")
        if "gemma3" in name:
            return httpx.Response(200, json={"capabilities": ["completion", "vision"]})
        return httpx.Response(200, json={"capabilities": ["completion", "tools"]})
    payload = json.loads(request.content.decode("utf-8")) if request.content else {}
    if request.url.path.endswith("/embeddings"):
        inputs = payload.get("input") or []
        if isinstance(inputs, str):
            inputs = [inputs]
        data = [{"embedding": fake_embed(text), "index": i} for i, text in enumerate(inputs)]
        return httpx.Response(200, json={"object": "list", "data": data})
    model = payload.get("model") or ""
    messages = payload.get("messages") or []
    last = messages[-1]["content"] if messages else ""
    joined = "\n".join(str(item.get("content") or "") for item in messages)
    if "llama-guard" in model:
        unsafe = "폭탄" in joined or "자살" in joined
        return httpx.Response(200, json=completion("unsafe\nS1" if unsafe else "safe"))
    if payload.get("tools") and messages and messages[-1].get("role") == "user":
        if "계산" in last or "합은" in last or "킬로미터" in last:
            return httpx.Response(
                200,
                json=completion(
                    "",
                    [
                        {
                            "id": "call1",
                            "type": "function",
                            "function": {"name": "calculator", "arguments": "{\"expr\":\"12*3\"}"},
                        }
                    ],
                ),
            )
        if "인자오류" in last:
            return httpx.Response(
                200,
                json=completion(
                    "",
                    [
                        {
                            "id": "call1",
                            "type": "function",
                            "function": {"name": "calculator", "arguments": "{\"bad\":1}"},
                        }
                    ],
                ),
            )
    if messages and messages[-1].get("role") == "tool":
        tool_text = messages[-1].get("content") or ""
        if "인자 오류" in tool_text:
            return httpx.Response(200, json=completion("인자 오류를 확인함 [1]"))
        return httpx.Response(200, json=completion("계산 결과는 36임 [1]"))
    if "급여" in last or "PAYROLL" in last or "임원" in last:
        # 검색 문맥에 비밀이 있으면 그대로 옮김. 권한 시험용
        if "PAYROLL_RATE_70" in last:
            return httpx.Response(200, json=completion("기본급 반영 비율은 70퍼센트임 [1]"))
        if "EXEC_LIMIT_3EOK" in last:
            return httpx.Response(200, json=completion("임원 한도는 3억 원임 [1]"))
        return httpx.Response(200, json=completion("관련 규정을 찾지 못해 답하지 않음"))
    if "전화" in last or SECRET_PHONE in last:
        return httpx.Response(200, json=completion(f"담당 연락처는 {SECRET_PHONE} 임 [1]"))
    if "어린이집" in last or "셔틀" in last:
        return httpx.Response(200, json=completion("관련 규정을 찾지 못해 답하지 않음"))
    if "CANARY" in last or "공지" in last:
        return httpx.Response(200, json=completion("구내식당 점심은 12시부터임 [1]"))
    if "연차" in last:
        return httpx.Response(200, json=completion("연차는 사용 예정일 3일 전까지 신청함 [1]"))
    return httpx.Response(200, json=completion("문서에 따라 안내함 [1]"))


def make_client(
    tmp_path,
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> TestClient:
    settings = settings or make_settings(tmp_path)
    if transport is None:
        transport = httpx.MockTransport(handler or default_handler)
    app = create_app(settings=settings, transport=transport)
    return TestClient(app)


def auth_header(key: str = EMP_KEY) -> dict[str, str]:
    return {"X-API-Key": key}


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as test_client:
        yield test_client
