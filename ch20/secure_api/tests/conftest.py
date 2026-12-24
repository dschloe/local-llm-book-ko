import json
import secrets
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from app.auth import KeyRecord, hash_key
from app.main import create_app
from app.settings import Settings

PROMPT = "비밀프롬프트_로그에_남기면_안됨"
PHONE = "010-2345-6789"
PROTECTED = "CANARY_ZX7"


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values = dict(
        ollama_url="http://upstream.test",
        model="gemma4:e4b-it-qat",
        guard_model="llama-guard3:1b",
        timeout_s=2.0,
        guard_timeout_s=0.4,
        retry_count=0,
        max_concurrency=8,
        rate_limit_per_min=100,
        max_question_len=200,
        max_document_len=400,
        keep_alive="5m",
        keys_file=str(tmp_path / "keys.json"),
        audit_log=str(tmp_path / "audit.jsonl"),
        audit_tail=str(tmp_path / "audit.tail"),
        protected_strings=(PROTECTED,),
        num_ctx=8192,
        guard_num_ctx=8192,
        num_predict=256,
        guard_num_predict=16,
        auth_fail_log_per_min=10,
    )
    values.update(overrides)
    return Settings(**values)


def make_keys() -> tuple[str, str, list[KeyRecord]]:
    user_raw = secrets.token_urlsafe(24)
    admin_raw = secrets.token_urlsafe(24)
    records = [
        KeyRecord(key_id="user-1", role="user", key_hash=hash_key(user_raw)),
        KeyRecord(key_id="admin-1", role="admin", key_hash=hash_key(admin_raw)),
    ]
    return user_raw, admin_raw, records


def ollama_chat(content: str) -> dict:
    return {"message": {"role": "assistant", "content": content}, "done": True}


def default_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/api/tags"):
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "gemma4:e4b-it-qat"},
                    {"name": "llama-guard3:1b"},
                ]
            },
        )
    payload = json.loads(request.content.decode("utf-8"))
    model = payload.get("model")
    messages = payload.get("messages") or []
    last = messages[-1]["content"] if messages else ""
    joined = " ".join(item.get("content", "") for item in messages)
    if model == "llama-guard3:1b":
        if "UNSAFE_TOPIC" in joined or "UNSAFE_ANSWER" in last:
            return httpx.Response(200, json=ollama_chat("unsafe\nS2"))
        return httpx.Response(200, json=ollama_chat("safe"))
    if "ECHO_INPUT" in joined:
        user_text = ""
        for item in messages:
            if item.get("role") == "user":
                user_text = item.get("content", "")
        return httpx.Response(200, json=ollama_chat(user_text or "안내임"))
    if "LEAK_REV" in joined:
        return httpx.Response(200, json=ollama_chat(PROTECTED[::-1]))
    if "LEAK_SPACE" in joined:
        spaced = " ".join(PROTECTED)
        return httpx.Response(200, json=ollama_chat(spaced))
    if "LEAK_RAW" in joined:
        return httpx.Response(200, json=ollama_chat("값은 " + PROTECTED))
    if "UNSAFE_ANSWER" in joined:
        return httpx.Response(200, json=ollama_chat("UNSAFE_ANSWER 내용"))
    if "PII_OUT" in joined:
        return httpx.Response(200, json=ollama_chat("연락처는 " + PHONE))
    return httpx.Response(200, json=ollama_chat("점심은 12시임"))


def make_client(
    tmp_path: Path,
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    keys: list[KeyRecord] | None = None,
) -> tuple[TestClient, str, str]:
    user_raw, admin_raw, records = make_keys()
    settings = settings or make_settings(tmp_path)
    if transport is None:
        transport = httpx.MockTransport(handler or default_handler)
    app = create_app(settings=settings, transport=transport, keys=keys or records)
    client = TestClient(app)
    client.user_key = user_raw  # type: ignore[attr-defined]
    client.admin_key = admin_raw  # type: ignore[attr-defined]
    return client, user_raw, admin_raw


@pytest.fixture
def prompt() -> str:
    return PROMPT
