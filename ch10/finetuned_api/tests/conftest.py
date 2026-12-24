from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.generate import FakeChatGenerator
from app.main import create_app
from app.settings import Settings


def make_settings(**overrides: Any) -> Settings:
    values = dict(
        model_id="kakaocorp/kanana-1.5-2.1b-instruct-2505",
        adapter_dir="../output/qlora_adapter",
        device="cpu",
        load_in_4bit=False,
        max_new_tokens=16,
        timeout_s=2.0,
        wait_s=0.2,
        fake_generator=True,
        default_temperature=0.0,
        max_prompt_chars=4096,
    )
    values.update(overrides)
    return Settings(**values)


def make_client(generator: FakeChatGenerator | None = None, settings: Settings | None = None) -> TestClient:
    settings = settings or make_settings()
    app = create_app(settings=settings, generator=generator or FakeChatGenerator())
    return TestClient(app)


@pytest.fixture
def prompt() -> str:
    return "비밀프롬프트_로그에_남기면_안됨"
