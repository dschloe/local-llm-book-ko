from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.engine import FakeEngine
from app.main import create_app
from app.settings import Settings


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        host="127.0.0.1",
        port=8000,
        model_id="kakaocorp/kanana-1.5-2.1b-instruct-2505",
        load_in_4bit=True,
        max_new_tokens=32,
        temperature_a=0.2,
        temperature_b=0.8,
        seed=42,
        db_path=str(tmp_path / "feedback.sqlite"),
        adapter_dir=str(tmp_path / "adapters"),
        default_adapter="sft",
        fake_engine=True,
        max_generate_queue=4,
    )
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def client(tmp_path: Path):
    settings = make_settings(tmp_path)
    engine = FakeEngine(default="sft")
    app = create_app(settings=settings, engine=engine)
    with TestClient(app) as test_client:
        test_client.engine = engine
        test_client.store = app.state.store
        yield test_client
