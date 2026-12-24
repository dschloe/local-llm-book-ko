import threading
import time

import torch
from transformers import TextIteratorStreamer  # 첫 불러오기를 시험 시간에서 뺌

from fastapi.testclient import TestClient

from app.generate import ChatGenerator
from app.main import create_app
from tests.conftest import make_settings


class DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True):
        ids = torch.tensor([[1, 3, 4]], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return "".join("x" if int(i) not in {0, 1, 2} else "" for i in ids) or "x"


class Loaded:
    def __init__(self, model) -> None:
        self.model = model
        self.tokenizer = DummyTokenizer()


class Switch:
    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def has_adapter(self) -> bool:
        return True


def test_stream_thread_error_does_not_hang():
    class Boom:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            raise RuntimeError("가짜 메모리 부족")

    gen = ChatGenerator(Loaded(Boom()), Switch(), timeout_s=2.0)
    done = threading.Event()
    box: list[str] = []

    def run() -> None:
        try:
            list(gen.stream([{"role": "user", "content": "안녕"}], 4, 0.0, True))
            box.append("returned")
        except Exception as exc:
            box.append(type(exc).__name__)
        finally:
            done.set()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert done.wait(8.0)
    assert box == ["RuntimeError"]


def test_stream_waits_until_generate_ends_after_cancel():
    ended = threading.Event()

    class Slow:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            streamer = kwargs["streamer"]
            ids = kwargs["input_ids"]
            streamer.put(ids)
            streamer.put(torch.tensor([[5]], dtype=ids.dtype))
            time.sleep(1.2)
            streamer.end()
            ended.set()

    gen = ChatGenerator(Loaded(Slow()), Switch(), timeout_s=5.0)
    cancel = threading.Event()
    chunks: list[str] = []

    def consume() -> None:
        for piece in gen.stream([{"role": "user", "content": "안녕"}], 4, 0.0, True, cancel):
            chunks.append(piece)
            cancel.set()

    worker = threading.Thread(target=consume)
    worker.start()
    worker.join(timeout=0.4)
    assert worker.is_alive()
    assert not ended.is_set()
    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert ended.is_set()
    assert chunks


def _boom_client() -> TestClient:
    class Boom:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            raise RuntimeError("가짜 메모리 부족")

    gen = ChatGenerator(Loaded(Boom()), Switch(), timeout_s=2.0)
    app = create_app(settings=make_settings(timeout_s=2.0), generator=gen)
    return TestClient(app)


def test_generate_thread_error_does_not_hang():
    class Boom:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            raise RuntimeError("가짜 메모리 부족")

    gen = ChatGenerator(Loaded(Boom()), Switch(), timeout_s=2.0)
    try:
        gen.generate([{"role": "user", "content": "안녕"}], 4, 0.0, True)
        raised = False
    except RuntimeError:
        raised = True
    assert raised is True


def test_api_generate_thread_error_does_not_hang():
    with _boom_client() as client:
        started = time.monotonic()
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "안녕"}], "max_tokens": 4},
        )
        elapsed = time.monotonic() - started
    assert elapsed < 8.0
    assert response.status_code == 500
    assert "가짜 메모리 부족" not in response.text


def test_api_stream_thread_error_does_not_hang():
    with _boom_client() as client:
        started = time.monotonic()
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "안녕"}],
                "max_tokens": 4,
                "stream": True,
            },
        ) as response:
            text = "".join(response.iter_text())
        elapsed = time.monotonic() - started
    assert elapsed < 8.0
    assert "stream_error" in text
    assert "[DONE]" not in text
    assert '"finish_reason": "stop"' not in text


def test_api_compare_thread_error_does_not_hang():
    with _boom_client() as client:
        started = time.monotonic()
        response = client.post(
            "/v1/adapter/compare",
            json={"messages": [{"role": "user", "content": "안녕"}], "max_tokens": 4},
        )
        elapsed = time.monotonic() - started
    assert elapsed < 8.0
    assert response.status_code == 500
    assert "가짜 메모리 부족" not in response.text


def test_timeout_stops_generate():
    class UntilStop:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            streamer = kwargs["streamer"]
            ids = kwargs["input_ids"]
            streamer.put(ids)
            crit = kwargs["stopping_criteria"]
            t0 = time.time()
            while time.time() - t0 < 4.0:
                if crit(ids, None):
                    break
                time.sleep(0.05)
            streamer.end()

    gen = ChatGenerator(Loaded(UntilStop()), Switch(), timeout_s=0.3)
    started = time.monotonic()
    try:
        gen.generate([{"role": "user", "content": "안녕"}], 8, 0.0, True)
        raised = False
    except TimeoutError:
        raised = True
    elapsed = time.monotonic() - started
    assert raised is True
    assert elapsed < 3.0


def _tiny_generator() -> ChatGenerator:
    # 내려받지 않고 아주 작은 임의 가중치 모델을 만듦
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(config).eval()

    class CharTokenizer(DummyTokenizer):
        def decode(self, ids, skip_special_tokens=True, **kwargs):
            return "".join(chr(0xAC00 + int(i)) for i in ids)

    loaded = Loaded(model)
    loaded.tokenizer = CharTokenizer()
    return ChatGenerator(loaded, Switch(), timeout_s=20.0)


def test_real_generate_accepts_seed():
    gen = _tiny_generator()
    messages = [{"role": "user", "content": "안녕"}]
    first = gen.generate(messages, 12, 1.0, True, seed=7)
    again = gen.generate(messages, 12, 1.0, True, seed=7)
    other = gen.generate(messages, 12, 1.0, True, seed=8)
    assert first == again
    assert first != other


def test_real_generate_reports_length():
    gen = _tiny_generator()
    text = gen.generate([{"role": "user", "content": "안녕"}], 3, 0.0, True)
    assert text
    assert gen.last_finish_reason == "length"
