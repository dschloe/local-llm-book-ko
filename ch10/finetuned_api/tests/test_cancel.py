import threading

from app.generate import FakeChatGenerator


def test_fake_generate_stops_when_cancelled():
    gen = FakeChatGenerator()
    cancel = threading.Event()
    cancel.set()
    text = gen.generate(
        [{"role": "user", "content": "VPN이 안 됨"}],
        max_new_tokens=16,
        temperature=0.0,
        adapter=True,
        cancel=cancel,
    )
    assert text == ""
    assert gen.cancelled is True


def test_fake_stream_stops_when_cancelled():
    gen = FakeChatGenerator()
    cancel = threading.Event()
    cancel.set()
    chunks = list(
        gen.stream(
            [{"role": "user", "content": "VPN이 안 됨"}],
            max_new_tokens=16,
            temperature=0.0,
            adapter=True,
            cancel=cancel,
        )
    )
    assert chunks == []
    assert gen.cancelled is True
