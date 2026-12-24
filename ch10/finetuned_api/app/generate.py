from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from typing import Any


class FakeChatGenerator:
    def __init__(self, delay_s: float = 0.0, fail: str | None = None, has_adapter: bool = True) -> None:
        self.delay_s = delay_s
        self.fail = fail
        self.calls = 0
        self.cancelled = False
        self.last_adapter = True
        self.last_seed = None
        self.last_finish_reason = "stop"
        self.has_adapter = has_adapter

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        adapter: bool,
        cancel: threading.Event | None = None,
        seed: int | None = None,
    ) -> str:
        self.calls += 1
        self.last_adapter = adapter
        self.last_seed = seed
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail == "timeout":
            raise TimeoutError("생성 시간 초과")
        if self.fail == "error":
            raise RuntimeError("가짜 생성 실패")
        text = "adapter-on" if adapter else "adapter-off"
        if cancel is not None and cancel.is_set():
            self.cancelled = True
            self.last_finish_reason = "stop"
            return ""
        out = text[:max_new_tokens]
        # 최대 길이에 걸리면 length로 둠
        self.last_finish_reason = "length" if len(text) > max_new_tokens else "stop"
        return out

    def stream(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        adapter: bool,
        cancel: threading.Event | None = None,
        seed: int | None = None,
    ) -> Iterator[str]:
        self.calls += 1
        self.last_adapter = adapter
        self.last_seed = seed
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail == "timeout":
            raise TimeoutError("생성 시간 초과")
        if self.fail == "midstream":
            yield "안녕"
            raise RuntimeError("스트림 중간 끊김")
        chunks = ["안", "녕"] if adapter else ["베", "이스"]
        used = chunks[:max_new_tokens]
        self.last_finish_reason = "length" if len(chunks) > max_new_tokens else "stop"
        for chunk in used:
            if cancel is not None and cancel.is_set():
                self.cancelled = True
                self.last_finish_reason = "stop"
                return
            yield chunk


class _CountStreamer:
    # TextIteratorStreamer에 생성 토큰 수를 붙임
    def __init__(self, inner) -> None:
        self.inner = inner
        self.generated_ids: list[int] = []

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def put(self, value) -> None:
        ids = value[0] if getattr(value, "ndim", 1) > 1 else value
        token_list = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        skip_prompt = bool(getattr(self.inner, "skip_prompt", False))
        is_prompt = bool(getattr(self.inner, "next_tokens_are_prompt", False))
        if not (skip_prompt and is_prompt):
            self.generated_ids.extend(int(x) for x in token_list)
        self.inner.put(value)

    def end(self) -> None:
        self.inner.end()

    def __iter__(self):
        return iter(self.inner)

    def __next__(self):
        return next(self.inner)


class ChatGenerator:
    def __init__(self, loaded, adapter_switch, timeout_s: float = 60.0) -> None:
        self.loaded = loaded
        self.adapter_switch = adapter_switch
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self.last_finish_reason = "stop"
        self.has_adapter = bool(getattr(adapter_switch, "has_adapter", lambda: False)())

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        adapter: bool,
        cancel: threading.Event | None = None,
        seed: int | None = None,
    ) -> str:
        parts = []
        for chunk in self.stream(messages, max_new_tokens, temperature, adapter, cancel, seed):
            parts.append(chunk)
        return "".join(parts)

    def stream(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        adapter: bool,
        cancel: threading.Event | None = None,
        seed: int | None = None,
    ) -> Iterator[str]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        # 앞 생성이 끝나기 전에 어댑터를 바꾸지 않음
        self._lock.acquire()
        thread: threading.Thread | None = None
        streamer = None
        error_box: list[BaseException] = []
        timed_out = False
        stop = threading.Event()
        hit_deadline = threading.Event()
        try:
            model = self.loaded.model
            tokenizer = self.loaded.tokenizer
            self.adapter_switch.set_enabled(adapter)
            self.last_finish_reason = "stop"

            if seed is not None:
                # 생성은 한 번에 하나만 돌므로 전역 시드를 정하면 됨
                torch.manual_seed(int(seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seed))

            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            inner = TextIteratorStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=0.2,
            )
            streamer = _CountStreamer(inner)

            deadline = time.monotonic() + float(self.timeout_s)

            class CancelCriteria(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs) -> bool:
                    if stop.is_set():
                        return True
                    if cancel is not None and cancel.is_set():
                        return True
                    if time.monotonic() >= deadline:
                        hit_deadline.set()
                        return True
                    return False

            gen_kw: dict[str, Any] = dict(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                streamer=streamer,
                stopping_criteria=StoppingCriteriaList([CancelCriteria()]),
            )
            if temperature > 0:
                gen_kw["temperature"] = temperature

            def _run() -> None:
                try:
                    with torch.inference_mode():
                        model.generate(**gen_kw)
                except Exception as exc:
                    # 스레드 오류를 잡아 스트림을 끝냄
                    error_box.append(exc)
                    try:
                        streamer.end()
                    except Exception:
                        pass

            thread = threading.Thread(target=_run, daemon=True)
            thread.start()
            while True:
                if cancel is not None and cancel.is_set():
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    stop.set()
                    break
                try:
                    piece = next(streamer)
                except StopIteration:
                    break
                except queue.Empty:
                    continue
                if piece:
                    yield piece
            # 생성 쪽이 먼저 제한 시간에 걸려 끝난 때도 시간 초과로 봄
            timed_out = timed_out or hit_deadline.is_set()
        finally:
            # 호출 쪽 cancel은 건드리지 않고 이 생성만 멈춤
            stop.set()
            if thread is not None:
                # 생성이 실제로 끝난 뒤에만 잠금을 풂
                thread.join()
            if streamer is not None and not error_box and not timed_out:
                eos_ids = tokenizer_eos_ids(self.loaded.tokenizer)
                n_new = len(streamer.generated_ids)
                last_id = streamer.generated_ids[-1] if streamer.generated_ids else None
                hit_eos = last_id is not None and last_id in eos_ids
                if n_new >= max_new_tokens and not hit_eos:
                    self.last_finish_reason = "length"
                else:
                    self.last_finish_reason = "stop"
            self._lock.release()
        if timed_out:
            raise TimeoutError("생성 시간 초과")
        if error_box:
            raise error_box[0]


def tokenizer_eos_ids(tokenizer) -> set[int]:
    raw = tokenizer.eos_token_id
    if raw is None:
        return set()
    if isinstance(raw, (list, tuple, set)):
        return {int(x) for x in raw}
    return {int(raw)}
