from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Protocol

from app.settings import Settings


class Engine(Protocol):
    def generate(self, prompt: str, adapter: str, temperature: float, max_new_tokens: int, seed: int) -> str: ...
    def list_adapters(self) -> list[str]: ...
    def current_adapter(self) -> str: ...
    def switch_adapter(self, name: str) -> None: ...
    def ready(self) -> bool: ...
    def close(self) -> None: ...


SYSTEM = (
    "다온테크 사내 규정 문단만 근거로 답함. "
    "근거 문단의 규정 번호를 대괄호로 붙임. "
    "문단에 답이 없으면 없다고 말함. "
    "두 문장 이내로 답함."
)


class FakeEngine:
    def __init__(self, adapters: list[str] | None = None, default: str = "sft") -> None:
        self._adapters = adapters or ["sft", "dpo", "kto"]
        self._current = default if default in self._adapters else self._adapters[0]
        self._lock = threading.Lock()
        self.fail_next = False
        self.closed = False
        self.delay_s = 0.0

    def generate(self, prompt: str, adapter: str, temperature: float, max_new_tokens: int, seed: int) -> str:
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("fake generate failed")
        with self._lock:
            name = adapter or self._current
            if name not in self._adapters:
                raise KeyError(name)
            tag = "가" if temperature < 0.5 else "나"
            return f"{tag}응답 {name} {seed} {max_new_tokens}"

    def list_adapters(self) -> list[str]:
        return list(self._adapters)

    def current_adapter(self) -> str:
        with self._lock:
            return self._current

    def switch_adapter(self, name: str) -> None:
        with self._lock:
            if name not in self._adapters:
                raise KeyError(name)
            self._current = name

    def ready(self) -> bool:
        return not self.closed

    def close(self) -> None:
        self.closed = True


def scan_adapters(adapter_dir: str) -> dict[str, Path]:
    # 폴더 이름만 등록함. 요청에서 경로를 받지 않음
    root = Path(adapter_dir)
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "adapter_config.json").is_file():
            found[child.name] = child.resolve()
    return found


class LocalEngine:
    def __init__(self, settings: Settings) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        self.settings = settings
        self._lock = threading.Lock()
        self._adapters = scan_adapters(settings.adapter_dir)
        if not self._adapters:
            # 어댑터가 없어도 베이스 생성은 되게 이름을 둠
            self._adapters = {}
        names = ["base"] + sorted(self._adapters)
        default = settings.default_adapter if settings.default_adapter in names else "base"
        self._current = default
        self._model = None
        self._tokenizer = None
        self._load()

    def _load(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        from app.model_load import load_kanana_config

        load_kanana_config(self.settings.model_id)
        tokenizer = AutoTokenizer.from_pretrained(self.settings.model_id, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        kwargs = {
            "local_files_only": True,
            "dtype": torch.bfloat16,
        }
        if self.settings.load_in_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            kwargs["device_map"] = "auto"
        elif torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(self.settings.model_id, **kwargs)
        if self._current != "base" and self._current in self._adapters:
            model = PeftModel.from_pretrained(model, str(self._adapters[self._current]))
        model.eval()
        self._model = model
        self._tokenizer = tokenizer

    def generate(self, prompt: str, adapter: str, temperature: float, max_new_tokens: int, seed: int) -> str:
        import torch

        with self._lock:
            if adapter and adapter != self._current:
                self._switch_unlocked(adapter)
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ]
            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tokenizer(text, return_tensors="pt", add_special_tokens=False)
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            do_sample = temperature > 0
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else None,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                )
            gen = out[0][inputs["input_ids"].shape[1] :]
            return self._tokenizer.decode(gen, skip_special_tokens=True).strip()

    def list_adapters(self) -> list[str]:
        return ["base"] + sorted(self._adapters)

    def current_adapter(self) -> str:
        with self._lock:
            return self._current

    def switch_adapter(self, name: str) -> None:
        with self._lock:
            self._switch_unlocked(name)

    def _base_model(self, model):
        # 어댑터가 붙어 있으면 베이스만 남김
        if hasattr(model, "unload"):
            return model.unload()
        return model

    def _attach(self, base, name: str):
        from peft import PeftModel

        if name == "base":
            model = base
        else:
            model = PeftModel.from_pretrained(base, str(self._adapters[name]))
        model.eval()
        return model

    def _switch_unlocked(self, name: str) -> None:
        allowed = set(self.list_adapters())
        if name not in allowed:
            raise KeyError(name)
        if name == self._current:
            return
        prev_name = self._current
        prev_model = self._model
        try:
            base = self._base_model(prev_model)
            self._model = self._attach(base, name)
            self._current = name
        except Exception:
            # 실패하면 이전 이름과 모델로 되돌림. 되돌리기도 실패하면 실제 올린 쪽에 맞춤
            try:
                base = self._base_model(self._model if self._model is not None else prev_model)
                self._model = self._attach(base, prev_name)
                self._current = prev_name
            except Exception:
                try:
                    base = self._base_model(self._model if self._model is not None else prev_model)
                    self._model = base
                    self._model.eval()
                    self._current = "base"
                except Exception:
                    self._current = prev_name
                    self._model = prev_model
            raise

    def ready(self) -> bool:
        return self._model is not None

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
