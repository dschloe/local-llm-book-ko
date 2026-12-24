import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    # .env가 있으면 비어 있는 환경 변수만 채움
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip() not in {"0", "false", "False", "no"}


@dataclass(frozen=True)
class Settings:
    model_id: str
    adapter_dir: str
    device: str
    load_in_4bit: bool
    max_new_tokens: int
    timeout_s: float
    wait_s: float
    fake_generator: bool
    default_temperature: float
    max_prompt_chars: int


def load_settings(env_file: str | None = ".env") -> Settings:
    # 작업 폴더의 .env와 환경 변수를 읽음
    if env_file:
        _load_dotenv(Path(env_file))
    return Settings(
        model_id=os.environ.get("MODEL_ID", "kakaocorp/kanana-1.5-2.1b-instruct-2505"),
        adapter_dir=os.environ.get("ADAPTER_DIR", "../output/qlora_adapter"),
        device=os.environ.get("DEVICE", "auto"),
        load_in_4bit=_env_bool("LOAD_IN_4BIT", True),
        max_new_tokens=_env_int("MAX_NEW_TOKENS", 80),
        timeout_s=_env_float("TIMEOUT_S", 60.0),
        wait_s=_env_float("WAIT_S", 5.0),
        fake_generator=_env_bool("FAKE_GENERATOR", False),
        default_temperature=_env_float("DEFAULT_TEMPERATURE", 0.0),
        max_prompt_chars=_env_int("MAX_PROMPT_CHARS", 4096),
    )
