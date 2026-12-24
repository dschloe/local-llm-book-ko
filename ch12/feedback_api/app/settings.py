import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path) -> None:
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


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip() not in {"0", "false", "False", "no"}


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    model_id: str
    load_in_4bit: bool
    max_new_tokens: int
    temperature_a: float
    temperature_b: float
    seed: int
    db_path: str
    adapter_dir: str
    default_adapter: str
    fake_engine: bool
    max_generate_queue: int


def load_settings(env_file: str | None = ".env") -> Settings:
    if env_file:
        _load_dotenv(Path(env_file))
    return Settings(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=_env_int("PORT", 8000),
        model_id=os.environ.get("MODEL_ID", "kakaocorp/kanana-1.5-2.1b-instruct-2505"),
        load_in_4bit=_env_bool("LOAD_IN_4BIT", True),
        max_new_tokens=_env_int("MAX_NEW_TOKENS", 80),
        temperature_a=_env_float("TEMPERATURE_A", 0.2),
        temperature_b=_env_float("TEMPERATURE_B", 0.8),
        seed=_env_int("SEED", 42),
        db_path=os.environ.get("DB_PATH", "output/feedback.sqlite"),
        adapter_dir=os.environ.get("ADAPTER_DIR", "../output"),
        default_adapter=os.environ.get("DEFAULT_ADAPTER", "sft"),
        fake_engine=_env_bool("FAKE_ENGINE", False),
        max_generate_queue=_env_int("MAX_GENERATE_QUEUE", 16),
    )
