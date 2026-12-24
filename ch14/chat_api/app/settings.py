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


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    timeout_s: float
    retry_count: int
    max_concurrency: int
    cache_max_size: int
    cache_ttl_s: float
    keep_alive: str
    default_temperature: float
    default_seed: int


def load_settings(env_file: str | None = ".env") -> Settings:
    # 작업 폴더의 .env와 환경 변수를 읽음
    if env_file:
        _load_dotenv(Path(env_file))
    return Settings(
        base_url=os.environ.get("BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/"),
        model=os.environ.get("MODEL", "gemma4:e4b-it-qat"),
        timeout_s=_env_float("TIMEOUT_S", 60.0),
        retry_count=_env_int("RETRY_COUNT", 1),
        max_concurrency=_env_int("MAX_CONCURRENCY", 4),
        cache_max_size=_env_int("CACHE_MAX_SIZE", 128),
        cache_ttl_s=_env_float("CACHE_TTL_S", 300.0),
        keep_alive=os.environ.get("KEEP_ALIVE", "5m"),
        default_temperature=_env_float("DEFAULT_TEMPERATURE", 0.0),
        default_seed=_env_int("DEFAULT_SEED", 42),
    )
