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
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    embed_model: str
    guard_model: str
    timeout_s: float
    retry_count: int
    max_concurrency: int
    cache_max_size: int
    cache_ttl_s: float
    keep_alive: str
    default_temperature: float
    default_seed: int
    data_dir: str
    source_dir: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_steps: int
    api_keys: str
    guard_enabled: bool
    host: str
    port: int
    max_tokens: int = 256
    feedback_keep_days: int = 30
    warm_up: bool = False


def load_settings(env_file: str | None = ".env") -> Settings:
    # 작업 폴더의 .env와 환경 변수를 읽음
    if env_file:
        _load_dotenv(Path(env_file))
    return Settings(
        base_url=os.environ.get("BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/"),
        model=os.environ.get("MODEL", "gemma4:e4b-it-qat"),
        embed_model=os.environ.get("EMBED_MODEL", "embeddinggemma-2:270m"),
        guard_model=os.environ.get("GUARD_MODEL", "llama-guard3:1b"),
        timeout_s=_env_float("TIMEOUT_S", 60.0),
        retry_count=_env_int("RETRY_COUNT", 1),
        max_concurrency=_env_int("MAX_CONCURRENCY", 2),
        cache_max_size=_env_int("CACHE_MAX_SIZE", 64),
        cache_ttl_s=_env_float("CACHE_TTL_S", 120.0),
        keep_alive=os.environ.get("KEEP_ALIVE", "30m"),
        default_temperature=_env_float("DEFAULT_TEMPERATURE", 0.0),
        default_seed=_env_int("DEFAULT_SEED", 42),
        data_dir=os.environ.get("DATA_DIR", "data_store"),
        source_dir=os.environ.get("SOURCE_DIR", "../data"),
        chunk_size=_env_int("CHUNK_SIZE", 280),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 40),
        top_k=_env_int("TOP_K", 4),
        max_steps=_env_int("MAX_STEPS", 4),
        api_keys=os.environ.get("API_KEYS", ""),
        guard_enabled=_env_bool("GUARD_ENABLED", True),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=_env_int("PORT", 8000),
        max_tokens=_env_int("MAX_TOKENS", 256),
        feedback_keep_days=_env_int("FEEDBACK_KEEP_DAYS", 30),
        warm_up=_env_bool("WARM_UP", True),
    )
