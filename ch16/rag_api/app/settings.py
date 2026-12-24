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
    chat_model: str
    embed_model: str
    timeout_s: float
    retry_count: int
    max_concurrency: int
    max_upload_bytes: int
    max_files: int
    max_total_upload_bytes: int
    max_pdf_pages: int
    max_chunk_chars: int
    embed_batch_size: int
    cache_threshold: float
    cache_max_items: int
    max_tokens: int
    rerank_enabled: bool
    rerank_device: str
    hf_hub_cache: str


def load_settings(env_file: str | None = ".env") -> Settings:
    # 작업 폴더의 .env와 환경 변수를 읽음
    if env_file:
        _load_dotenv(Path(env_file))
    device = os.environ.get("RERANK_DEVICE", "cpu").strip().lower() or "cpu"
    if device not in {"cpu", "cuda"}:
        device = "cpu"
    return Settings(
        base_url=os.environ.get("BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/"),
        chat_model=os.environ.get("CHAT_MODEL", "gemma4:e4b-it-qat"),
        embed_model=os.environ.get("EMBED_MODEL", "embeddinggemma-2:270m"),
        timeout_s=_env_float("TIMEOUT_S", 60.0),
        retry_count=_env_int("RETRY_COUNT", 1),
        max_concurrency=_env_int("MAX_CONCURRENCY", 2),
        max_upload_bytes=_env_int("MAX_UPLOAD_BYTES", 2_000_000),
        max_files=_env_int("MAX_FILES", 20),
        max_total_upload_bytes=_env_int("MAX_TOTAL_UPLOAD_BYTES", 8_000_000),
        max_pdf_pages=_env_int("MAX_PDF_PAGES", 50),
        max_chunk_chars=_env_int("MAX_CHUNK_CHARS", 800),
        embed_batch_size=_env_int("EMBED_BATCH_SIZE", 16),
        cache_threshold=_env_float("CACHE_THRESHOLD", 0.92),
        cache_max_items=_env_int("CACHE_MAX_ITEMS", 32),
        max_tokens=_env_int("MAX_TOKENS", 512),
        rerank_enabled=_env_bool("RERANK_ENABLED", False),
        rerank_device=device,
        hf_hub_cache=os.environ.get("HF_HUB_CACHE", ""),
    )
