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
    keep_alive: str
    default_temperature: float
    default_seed: int
    max_model_calls: int
    max_tool_calls: int
    max_run_s: float
    max_tokens: int
    mcp_timeout_s: float
    max_write_chars: int
    approval_ttl_s: float
    approval_max_items: int
    trace_max_runs: int
    trace_ttl_s: float
    service_dir: Path
    allow_dir: Path
    mcp_server_path: Path
    mcp_command: str | None = None
    mcp_args: tuple[str, ...] = ()


def load_settings(env_file: str | None = ".env") -> Settings:
    # 작업 폴더의 .env와 환경 변수를 읽음
    if env_file:
        _load_dotenv(Path(env_file))
    service_dir = Path(__file__).resolve().parent.parent
    return Settings(
        base_url=os.environ.get("BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/"),
        model=os.environ.get("MODEL", "gemma4:e4b-it-qat"),
        timeout_s=_env_float("TIMEOUT_S", 60.0),
        retry_count=_env_int("RETRY_COUNT", 1),
        max_concurrency=_env_int("MAX_CONCURRENCY", 4),
        keep_alive=os.environ.get("KEEP_ALIVE", "5m"),
        default_temperature=_env_float("DEFAULT_TEMPERATURE", 0.0),
        default_seed=_env_int("DEFAULT_SEED", 42),
        max_model_calls=_env_int("MAX_MODEL_CALLS", 6),
        max_tool_calls=_env_int("MAX_TOOL_CALLS", 6),
        max_run_s=_env_float("MAX_RUN_S", 90.0),
        max_tokens=_env_int("MAX_TOKENS", 512),
        mcp_timeout_s=_env_float("MCP_TIMEOUT_S", 15.0),
        max_write_chars=_env_int("MAX_WRITE_CHARS", 200),
        approval_ttl_s=_env_float("APPROVAL_TTL_S", 300.0),
        approval_max_items=_env_int("APPROVAL_MAX_ITEMS", 64),
        trace_max_runs=_env_int("TRACE_MAX_RUNS", 64),
        trace_ttl_s=_env_float("TRACE_TTL_S", 600.0),
        service_dir=service_dir,
        allow_dir=service_dir / "data" / "allowed",
        mcp_server_path=service_dir / "app" / "mcp_server.py",
    )
