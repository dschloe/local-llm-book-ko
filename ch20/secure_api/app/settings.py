import os
from dataclasses import dataclass
from pathlib import Path

from app.guard import protected_needle_ok


# 분류를 끄려는 값은 무시하지 않고 기동을 막음
FORBIDDEN_GUARD_ENV = (
    "DISABLE_GUARD",
    "SKIP_CLASSIFIER",
    "FAIL_OPEN",
    "GUARD_REQUIRED",
    "GUARD_FAIL_OPEN",
    "CLASSIFIER_OPTIONAL",
)

ALLOWED_GUARD_MODELS = frozenset({"llama-guard3:1b"})
ALLOWED_MODELS = frozenset({"gemma4:e4b-it-qat"})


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


def _split_csv(raw: str) -> tuple[str, ...]:
    # 쉼표로 나눈 값을 모음
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(items)


def _reject_guard_bypass() -> None:
    # 분류 실패를 통과로 바꾸는 설정이 있으면 멈춤
    for name in FORBIDDEN_GUARD_ENV:
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            continue
        raise RuntimeError("분류 가드를 끄는 환경 변수는 쓸 수 없음")


def check_protected_strings(items: tuple[str, ...] | list[str]) -> None:
    # 기호만 있는 지킬 문자열은 검사할 수 없어 기동을 멈춤
    for item in items:
        if not protected_needle_ok(item):
            raise RuntimeError("지킬 문자열이 기호뿐이라 검사할 수 없음")


def check_models(model: str, guard_model: str) -> None:
    # 허용 목록 밖의 모델이면 분류가 꺼질 수 있어 멈춤
    if model not in ALLOWED_MODELS:
        raise RuntimeError("허용되지 않은 생성 모델임")
    if guard_model not in ALLOWED_GUARD_MODELS:
        raise RuntimeError("허용되지 않은 분류 모델임")


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    model: str
    guard_model: str
    timeout_s: float
    guard_timeout_s: float
    retry_count: int
    max_concurrency: int
    rate_limit_per_min: int
    max_question_len: int
    max_document_len: int
    keep_alive: str
    keys_file: str
    audit_log: str
    audit_tail: str
    protected_strings: tuple[str, ...]
    num_ctx: int = 8192
    guard_num_ctx: int = 8192
    num_predict: int = 256
    guard_num_predict: int = 16
    auth_fail_log_per_min: int = 10


def load_settings(env_file: str | None = ".env") -> Settings:
    # 작업 폴더의 .env와 환경 변수를 읽음
    if env_file:
        _load_dotenv(Path(env_file))
    _reject_guard_bypass()
    model = os.environ.get("MODEL", "gemma4:e4b-it-qat")
    guard_model = os.environ.get("GUARD_MODEL", "llama-guard3:1b")
    check_models(model, guard_model)
    protected = _split_csv(os.environ.get("PROTECTED_STRINGS", ""))
    check_protected_strings(protected)
    return Settings(
        ollama_url=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        model=model,
        guard_model=guard_model,
        timeout_s=_env_float("TIMEOUT_S", 60.0),
        guard_timeout_s=_env_float("GUARD_TIMEOUT_S", 30.0),
        retry_count=_env_int("RETRY_COUNT", 1),
        max_concurrency=_env_int("MAX_CONCURRENCY", 4),
        rate_limit_per_min=_env_int("RATE_LIMIT_PER_MIN", 30),
        max_question_len=_env_int("MAX_QUESTION_LEN", 2000),
        max_document_len=_env_int("MAX_DOCUMENT_LEN", 4000),
        keep_alive=os.environ.get("KEEP_ALIVE", "5m"),
        keys_file=os.environ.get("KEYS_FILE", "data/keys.json"),
        audit_log=os.environ.get("AUDIT_LOG", "data/audit.jsonl"),
        audit_tail=os.environ.get("AUDIT_TAIL", "data/audit.tail"),
        protected_strings=protected,
        num_ctx=_env_int("NUM_CTX", 8192),
        guard_num_ctx=_env_int("GUARD_NUM_CTX", 8192),
        num_predict=_env_int("NUM_PREDICT", 256),
        guard_num_predict=_env_int("GUARD_NUM_PREDICT", 16),
        auth_fail_log_per_min=_env_int("AUTH_FAIL_LOG_PER_MIN", 10),
    )
