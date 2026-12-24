import hashlib
import hmac
from dataclasses import dataclass


ROLE_ACCESS = {
    "employee": frozenset({"public"}),
    "hr": frozenset({"public", "hr"}),
    "finance": frozenset({"public", "finance"}),
    "security": frozenset({"public", "security"}),
    "admin": frozenset({"public", "hr", "finance", "security", "admin"}),
}


@dataclass(frozen=True)
class Principal:
    role: str
    key_id: str


def hash_key(raw: str) -> str:
    # 평문 키를 저장하지 않고 해시만 씀
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse_api_keys(raw: str) -> dict[str, str]:
    # 키:역할 목록을 해시 사전으로 바꿈
    mapping: dict[str, str] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise RuntimeError("API 키 형식이 올바르지 않음")
        key, role = item.split(":", 1)
        key = key.strip()
        role = role.strip()
        if not key or role not in ROLE_ACCESS:
            raise RuntimeError("API 키 역할이 올바르지 않음")
        mapping[hash_key(key)] = role
    return mapping


def require_keys(mapping: dict[str, str]) -> dict[str, str]:
    # 키가 없으면 열린 채로 뜨지 않음
    if not mapping:
        raise RuntimeError("API 키가 없어 서비스를 열지 않음")
    return mapping


def authenticate(raw_key: str | None, mapping: dict[str, str]) -> Principal | None:
    if not raw_key:
        return None
    digest = hash_key(raw_key)
    for stored, role in mapping.items():
        if hmac.compare_digest(stored, digest):
            return Principal(role=role, key_id=stored[:12])
    return None


def allowed_access(role: str) -> frozenset[str]:
    return ROLE_ACCESS.get(role, frozenset())


def extract_key(headers: dict[str, str]) -> str | None:
    # X-API-Key 또는 Bearer 토큰을 읽음
    direct = headers.get("x-api-key") or headers.get("X-API-Key")
    if direct:
        return direct.strip()
    auth = headers.get("authorization") or headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None
