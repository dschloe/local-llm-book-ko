import hashlib
import hmac
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KeyRecord:
    key_id: str
    role: str
    key_hash: str


def hash_key(raw: str) -> str:
    # 키 원문은 해시만 남김
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_keys(path: str | Path) -> list[KeyRecord]:
    # 해시만 있는 키 파일을 읽음
    file_path = Path(path)
    if not file_path.is_file():
        raise RuntimeError("키 파일이 없음")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    rows = data.get("keys") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("키 파일이 비어 있음")
    records = []
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError("키 파일 형식이 아님")
        key_id = str(row.get("id") or "")
        role = str(row.get("role") or "")
        key_hash = str(row.get("hash") or "")
        if not key_id or role not in {"user", "admin"} or len(key_hash) != 64:
            raise RuntimeError("키 파일 형식이 아님")
        if "key" in row or "secret" in row or "token" in row:
            raise RuntimeError("키 원문을 파일에 두지 않음")
        records.append(KeyRecord(key_id=key_id, role=role, key_hash=key_hash))
    return records


def lookup_key(raw: str | None, records: list[KeyRecord]) -> KeyRecord | None:
    # 모든 해시와 비교해 시간 차를 줄임
    if raw is None or raw == "":
        return None
    digest = hash_key(raw)
    matched = None
    for record in records:
        if hmac.compare_digest(digest, record.key_hash):
            matched = record
    return matched
