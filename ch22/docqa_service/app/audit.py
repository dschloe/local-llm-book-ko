import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.mask import mask_obj

GENESIS = "0" * 64


def canonical(row: dict) -> str:
    body = {key: value for key, value in row.items() if key != "hash"}
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def hash_row(row: dict) -> str:
    return hashlib.sha256(canonical(row).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, db_path: Path, tail_path: Path | None = None) -> None:
        self.db_path = db_path
        self.tail_path = tail_path or Path(str(db_path) + ".tail")
        self._lock = threading.Lock()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit (
                    idx INTEGER PRIMARY KEY,
                    ts TEXT NOT NULL,
                    event TEXT NOT NULL,
                    role TEXT NOT NULL,
                    key_id TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    hash TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _write_tail(self, digest: str) -> None:
        tmp = self.tail_path.with_suffix(self.tail_path.suffix + ".tmp")
        tmp.write_text(digest + "\n", encoding="utf-8")
        tmp.replace(self.tail_path)

    def read_tail(self) -> str | None:
        if not self.tail_path.is_file():
            return None
        text = self.tail_path.read_text(encoding="utf-8").strip()
        return text or None

    def append(self, event: str, role: str, key_id: str, detail: dict) -> dict:
        # 동시에 써도 앞 해시를 이어 붙임
        safe_detail = mask_obj(detail)
        with self._lock:
            with self._connect() as conn:
                last = conn.execute(
                    "SELECT idx, hash FROM audit ORDER BY idx DESC LIMIT 1"
                ).fetchone()
                idx = 0 if last is None else int(last["idx"]) + 1
                prev = GENESIS if last is None else str(last["hash"])
                row = {
                    "index": idx,
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "event": event,
                    "role": role,
                    "key_id": key_id,
                    "detail": safe_detail,
                    "prev_hash": prev,
                }
                row["hash"] = hash_row(row)
                conn.execute(
                    """
                    INSERT INTO audit (idx, ts, event, role, key_id, detail, prev_hash, hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["index"],
                        row["ts"],
                        row["event"],
                        row["role"],
                        row["key_id"],
                        json.dumps(row["detail"], ensure_ascii=False),
                        row["prev_hash"],
                        row["hash"],
                    ),
                )
                conn.commit()
            self._write_tail(row["hash"])
            return row

    def rows(self) -> list[dict]:
        with self._connect() as conn:
            items = conn.execute("SELECT * FROM audit ORDER BY idx").fetchall()
        result = []
        for item in items:
            result.append(
                {
                    "index": item["idx"],
                    "ts": item["ts"],
                    "event": item["event"],
                    "role": item["role"],
                    "key_id": item["key_id"],
                    "detail": json.loads(item["detail"]),
                    "prev_hash": item["prev_hash"],
                    "hash": item["hash"],
                }
            )
        return result

    def verify(self) -> tuple[bool, str]:
        prev = GENESIS
        rows = self.rows()
        for i, row in enumerate(rows):
            if row.get("index") != i:
                return False, "번호가 어긋남"
            if row.get("prev_hash") != prev:
                return False, "앞 해시가 다름"
            if hash_row(row) != row.get("hash"):
                return False, "해시가 다름"
            prev = row["hash"]
        tail = self.read_tail()
        expected = rows[-1]["hash"] if rows else GENESIS
        if rows and tail is None:
            return False, "끝 해시가 없음"
        if tail is not None and tail != expected:
            return False, "끝 해시가 다름"
        if not rows and tail not in {None, GENESIS}:
            return False, "끝 해시가 다름"
        return True, "검증을 통과함"

    def dump_text(self) -> str:
        return json.dumps(self.rows(), ensure_ascii=False)
