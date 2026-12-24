import asyncio
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS = "0" * 64
logger = logging.getLogger("secure_api")


class AuditReadError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


class FileLock:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = None

    def acquire(self) -> None:
        # 같은 로그를 두 프로세스가 쓰지 못하게 잠금
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0, 2)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError("감사 로그를 쓰는 프로세스가 이미 있음") from exc
        self._fh = handle

    def release(self) -> None:
        # 잠금을 풀고 파일을 닫음
        handle = self._fh
        self._fh = None
        if handle is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


def canonical(row: dict[str, Any]) -> str:
    # hash를 뺀 모든 필드를 해시에 넣음
    body = {key: value for key, value in row.items() if key != "hash"}
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def hash_row(row: dict[str, Any]) -> str:
    # SHA-256 해시를 만듦
    return hashlib.sha256(canonical(row).encode("utf-8")).hexdigest()


def verify_chain(chain: list[dict[str, Any]], tail_hash: str | None = None) -> tuple[bool, str]:
    # 해시와 연결을 검증함
    prev = GENESIS
    for i, row in enumerate(chain):
        if row.get("index") != i:
            return False, "번호가 어긋남"
        if row.get("prev_hash") != prev:
            return False, "앞 해시가 다름"
        if hash_row(row) != row.get("hash"):
            return False, "해시가 다름"
        prev = row["hash"]
    if tail_hash is not None:
        expected = chain[-1]["hash"] if chain else GENESIS
        if tail_hash != expected:
            return False, "마지막 해시가 다름"
    return True, "검증을 통과함"


def _read_utf8(path: Path) -> str:
    # UTF-8이 아니면 깨진 로그로 봄
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AuditReadError("corrupt", "로그가 UTF-8이 아님") from exc


def read_tail(path: Path) -> str | None:
    # 따로 보관한 마지막 해시를 읽음
    if not path.is_file():
        return None
    text = _read_utf8(path).strip()
    return text or None


def read_chain_status(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    # 완전한 줄과 마지막 줄 미완성 여부를 나눠 읽음
    if not path.is_file():
        return [], None
    raw = _read_utf8(path)
    if raw == "":
        return [], None
    lines = raw.splitlines()
    rows: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        last = i == len(lines) - 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if last:
                return rows, "incomplete_last"
            raise AuditReadError("corrupt", "로그 줄이 깨져 있음")
        if not isinstance(row, dict):
            if last:
                return rows, "incomplete_last"
            raise AuditReadError("corrupt", "로그 줄이 깨져 있음")
        rows.append(row)
    # 줄바꿈만 빠진 완전한 마지막 줄은 정상 줄로 봄
    return rows, None


def read_chain(path: Path) -> list[dict[str, Any]]:
    # JSONL 감사 로그를 읽음. 깨진 줄은 오류로 냄
    rows, incomplete = read_chain_status(path)
    if incomplete:
        raise AuditReadError("incomplete_last", "마지막 줄만 덜 쓰였음")
    return rows


def diagnose_audit(log_path: Path, tail_path: Path) -> tuple[str, str, list[dict[str, Any]], str | None]:
    # 정상 장애와 변조를 가름
    try:
        chain, incomplete = read_chain_status(log_path)
        tail = read_tail(tail_path)
    except AuditReadError as exc:
        return "corrupt", exc.message, [], None
    if incomplete:
        prefix_ok, _ = verify_chain(chain, None)
        expected = chain[-1]["hash"] if chain else GENESIS
        tail_ok = tail == expected or (tail is None and not chain)
        if prefix_ok and tail_ok:
            return "incomplete_last", "마지막 줄만 덜 쓰였음. 복구 명령이 필요함", chain, tail
        return "tamper", "마지막 줄이 덜 쓰인 것처럼 보이나 체인이나 끝 해시가 맞지 않음", chain, tail
    if not chain and tail is None:
        return "fresh", "감사 로그를 새로 시작함", chain, tail
    if tail is None:
        return "missing_tail", "마지막 해시가 없음", chain, tail
    if chain and tail == (chain[-2]["hash"] if len(chain) >= 2 else GENESIS):
        ok_without_last, _ = verify_chain(chain[:-1], tail)
        last_ok = (
            chain[-1].get("index") == len(chain) - 1
            and chain[-1].get("prev_hash") == tail
            and hash_row(chain[-1]) == chain[-1].get("hash")
        )
        if ok_without_last and last_ok:
            return (
                "tail_lag",
                "끝 해시가 바로 앞 줄의 해시와 같음. 로그 줄을 쓴 뒤 끝 해시를 쓰기 전에 꺼진 정상 장애일 수 있음. 복구 명령이 필요함",
                chain,
                tail,
            )
    ok, msg = verify_chain(chain, tail)
    if not ok:
        return "tamper", msg, chain, tail
    return "ok", "검증을 통과함", chain, tail


def _write_tail(path: Path, digest: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(digest + "\n", encoding="utf-8")
    tmp.replace(path)


class AuditLog:
    def __init__(self, log_path: str | Path, tail_path: str | Path, lock: bool = True) -> None:
        self.log_path = Path(log_path)
        self.tail_path = Path(tail_path)
        self.lock_path = Path(str(self.log_path) + ".lock")
        self._lock = asyncio.Lock()
        self._file_lock = FileLock(self.lock_path) if lock else None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.tail_path.parent.mkdir(parents=True, exist_ok=True)
        if self._file_lock is not None:
            self._file_lock.acquire()
        try:
            self._restore()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        # 프로세스 잠금을 풂
        if self._file_lock is not None:
            self._file_lock.release()

    def _restore(self) -> None:
        # 다시 켜도 체인을 이어 감. 정상 장애는 고치지 않고 알림
        status, message, chain, tail = diagnose_audit(self.log_path, self.tail_path)
        if status == "fresh":
            logger.info("감사 로그를 새로 시작함")
            self._next_index = 0
            self._prev = GENESIS
            return
        if status != "ok":
            logger.error("%s", message)
            raise RuntimeError(message)
        if chain:
            self._next_index = chain[-1]["index"] + 1
            self._prev = chain[-1]["hash"]
        else:
            self._next_index = 0
            self._prev = GENESIS

    def _write_tail(self, digest: str) -> None:
        _write_tail(self.tail_path, digest)

    def _append_row(self, event: dict[str, Any]) -> dict[str, Any]:
        row = {
            "index": self._next_index,
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "request_id": event["request_id"],
            "role": event["role"],
            "key_id": event["key_id"],
            "verdict": event["verdict"],
            "reason": event["reason"],
            "q_len": event["q_len"],
            "d_len": event["d_len"],
            "a_len": event["a_len"],
            "n": event.get("n", 1),
            "prev_hash": self._prev,
        }
        row["hash"] = hash_row(row)
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._write_tail(row["hash"])
        self._prev = row["hash"]
        self._next_index += 1
        return row

    async def append(self, event: dict[str, Any]) -> dict[str, Any]:
        # 동시 요청에도 한 줄씩 이어 씀
        async with self._lock:
            return self._append_row(event)

    def append_sync(self, event: dict[str, Any]) -> dict[str, Any]:
        # 복구 명령처럼 동기 경로에서 한 줄을 씀
        return self._append_row(event)

    def verify(self) -> tuple[bool, str, int]:
        try:
            chain, incomplete = read_chain_status(self.log_path)
            tail = read_tail(self.tail_path)
        except AuditReadError as exc:
            return False, exc.message, 0
        if incomplete:
            return False, "마지막 줄만 덜 쓰였음", len(chain)
        ok, msg = verify_chain(chain, tail)
        return ok, msg, len(chain)


def repair_audit(log_path: str | Path, tail_path: str | Path) -> str:
    # 관리자가 확인한 정상 장애만 복구함. 서비스는 몰래 고치지 않음
    log_path = Path(log_path)
    tail_path = Path(tail_path)
    lock = FileLock(Path(str(log_path) + ".lock"))
    lock.acquire()
    try:
        status, message, chain, tail = diagnose_audit(log_path, tail_path)
        if status not in {"tail_lag", "incomplete_last"}:
            raise RuntimeError("복구할 정상 장애가 아님: " + message)
        if status == "incomplete_last":
            expected = chain[-1]["hash"] if chain else GENESIS
            # 파일을 고치기 전에 끝 해시가 남은 완전한 줄과 같은지 봄
            if tail != expected and not (tail is None and not chain):
                raise RuntimeError("복구할 정상 장애가 아님: 끝 해시가 남은 줄과 다름")
            raw = _read_utf8(log_path) if log_path.is_file() else ""
            lines = raw.splitlines()
            kept = []
            for line in lines:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break
                if not isinstance(row, dict):
                    break
                kept.append(line)
            log_path.write_text(("\n".join(kept) + ("\n" if kept else "")), encoding="utf-8")
        elif status == "tail_lag":
            _write_tail(tail_path, chain[-1]["hash"])
        audit = AuditLog(log_path, tail_path, lock=False)
        try:
            audit.append_sync(
                {
                    "request_id": "repair",
                    "role": "admin",
                    "key_id": "repair",
                    "verdict": "repair",
                    "reason": status,
                    "q_len": 0,
                    "d_len": 0,
                    "a_len": 0,
                    "n": 1,
                }
            )
        finally:
            audit.close()
        logger.info("감사 로그를 복구함 reason=%s", status)
        return status
    finally:
        lock.release()
