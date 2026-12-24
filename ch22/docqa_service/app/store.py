import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


def doc_stamp(row: dict) -> str:
    # 지웠다 다시 넣으면 판 번호가 1로 돌아가므로 내용 해시를 함께 씀
    return f"{row['version']}:{row['content_hash']}"


class DocStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    department TEXT NOT NULL,
                    access TEXT NOT NULL,
                    reg_no TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    indexed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    ord INTEGER NOT NULL,
                    text TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ask_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    vote TEXT NOT NULL,
                    comment TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS asks (
                    ask_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    refused INTEGER NOT NULL,
                    key_id TEXT NOT NULL DEFAULT '',
                    question TEXT NOT NULL DEFAULT '',
                    answer TEXT NOT NULL DEFAULT '',
                    citations TEXT NOT NULL DEFAULT '[]',
                    shown TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self._ensure_columns(conn)
            conn.commit()

    def _ensure_columns(self, conn: sqlite3.Connection) -> None:
        # 예전 저장 파일에도 판 번호와 완료 표시를 더함
        doc_cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
        if "version" not in doc_cols:
            conn.execute("ALTER TABLE documents ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
        if "indexed" not in doc_cols:
            conn.execute("ALTER TABLE documents ADD COLUMN indexed INTEGER NOT NULL DEFAULT 1")
        ask_cols = {row[1] for row in conn.execute("PRAGMA table_info(asks)").fetchall()}
        for name, decl in [
            ("key_id", "TEXT NOT NULL DEFAULT ''"),
            ("question", "TEXT NOT NULL DEFAULT ''"),
            ("answer", "TEXT NOT NULL DEFAULT ''"),
            ("citations", "TEXT NOT NULL DEFAULT '[]'"),
            ("shown", "TEXT NOT NULL DEFAULT '[]'"),
            ("created_at", "TEXT NOT NULL DEFAULT ''"),
        ]:
            if name not in ask_cols:
                conn.execute(f"ALTER TABLE asks ADD COLUMN {name} {decl}")
        fb_cols = {row[1] for row in conn.execute("PRAGMA table_info(feedback)").fetchall()}
        if "created_at" not in fb_cols:
            conn.execute("ALTER TABLE feedback ADD COLUMN created_at TEXT NOT NULL DEFAULT ''")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def content_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def fingerprint(self, doc: dict) -> str:
        # 제목, 부서, 권한, 본문이 모두 같아야 같은 문서로 봄
        blob = json.dumps(
            {
                "title": doc.get("title", ""),
                "text": doc.get("text", ""),
                "department": doc.get("department", ""),
                "access": doc.get("access", ""),
                "reg_no": doc.get("reg_no", ""),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get_meta(self) -> dict:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM index_meta").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def set_meta(self, values: dict[str, str]) -> None:
        with self._connect() as conn:
            for key, value in values.items():
                conn.execute(
                    "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?, ?)",
                    (key, value),
                )
            conn.commit()

    def get_document(self, doc_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, title, department, access, reg_no, content_hash, version, indexed
                FROM documents ORDER BY doc_id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def is_unchanged(self, doc: dict) -> bool:
        current = self.get_document(doc["doc_id"])
        if current is None:
            return False
        return current["content_hash"] == self.fingerprint(doc) and int(current.get("indexed") or 0) == 1

    def upsert_document(self, doc: dict, chunks: list[str]) -> str:
        digest = self.fingerprint(doc)
        current = self.get_document(doc["doc_id"])
        version = 1 if current is None else int(current.get("version") or 1) + 1
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc["doc_id"],))
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (doc_id, title, text, department, access, reg_no, content_hash, version, indexed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    doc["doc_id"],
                    doc["title"],
                    doc["text"],
                    doc["department"],
                    doc["access"],
                    doc.get("reg_no", ""),
                    digest,
                    version,
                ),
            )
            for i, chunk in enumerate(chunks):
                conn.execute(
                    "INSERT INTO chunks (chunk_id, doc_id, ord, text) VALUES (?, ?, ?, ?)",
                    (f"{doc['doc_id']}::{i}", doc["doc_id"], i, chunk),
                )
            conn.commit()
        return "updated" if current else "inserted"

    def mark_indexed(self, doc_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE documents SET indexed = 1 WHERE doc_id = ?", (doc_id,))
            conn.commit()

    def delete_document(self, doc_id: str) -> bool:
        current = self.get_document(doc_id)
        if current is None:
            return False
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
        return True

    def list_chunks(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.ord, c.text, d.title, d.department, d.access, d.reg_no, d.version,
                       d.content_hash
                FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                WHERE d.indexed = 1
                ORDER BY c.doc_id, c.ord
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def save_ask(
        self,
        ask_id: str,
        role: str,
        refused: bool,
        key_id: str = "",
        question: str = "",
        answer: str = "",
        citations: list | None = None,
        shown: list | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO asks
                (ask_id, role, refused, key_id, question, answer, citations, shown, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ask_id,
                    role,
                    1 if refused else 0,
                    key_id,
                    question,
                    answer,
                    json.dumps(citations or [], ensure_ascii=False),
                    json.dumps(shown or [], ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()

    def get_ask(self, ask_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM asks WHERE ask_id = ?", (ask_id,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["citations"] = json.loads(data.get("citations") or "[]")
        data["shown"] = json.loads(data.get("shown") or "[]")
        return data

    def add_feedback(self, ask_id: str, role: str, vote: str, comment: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO feedback (ask_id, role, vote, comment, created_at) VALUES (?, ?, ?, ?, ?)",
                (ask_id, role, vote, comment, now),
            )
            conn.commit()

    def list_feedback(self) -> list[dict]:
        # 의견마다 그 질문의 가린 글과 보여 준 문서 번호를 묶음
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.ask_id, f.role, f.vote, f.comment, f.created_at,
                       a.question, a.answer, a.citations, a.shown, a.refused
                FROM feedback f JOIN asks a ON a.ask_id = f.ask_id
                ORDER BY f.id
                """
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["citations"] = [cite["doc_id"] for cite in json.loads(item["citations"])]
            item["shown"] = json.loads(item["shown"])
            item["refused"] = bool(item["refused"])
            result.append(item)
        return result

    def purge_asks(self, keep_days: int) -> int:
        # 보관 기간이 지난 질문과 의견을 함께 지움
        cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
        with self._connect() as conn:
            removed = conn.execute("DELETE FROM asks WHERE created_at < ?", (cutoff,)).rowcount
            conn.execute("DELETE FROM feedback WHERE ask_id NOT IN (SELECT ask_id FROM asks)")
            conn.commit()
        return removed
