import json
import sqlite3
from pathlib import Path
from typing import Any


class FeedbackStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    text TEXT NOT NULL,
                    adapter TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    max_new_tokens INTEGER NOT NULL,
                    seed INTEGER NOT NULL,
                    settings_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    left_text TEXT NOT NULL,
                    right_text TEXT NOT NULL,
                    left_origin TEXT NOT NULL,
                    right_origin TEXT NOT NULL,
                    left_response_id INTEGER,
                    right_response_id INTEGER,
                    adapter TEXT NOT NULL,
                    settings_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS choices (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    compare_id INTEGER NOT NULL UNIQUE,
                    picked TEXT NOT NULL,
                    source TEXT NOT NULL,
                    revisions INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    response_id INTEGER NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    vote TEXT NOT NULL,
                    adapter TEXT NOT NULL,
                    settings_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def save_response(self, row: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO responses
                (prompt, text, adapter, temperature, max_new_tokens, seed, settings_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["prompt"],
                    row["text"],
                    row["adapter"],
                    row["temperature"],
                    row["max_new_tokens"],
                    row["seed"],
                    json.dumps(row["settings"], ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def get_response(self, response_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM responses WHERE id = ?", (response_id,))
            found = cur.fetchone()
        if found is None:
            return None
        data = dict(found)
        data["settings"] = json.loads(data["settings_json"])
        return data

    def save_comparison(self, row: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO comparisons
                (prompt, left_text, right_text, left_origin, right_origin,
                 left_response_id, right_response_id, adapter, settings_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["prompt"],
                    row["left_text"],
                    row["right_text"],
                    row["left_origin"],
                    row["right_origin"],
                    row.get("left_response_id"),
                    row.get("right_response_id"),
                    row["adapter"],
                    json.dumps(row["settings"], ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def get_comparison(self, compare_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM comparisons WHERE id = ?", (compare_id,))
            found = cur.fetchone()
        if found is None:
            return None
        return dict(found)

    def save_choice(self, compare_id: int, picked: str, source: str) -> int:
        # 비교 하나에 선택은 하나임. 다시 고르면 고친 값으로 바꾸고 고친 횟수를 셈
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO choices (compare_id, picked, source)
                VALUES (?, ?, ?)
                ON CONFLICT(compare_id) DO UPDATE SET
                    revisions = revisions + (picked <> excluded.picked),
                    picked = excluded.picked,
                    source = excluded.source,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (compare_id, picked, source),
            )
            cur = conn.execute("SELECT id FROM choices WHERE compare_id = ?", (compare_id,))
            found = cur.fetchone()
            return int(found["id"])

    def get_choice(self, compare_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM choices WHERE compare_id = ?", (compare_id,))
            found = cur.fetchone()
        if found is None:
            return None
        return dict(found)

    def save_feedback(self, row: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback
                (response_id, prompt, response, vote, adapter, settings_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    row["response_id"],
                    row["prompt"],
                    row["response"],
                    row["vote"],
                    row["adapter"],
                    json.dumps(row["settings"], ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def get_feedback(self, feedback_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,))
            found = cur.fetchone()
        if found is None:
            return None
        data = dict(found)
        data["settings"] = json.loads(data["settings_json"])
        return data

    def export_preferences(self) -> list[dict[str, Any]]:
        # 학습 형식으로 바꿈. 같은 글, 비슷함, 둘 다 나쁨은 뺌
        rows = []
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT c.prompt, c.left_text, c.right_text, c.adapter,
                       ch.picked, ch.source, ch.compare_id
                FROM choices ch
                JOIN comparisons c ON c.id = ch.compare_id
                ORDER BY ch.compare_id
                """
            )
            for found in cur.fetchall():
                item = dict(found)
                if item["picked"] not in {"left", "right"}:
                    continue
                left = (item["left_text"] or "").strip()
                right = (item["right_text"] or "").strip()
                if not left or not right or left == right:
                    continue
                if item["picked"] == "left":
                    chosen, rejected = left, right
                else:
                    chosen, rejected = right, left
                rows.append(
                    {
                        "prompt": item["prompt"],
                        "chosen": chosen,
                        "rejected": rejected,
                        "source": item["source"],
                        "compare_id": item["compare_id"],
                        "adapter": item["adapter"],
                    }
                )
        return rows
