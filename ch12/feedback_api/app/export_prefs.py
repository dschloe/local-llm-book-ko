# 모은 비교를 학습 형식 jsonl로 내보냄
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.store import FeedbackStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="output/feedback.sqlite")
    parser.add_argument("--out", default="output/collected_preferences.jsonl")
    args = parser.parse_args()
    store = FeedbackStore(args.db)
    rows = store.export_preferences()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            packed = {
                "prompt": row["prompt"],
                "chosen": row["chosen"],
                "rejected": row["rejected"],
                "source": row["source"],
            }
            f.write(json.dumps(packed, ensure_ascii=False) + "\n")
    print("내보낸 쌍", len(rows), "파일", out.as_posix())


if __name__ == "__main__":
    main()
