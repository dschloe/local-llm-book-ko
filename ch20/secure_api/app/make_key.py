import argparse
import json
import secrets
import sys
from pathlib import Path

from app.auth import hash_key


def _load_store(path: Path) -> dict:
    # 기존 해시 목록을 읽음
    if not path.is_file():
        return {"keys": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
        raise RuntimeError("키 파일 형식이 아님")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="API 키를 만들고 해시만 저장함")
    parser.add_argument("--role", choices=["user", "admin"], required=True)
    parser.add_argument("--id", dest="key_id", required=True)
    parser.add_argument("--out", default="data/keys.json")
    args = parser.parse_args(argv)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    store = _load_store(path)
    for row in store["keys"]:
        if str(row.get("id")) == args.key_id:
            print("같은 식별자가 이미 있음", file=sys.stderr)
            return 1

    raw = secrets.token_urlsafe(32)
    store["keys"].append(
        {
            "id": args.key_id,
            "role": args.role,
            "hash": hash_key(raw),
        }
    )
    path.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("키 원문은 한 번만 보여 줌")
    print(raw)
    print("파일에는 해시만 저장함")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
