import argparse
import sys
from pathlib import Path

from app.audit import diagnose_audit, repair_audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="감사 로그의 정상 장애를 확인하고 복구함")
    parser.add_argument("--log", default="data/audit.jsonl")
    parser.add_argument("--tail", default="data/audit.tail")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)

    log_path = Path(args.log)
    tail_path = Path(args.tail)
    status, message, _, _ = diagnose_audit(log_path, tail_path)
    print("상태", status)
    print(message)
    if status not in {"tail_lag", "incomplete_last"}:
        print("복구할 정상 장애가 아님")
        return 1
    if not args.confirm:
        print("복구하려면 --confirm 을 붙일 것")
        return 2
    try:
        done = repair_audit(log_path, tail_path)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("복구함", done)
    print("복구 사실을 로그에 남김")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
