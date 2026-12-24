import sys

from app.auth import parse_api_keys
from app.settings import load_settings


def main() -> int:
    # 키가 없으면 이유를 알리고 0이 아닌 코드로 끝냄
    settings = load_settings()
    try:
        mapping = parse_api_keys(settings.api_keys)
    except RuntimeError as exc:
        sys.stderr.write(str(exc) + "\n")
        return 1
    if not mapping:
        sys.stderr.write("API 키가 없어 서비스를 열지 않음\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
