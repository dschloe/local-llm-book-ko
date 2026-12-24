import re
from pathlib import Path


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_dockerfile(text: str) -> list[str]:
    errors = []
    if "FROM python:3.13" not in text:
        errors.append("FROM이 없음")
    if "uvicorn" not in text or "app.main:app" not in text:
        errors.append("진입점이 없음")
    if "EXPOSE 8000" not in text:
        errors.append("포트가 없음")
    return errors


def check_compose(text: str, root: Path) -> list[str]:
    errors = []
    if "docqa:" not in text:
        errors.append("docqa 서비스가 없음")
    if "API_KEYS" not in text:
        errors.append("API_KEYS가 없음")
    if "8443:443" not in text:
        errors.append("프록시 포트 매핑이 없음")
    if re.search(r'"\d+:8000"', text):
        errors.append("서비스 포트가 바깥에 열려 있음")
    # 상대 경로는 compose 파일이 있는 폴더를 기준으로 풀림
    source = re.search(r"- (\S+):/docs:ro", text)
    if source is None or not (root / source.group(1) / "documents.jsonl").is_file():
        errors.append("문서 폴더를 찾지 못함")
    return errors


def check_nginx(text: str) -> list[str]:
    errors = []
    if "ssl_certificate" not in text:
        errors.append("TLS 인증서 설정이 없음")
    if "proxy_buffering off" not in text:
        errors.append("SSE 버퍼링을 끄지 않음")
    if "proxy_read_timeout" not in text:
        errors.append("시간 제한이 없음")
    return errors


def check_windows(text: str) -> list[str]:
    errors = []
    if "nssm" not in text or "app.main:app" not in text:
        errors.append("서비스 등록 예시가 없음")
    if "실행하지 않음" not in text:
        errors.append("실행하지 않는다는 표시가 없음")
    return errors


def main() -> int:
    root = Path(__file__).resolve().parent
    checks = {
        "Dockerfile": check_dockerfile(read(root / "Dockerfile")),
        "compose": check_compose(read(root / "compose.yaml"), root),
        "nginx": check_nginx(read(root / "nginx.conf")),
        "windows": check_windows(read(root / "install_windows_service.ps1")),
    }
    failed = 0
    for name, errors in checks.items():
        if errors:
            failed += 1
            print(name, "실패", ",".join(errors))
        else:
            print(name, "통과")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
