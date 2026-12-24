"""manifest, verify, licenses 명령을 나눔"""

import argparse
import json
import sys
from pathlib import Path

from airgap_tools.licenses import collect_licenses
from airgap_tools.manifest import write_manifest
from airgap_tools.paths import PathEscapeError
from airgap_tools.verify import verify_manifest


def error_text(exc: BaseException) -> str:
    # 예외 이름 대신 짧은 원인을 냄
    if isinstance(exc, FileNotFoundError):
        return "파일이 없음"
    if isinstance(exc, json.JSONDecodeError):
        return "목록 JSON이 깨짐"
    if isinstance(exc, PathEscapeError):
        return "폴더 밖 경로"
    text = str(exc).strip()
    if text:
        return text
    return "실행 중 문제가 생김"


def cmd_manifest(args: argparse.Namespace) -> int:
    data = write_manifest(Path(args.root), Path(args.out))
    print("목록 파일을 저장함", Path(args.out).name)
    print("파일 수를 셈", data["file_count"])
    print("목록 파일의 sha256은 따로 전달해야 함")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    report = verify_manifest(Path(args.root), Path(args.manifest))
    print("바뀐 파일 수를 셈", len(report["changed"]))
    print("빠진 파일 수를 셈", len(report["missing"]))
    print("추가된 파일 수를 셈", len(report["added"]))
    print("폴더 밖 경로 수를 셈", len(report["escaped"]))
    for key, label in (
        ("changed", "바뀜"),
        ("missing", "빠짐"),
        ("added", "추가됨"),
        ("escaped", "폴더 밖"),
    ):
        for item in report[key]:
            print(label, item)
    if report["ok"]:
        print("목록과 파일이 같음")
        return 0
    print("문제가 있어 종료 코드 1을 냄")
    return 1


def cmd_licenses(args: argparse.Namespace) -> int:
    rows = collect_licenses(Path(args.wheels))
    print("이름\t버전\t라이선스\t파일")
    for row in rows:
        print(f"{row['name']}\t{row['version']}\t{row['license']}\t{row['file']}")
    print("휠 수를 셈", len(rows))
    print("자동 판정은 법률 검토를 대신하지 않음")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="폐쇄망 반입 점검 도구")
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("manifest", help="파일 목록과 해시를 저장함")
    p_manifest.add_argument("--root", required=True, help="목록을 만들 폴더")
    p_manifest.add_argument("--out", required=True, help="JSON 목록 경로")
    p_manifest.set_defaults(func=cmd_manifest)

    p_verify = sub.add_parser("verify", help="목록과 실제 파일을 대조함")
    p_verify.add_argument("--root", required=True, help="검사할 폴더")
    p_verify.add_argument("--manifest", required=True, help="JSON 목록 경로")
    p_verify.set_defaults(func=cmd_verify)

    p_licenses = sub.add_parser("licenses", help="휠 라이선스 표기를 모음")
    p_licenses.add_argument("--wheels", required=True, help="휠 폴더")
    p_licenses.set_defaults(func=cmd_licenses)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(error_text(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
