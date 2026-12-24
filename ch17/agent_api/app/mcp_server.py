import sys
from pathlib import Path

from mcp.server import MCPServer

SERVICE_DIR = Path(__file__).resolve().parent.parent
ALLOW_DIR = SERVICE_DIR / "data" / "allowed"
LEAVE = {"E102": 7, "E210": 12}
WRITE_FILES = frozenset({"notice.txt"})
MAX_WRITE_CHARS = 200

mcp = MCPServer("hanbit-agent")


def _log(message: str) -> None:
    # stdio 통신을 지키려고 로그는 표준 오류로 보냄
    print(message, file=sys.stderr)


def _safe_path(filename: str) -> Path:
    # 서비스와 같은 이름 규칙을 서버 안에도 둠
    import re

    name = str(filename)
    if "\x00" in name or ":" in name:
        raise ValueError("파일 이름이 올바르지 않음")
    if not re.fullmatch(r"^[\w\-]+\.txt$", name):
        raise ValueError("파일 이름은 글자와 .txt 만 허용함")
    target = (ALLOW_DIR / name).resolve()
    allow = ALLOW_DIR.resolve()
    if target.parent != allow:
        raise ValueError("허용 폴더 바로 아래 파일만 다룸")
    return target


@mcp.tool()
def get_leave_balance(employee_id: str) -> str:
    """직원 사번으로 남은 연차 일수를 조회함. 읽기 전용"""
    _log("get_leave_balance 호출")
    emp = str(employee_id).strip()
    if emp == "":
        return "오류: employee_id가 비어 있음"
    if emp not in LEAVE:
        return f"오류: 사번 {emp} 를 찾지 못함"
    return f"남은 연차 {LEAVE[emp]}일"


@mcp.tool()
def read_policy_file(filename: str) -> str:
    """허용 폴더 안의 규정 파일 내용을 읽음. 읽기 전용"""
    _log("read_policy_file 호출")
    try:
        path = _safe_path(filename)
    except ValueError as err:
        return f"오류: {err}"
    if not path.exists():
        return f"오류: 파일 {filename} 이 없음"
    return path.read_text(encoding="utf-8").strip()


@mcp.tool()
def append_notice(filename: str, text: str) -> str:
    """notice.txt에 문장을 덧붙임. 쓰기는 서버가 승인 뒤에 실행함"""
    _log("append_notice 호출")
    body = str(text).strip()
    if body == "":
        return "오류: text가 비어 있음"
    if len(body) > MAX_WRITE_CHARS:
        return "오류: 쓰기 내용이 길이 상한을 넘음"
    if str(filename) not in WRITE_FILES:
        return "오류: 쓰기는 notice.txt 만 허용함"
    try:
        path = _safe_path(filename)
    except ValueError as err:
        return f"오류: {err}"
    if not path.exists():
        return f"오류: 파일 {filename} 이 없음"
    with path.open("a", encoding="utf-8") as f:
        f.write(body + "\n")
    return f"기록함: {filename}"


@mcp.resource("hanbit://leave-rule")
def leave_rule() -> str:
    """입사 뒤 부여하는 연차 규정 문장"""
    path = ALLOW_DIR / "leave.txt"
    return path.read_text(encoding="utf-8").strip()


if __name__ == "__main__":
    mcp.run(transport="stdio")
