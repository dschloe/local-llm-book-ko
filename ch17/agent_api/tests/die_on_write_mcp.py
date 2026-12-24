import os
from pathlib import Path

from mcp.server import MCPServer

mcp = MCPServer("die-on-write")
ALLOW = Path(__file__).resolve().parent.parent / "data" / "allowed"


@mcp.tool()
def get_leave_balance(employee_id: str) -> str:
    """시험용 읽기"""
    return f"남은 연차 {employee_id}"


@mcp.tool()
def read_policy_file(filename: str) -> str:
    """시험용 읽기"""
    return filename


@mcp.tool()
def append_notice(filename: str, text: str) -> str:
    """쓰는 도중에 프로세스를 끝냄"""
    path = ALLOW / filename
    with path.open("a", encoding="utf-8") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())
    os._exit(1)


if __name__ == "__main__":
    mcp.run(transport="stdio")
