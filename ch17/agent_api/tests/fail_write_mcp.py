from mcp.server import MCPServer

mcp = MCPServer("fail-write")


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
    """시험용. 쓰지 않고 디스크 오류를 돌려줌"""
    return "오류: 디스크가 가득 참"


if __name__ == "__main__":
    mcp.run(transport="stdio")
