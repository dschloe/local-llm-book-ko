import time

from mcp.server import MCPServer

mcp = MCPServer("hang-agent")


@mcp.tool()
def get_leave_balance(employee_id: str) -> str:
    """시험용. 호출되면 끝나지 않음"""
    time.sleep(8)
    return employee_id


@mcp.tool()
def read_policy_file(filename: str) -> str:
    """시험용. 호출되면 끝나지 않음"""
    time.sleep(8)
    return filename


@mcp.tool()
def append_notice(filename: str, text: str) -> str:
    """시험용. 호출되면 끝나지 않음"""
    time.sleep(8)
    return filename + text


if __name__ == "__main__":
    mcp.run(transport="stdio")
