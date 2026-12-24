import asyncio
import logging
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import MCPError, RequestTimeoutError

from app.paths import check_write_file, safe_path
from app.settings import Settings

READ_TOOLS = ("get_leave_balance", "read_policy_file")
WRITE_TOOLS = ("append_notice",)
ALLOWED_TOOLS = READ_TOOLS + WRITE_TOOLS


class McpHostError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class McpTimeoutError(McpHostError):
    def __init__(self) -> None:
        super().__init__("MCP 도구 호출이 제한 시간을 넘김")


class McpHost:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None
        self.pid: int | None = None

    async def start(self) -> None:
        # stdio로 로컬 MCP 서버를 띄움
        command = self.settings.mcp_command or sys.executable
        args = list(self.settings.mcp_args) or [str(self.settings.mcp_server_path)]
        params = StdioServerParameters(
            command=command,
            args=args,
            cwd=str(self.settings.service_dir),
        )
        self._stack = AsyncExitStack()
        try:
            self._client = await self._stack.enter_async_context(Client(params))
        except Exception as exc:
            await self.stop()
            raise McpHostError("MCP 서버를 시작하지 못함") from exc

    async def stop(self) -> None:
        stack = self._stack
        self._stack = None
        self._client = None
        self.pid = None
        if stack is not None:
            try:
                await stack.aclose()
            except Exception:
                logging.getLogger("agent_api").info("MCP 서버를 정리하지 못함")

    async def alive(self) -> bool:
        # 클라이언트 객체만 보지 않고 실제 응답을 확인함
        if self._client is None:
            return False
        try:
            await asyncio.wait_for(
                self._client.list_tools(),
                timeout=min(2.0, self.settings.mcp_timeout_s),
            )
            return True
        except (TimeoutError, RequestTimeoutError):
            # 이번 확인만 실패로 하고 연결은 유지함
            return False
        except Exception:
            # 서버가 실제로 죽은 경우에만 연결을 버림
            self._client = None
            return False

    async def list_openai_tools(self) -> list[dict[str, Any]]:
        # MCP 도구 목록을 OpenAI tools 형식으로 바꿈
        client = self._require()
        try:
            listed = await asyncio.wait_for(
                client.list_tools(),
                timeout=self.settings.mcp_timeout_s,
            )
        except TimeoutError as exc:
            raise McpTimeoutError() from exc
        except Exception as exc:
            raise McpHostError("MCP 서버가 응답하지 않음") from exc
        tools = []
        for tool in listed.tools:
            if tool.name not in ALLOWED_TOOLS:
                continue
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.input_schema,
                    },
                }
            )
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        timeout_s: float | None = None,
    ) -> tuple[str, bool]:
        if name not in ALLOWED_TOOLS:
            return "오류: 허용하지 않은 도구임", True
        if name in {"read_policy_file", "append_notice"}:
            try:
                safe_path(self.settings.allow_dir, arguments.get("filename", ""))
            except ValueError as exc:
                return f"오류: {exc}", True
        if name == "append_notice":
            try:
                check_write_file(str(arguments.get("filename", "")))
            except ValueError as exc:
                return f"오류: {exc}", True
            text = str(arguments.get("text") or "")
            if len(text.strip()) > self.settings.max_write_chars:
                return "오류: 쓰기 내용이 길이 상한을 넘음", True
        client = self._require()
        limit = self.settings.mcp_timeout_s if timeout_s is None else max(0.05, timeout_s)
        try:
            result = await asyncio.wait_for(
                client.call_tool(name, arguments, read_timeout_seconds=limit),
                timeout=limit,
            )
        except (TimeoutError, RequestTimeoutError) as exc:
            raise McpTimeoutError() from exc
        except MCPError as exc:
            if name in WRITE_TOOLS:
                raise McpHostError("MCP 서버가 응답하지 않음") from exc
            return "오류: 도구 호출이 실패함", True
        except Exception as exc:
            raise McpHostError("MCP 서버가 응답하지 않음") from exc
        texts = []
        for block in result.content:
            text = getattr(block, "text", None)
            if text:
                texts.append(text)
        body = "\n".join(texts) if texts else ""
        is_error = bool(result.is_error) or body.startswith("오류:")
        return body, is_error

    def _require(self) -> Client:
        if self._client is None:
            raise McpHostError("MCP 서버가 응답하지 않음")
        return self._client
