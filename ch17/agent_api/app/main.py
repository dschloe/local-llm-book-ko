import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent import AgentError, AgentRunner
from app.approvals import ApprovalStore
from app.errors import (
    error_body,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.mcp_host import McpHost, McpHostError
from app.schemas import AgentApproveRequest, AgentRunRequest
from app.settings import Settings, load_settings
from app.trace import TraceStore
from app.upstream import UpstreamClient, UpstreamError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("agent_api")


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    traces = TraceStore(settings.trace_max_runs, settings.trace_ttl_s)
    approvals = ApprovalStore(settings.approval_ttl_s, settings.approval_max_items)
    limiter = asyncio.Semaphore(max(1, settings.max_concurrency))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = UpstreamClient(settings, transport=transport)
        mcp = McpHost(settings)
        try:
            await mcp.start()
        except McpHostError:
            logger.info("MCP 서버를 시작하지 못함")
        runner = AgentRunner(settings, client, mcp, traces, approvals)
        app.state.client = client
        app.state.mcp = mcp
        app.state.runner = runner
        app.state.settings = settings
        app.state.traces = traces
        try:
            yield
        finally:
            await mcp.stop()
            await client.aclose()

    app = FastAPI(title="agent_api", lifespan=lifespan)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    async def _acquire() -> None:
        try:
            await asyncio.wait_for(limiter.acquire(), timeout=settings.timeout_s)
        except TimeoutError:
            raise StarletteHTTPException(
                status_code=429,
                detail=error_body("동시 요청이 가득 참", "rate_limited"),
            )

    @app.get("/health")
    async def health() -> JSONResponse:
        up_ok = await app.state.client.health()
        mcp_ok = await app.state.mcp.alive()
        if not up_ok or not mcp_ok:
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.post("/v1/agent/run")
    async def agent_run(body: AgentRunRequest):
        await _acquire()
        try:
            result = await app.state.runner.run(body.question)
            logger.info("실행 완료 status=%s", result.get("status"))
            return JSONResponse(content=result)
        except AgentError as exc:
            raise StarletteHTTPException(
                status_code=exc.status_code,
                detail=error_body(exc.message, exc.err_type),
            )
        except UpstreamError as exc:
            raise StarletteHTTPException(
                status_code=exc.status_code,
                detail=error_body(exc.message, exc.err_type),
            )
        finally:
            limiter.release()

    @app.post("/v1/agent/approve")
    async def agent_approve(body: AgentApproveRequest):
        await _acquire()
        try:
            result = await app.state.runner.decide(body.approval_id, body.decision)
            logger.info("승인 처리 status=%s", result.get("status"))
            return JSONResponse(content=result)
        except AgentError as exc:
            raise StarletteHTTPException(
                status_code=exc.status_code,
                detail=error_body(exc.message, exc.err_type),
            )
        except UpstreamError as exc:
            raise StarletteHTTPException(
                status_code=exc.status_code,
                detail=error_body(exc.message, exc.err_type),
            )
        finally:
            limiter.release()

    @app.get("/v1/agent/trace/{run_id}")
    async def agent_trace(run_id: str):
        steps = app.state.traces.get(run_id)
        if steps is None:
            raise StarletteHTTPException(
                status_code=404,
                detail=error_body("실행 기록이 없음", "trace_missing"),
            )
        return JSONResponse(content={"run_id": run_id, "steps": steps})

    return app


app = create_app()
