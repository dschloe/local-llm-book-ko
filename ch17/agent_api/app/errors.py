from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


def error_body(message: str, err_type: str) -> dict:
    # 내부 정보 없이 오류 뼈대만 돌려줌
    return {"error": {"message": message, "type": err_type}}


async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail:
        body = detail
    else:
        body = error_body("요청을 처리하지 못함", "http_error")
    return JSONResponse(status_code=exc.status_code, content=body)


async def validation_exception_handler(_: Request, __: RequestValidationError) -> JSONResponse:
    # 검증 오류에 입력 원문을 넣지 않음
    return JSONResponse(
        status_code=400,
        content=error_body("잘못된 입력임", "invalid_request"),
    )


async def unhandled_exception_handler(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content=error_body("내부 오류가 남", "internal_error"),
    )
