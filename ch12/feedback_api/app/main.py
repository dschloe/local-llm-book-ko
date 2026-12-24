import random
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.engine import Engine, FakeEngine, LocalEngine
from app.errors import (
    error_body,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.schemas import (
    AdapterRequest,
    ChoiceRequest,
    CompareRequest,
    FeedbackRequest,
    GenerateRequest,
)
from app.settings import Settings, load_settings
from app.store import FeedbackStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _settings_snapshot(settings: Settings, adapter: str, temperature: float, max_new_tokens: int, seed: int) -> dict:
    return {
        "adapter": adapter,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "load_in_4bit": settings.load_in_4bit,
        "model_id": settings.model_id,
    }


class GenerateGate:
    def __init__(self, max_waiting: int) -> None:
        self.max_waiting = max(0, max_waiting)
        self._waiting = 0
        self._lock = threading.Lock()
        self._slot = threading.Semaphore(1)

    def try_enter(self) -> bool:
        with self._lock:
            if self._waiting >= self.max_waiting:
                return False
            self._waiting += 1
        self._slot.acquire()
        with self._lock:
            self._waiting -= 1
        return True

    def leave(self) -> None:
        self._slot.release()


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    settings = settings or load_settings()
    store = FeedbackStore(settings.db_path)
    gate = GenerateGate(settings.max_generate_queue)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if engine is not None:
            app.state.engine = engine
        elif settings.fake_engine:
            app.state.engine = FakeEngine(default=settings.default_adapter)
        else:
            app.state.engine = LocalEngine(settings)
        app.state.settings = settings
        app.state.store = store
        try:
            yield
        finally:
            app.state.engine.close()

    app = FastAPI(title="feedback_api", lifespan=lifespan)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    def resolve_adapter(name: str | None) -> str:
        current = app.state.engine.current_adapter()
        chosen = name or current
        allowed = set(app.state.engine.list_adapters())
        if chosen not in allowed:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("등록되지 않은 어댑터임", "invalid_adapter"),
            )
        if "/" in chosen or "\\" in chosen or ".." in chosen:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("등록되지 않은 어댑터임", "invalid_adapter"),
            )
        return chosen

    def run_generate(prompt: str, adapter: str, temperature: float, max_new: int, seed: int) -> tuple[str, int]:
        if not gate.try_enter():
            raise StarletteHTTPException(
                status_code=429,
                detail=error_body("생성 대기 요청이 많음", "too_many_requests"),
            )
        try:
            text = app.state.engine.generate(prompt, adapter, temperature, max_new, seed)
        except KeyError:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("등록되지 않은 어댑터임", "invalid_adapter"),
            )
        except StarletteHTTPException:
            raise
        except Exception:
            raise StarletteHTTPException(
                status_code=503,
                detail=error_body("응답을 만들지 못함", "generate_error"),
            )
        finally:
            gate.leave()
        snap = _settings_snapshot(settings, adapter, temperature, max_new, seed)
        response_id = app.state.store.save_response(
            {
                "prompt": prompt,
                "text": text,
                "adapter": adapter,
                "temperature": temperature,
                "max_new_tokens": max_new,
                "seed": seed,
                "settings": snap,
            }
        )
        return text, response_id

    @app.get("/health")
    def health() -> JSONResponse:
        if not app.state.engine.ready():
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html)

    @app.get("/adapters")
    def adapters() -> dict:
        return {
            "adapters": app.state.engine.list_adapters(),
            "current": app.state.engine.current_adapter(),
        }

    @app.post("/adapters")
    def switch_adapter(body: AdapterRequest) -> dict:
        name = resolve_adapter(body.name)
        try:
            app.state.engine.switch_adapter(name)
        except KeyError:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("등록되지 않은 어댑터임", "invalid_adapter"),
            )
        except Exception:
            raise StarletteHTTPException(
                status_code=503,
                detail=error_body("어댑터를 바꾸지 못함", "adapter_error"),
            )
        return {"current": app.state.engine.current_adapter()}

    @app.post("/generate")
    def generate(body: GenerateRequest) -> dict:
        adapter = resolve_adapter(body.adapter)
        temperature = settings.temperature_a if body.temperature is None else body.temperature
        max_new = body.max_new_tokens or settings.max_new_tokens
        text, response_id = run_generate(body.prompt, adapter, temperature, max_new, settings.seed)
        return {
            "response_id": response_id,
            "text": text,
            "adapter": adapter,
            "settings": _settings_snapshot(settings, adapter, temperature, max_new, settings.seed),
        }

    @app.post("/compare")
    def compare(body: CompareRequest) -> dict:
        adapter = resolve_adapter(body.adapter)
        seed_a = settings.seed
        seed_b = settings.seed + 1
        text_a, id_a = run_generate(
            body.prompt, adapter, settings.temperature_a, settings.max_new_tokens, seed_a
        )
        text_b, id_b = run_generate(
            body.prompt, adapter, settings.temperature_b, settings.max_new_tokens, seed_b
        )
        # 요청마다 자리를 섞음. 시험에서는 엔진이 고정 문자열을 줌
        swap = bool(random.getrandbits(1))
        if swap:
            left, right = text_b, text_a
            left_id, right_id = id_b, id_a
            left_origin, right_origin = "b", "a"
        else:
            left, right = text_a, text_b
            left_id, right_id = id_a, id_b
            left_origin, right_origin = "a", "b"
        compare_id = app.state.store.save_comparison(
            {
                "prompt": body.prompt,
                "left_text": left,
                "right_text": right,
                "left_origin": left_origin,
                "right_origin": right_origin,
                "left_response_id": left_id,
                "right_response_id": right_id,
                "adapter": adapter,
                "settings": {
                    "a": _settings_snapshot(
                        settings, adapter, settings.temperature_a, settings.max_new_tokens, seed_a
                    ),
                    "b": _settings_snapshot(
                        settings, adapter, settings.temperature_b, settings.max_new_tokens, seed_b
                    ),
                    "swapped": swap,
                },
            }
        )
        return {
            "compare_id": compare_id,
            "left": left,
            "right": right,
            "left_id": left_id,
            "right_id": right_id,
            "adapter": adapter,
        }

    @app.post("/compare/choice")
    def compare_choice(body: ChoiceRequest) -> dict:
        row = app.state.store.get_comparison(body.compare_id)
        if row is None:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("비교 번호가 없음", "invalid_request"),
            )
        choice_id = app.state.store.save_choice(body.compare_id, body.picked, body.source)
        origin = None
        if body.picked == "left":
            origin = row["left_origin"]
        elif body.picked == "right":
            origin = row["right_origin"]
        same_text = (row["left_text"] or "").strip() == (row["right_text"] or "").strip()
        usable = body.picked in {"left", "right"} and not same_text
        return {
            "choice_id": choice_id,
            "picked": body.picked,
            "picked_origin": origin,
            "revisions": app.state.store.get_choice(body.compare_id)["revisions"],
            "usable_preference": usable,
        }

    @app.post("/feedback")
    def feedback(body: FeedbackRequest) -> dict:
        stored = app.state.store.get_response(body.response_id)
        if stored is None:
            raise StarletteHTTPException(
                status_code=400,
                detail=error_body("응답 번호가 없음", "invalid_request"),
            )
        fid = app.state.store.save_feedback(
            {
                "response_id": stored["id"],
                "prompt": stored["prompt"],
                "response": stored["text"],
                "vote": body.vote,
                "adapter": stored["adapter"],
                "settings": stored["settings"],
            }
        )
        return {
            "feedback_id": fid,
            "adapter": stored["adapter"],
            "response_id": stored["id"],
        }

    @app.get("/export/preferences")
    def export_preferences() -> dict:
        rows = app.state.store.export_preferences()
        return {"n": len(rows), "rows": rows}

    return app


app = create_app()
