import asyncio
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class Slot:
    def __init__(self, limiter: asyncio.Semaphore) -> None:
        self._limiter = limiter
        self._released = False

    def release(self) -> None:
        # 자리는 한 번만 돌려줌
        if self._released:
            return
        self._released = True
        self._limiter.release()


class StreamJob:
    # 스트림 하나가 쥔 생성기, 끊김 감시, 자리를 함께 정리함
    def __init__(
        self,
        iterator: Iterator[str],
        cancel: threading.Event,
        watcher: asyncio.Task,
        slot: Slot,
    ) -> None:
        self.cancel = cancel
        self._iterator = iterator
        self._watcher = watcher
        self._slot = slot
        self._pending: asyncio.Task | None = None
        self._closing: asyncio.Task | None = None

    def _next(self) -> str | None:
        try:
            return next(self._iterator)
        except StopIteration:
            return None

    async def next_piece(self) -> str | None:
        # 요청이 취소돼도 스레드에서 도는 작업은 놓치지 않음
        self._pending = asyncio.create_task(asyncio.to_thread(self._next))
        return await asyncio.shield(self._pending)

    async def _close(self) -> None:
        try:
            if self._pending is not None:
                await asyncio.wait({self._pending})
                if not self._pending.cancelled():
                    self._pending.exception()
            # 생성 스레드가 끝날 때까지 기다림
            await asyncio.to_thread(self._iterator.close)
        finally:
            self._watcher.cancel()
            self._slot.release()

    async def aclose(self) -> None:
        # 여러 번 불러도 정리는 한 번만 함
        self.cancel.set()
        if self._closing is None:
            self._closing = asyncio.create_task(self._close())
        await asyncio.shield(self._closing)


class SlotStreamingResponse(StreamingResponse):
    def __init__(self, content: AsyncIterator[bytes], job: StreamJob, **kwargs: Any) -> None:
        self._job = job
        super().__init__(content, **kwargs)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # 응답이 시작되지 못해도 자리를 돌려줌
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._job.aclose()
