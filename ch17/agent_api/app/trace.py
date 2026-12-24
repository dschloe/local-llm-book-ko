import time
from collections import OrderedDict
from typing import Any


class TraceStore:
    def __init__(self, max_runs: int, ttl_s: float) -> None:
        self.max_runs = max(1, max_runs)
        self.ttl_s = max(0.0, ttl_s)
        self._items: OrderedDict[str, tuple[float, list[dict[str, Any]]]] = OrderedDict()

    def start(self, run_id: str) -> None:
        # 새 실행 기록을 열고 오래된 항목을 지움
        self._purge()
        self._items[run_id] = (time.monotonic() + self.ttl_s, [])
        self._items.move_to_end(run_id)
        while len(self._items) > self.max_runs:
            self._items.popitem(last=False)

    def add(
        self,
        run_id: str,
        kind: str,
        status: str,
        elapsed_ms: int,
        tool_name: str | None = None,
    ) -> None:
        self._purge()
        item = self._items.get(run_id)
        if item is None:
            self.start(run_id)
            item = self._items[run_id]
        _, steps = item
        steps.append(
            {
                "step": len(steps) + 1,
                "kind": kind,
                "tool_name": tool_name,
                "elapsed_ms": elapsed_ms,
                "status": status,
            }
        )

    def get(self, run_id: str) -> list[dict[str, Any]] | None:
        self._purge()
        item = self._items.get(run_id)
        if item is None:
            return None
        return [dict(step) for step in item[1]]

    def _purge(self) -> None:
        now = time.monotonic()
        expired = [key for key, (expires_at, _) in self._items.items() if expires_at < now]
        for key in expired:
            self._items.pop(key, None)
