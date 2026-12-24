import hashlib
import json
import time
from collections import OrderedDict
from typing import Any


class ResponseCache:
    def __init__(self, max_size: int, ttl_s: float) -> None:
        self.max_size = max(1, max_size)
        self.ttl_s = max(0.0, ttl_s)
        self._items: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def make_key(self, payload: dict[str, Any]) -> str:
        # 요청 본문을 정렬해 키를 만듦
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        # 만료된 항목은 버림
        self._purge()
        item = self._items.get(key)
        if item is None:
            return None
        expires_at, value = item
        if expires_at < time.monotonic():
            self._items.pop(key, None)
            return None
        self._items.move_to_end(key)
        return json.loads(json.dumps(value))

    def set(self, key: str, value: dict[str, Any]) -> None:
        # 크기 한도를 넘으면 오래된 항목을 지움
        self._purge()
        stored = json.loads(json.dumps(value))
        self._items[key] = (time.monotonic() + self.ttl_s, stored)
        self._items.move_to_end(key)
        while len(self._items) > self.max_size:
            self._items.popitem(last=False)

    def _purge(self) -> None:
        now = time.monotonic()
        expired = [key for key, (expires_at, _) in self._items.items() if expires_at < now]
        for key in expired:
            self._items.pop(key, None)

    def __len__(self) -> int:
        self._purge()
        return len(self._items)
