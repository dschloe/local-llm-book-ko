import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, limit_per_min: int) -> None:
        self.limit = max(1, limit_per_min)
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key_id: str) -> bool:
        # 키별 1분 창에서 요청 수를 셈
        now = time.monotonic()
        window = self._hits[key_id]
        while window and now - window[0] >= 60.0:
            window.popleft()
        if len(window) >= self.limit:
            return False
        window.append(now)
        return True


class AuthFailBatcher:
    def __init__(self, limit_per_min: int) -> None:
        self.limit = max(1, limit_per_min)
        self._hits: deque[float] = deque()
        self._skipped = 0

    def take(self) -> tuple[bool, int]:
        # 상한 안이면 바로 기록하고, 넘치면 건너뛴 수를 나중에 묶음
        now = time.monotonic()
        while self._hits and now - self._hits[0] >= 60.0:
            self._hits.popleft()
        if len(self._hits) < self.limit:
            self._hits.append(now)
            skipped = self._skipped
            self._skipped = 0
            return True, skipped
        self._skipped += 1
        return False, 0

    def flush_skipped(self) -> int:
        # 남은 건너뛴 수를 꺼냄
        skipped = self._skipped
        self._skipped = 0
        return skipped
