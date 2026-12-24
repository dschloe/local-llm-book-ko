import threading
import time
from collections import deque


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests = 0
        self.errors = 0
        self.refusals = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._latencies: deque[float] = deque(maxlen=500)

    def observe(self, elapsed_s: float, status: int, refused: bool = False, usage: dict | None = None) -> None:
        # 질문 원문은 넣지 않음
        with self._lock:
            self.requests += 1
            if status >= 400:
                self.errors += 1
            if refused:
                self.refusals += 1
            self._latencies.append(float(elapsed_s))
            if usage:
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)

    def snapshot(self) -> dict:
        with self._lock:
            values = sorted(self._latencies)
            p50 = _percentile(values, 50)
            p95 = _percentile(values, 95)
            return {
                "requests": self.requests,
                "errors": self.errors,
                "refusals": self.refusals,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "latency_p50_s": p50,
                "latency_p95_s": p95,
                "latency_samples": len(values),
            }

    def prometheus(self) -> str:
        snap = self.snapshot()
        lines = [
            "# HELP docqa_requests_total 요청 수",
            "# TYPE docqa_requests_total counter",
            f"docqa_requests_total {snap['requests']}",
            "# HELP docqa_errors_total 오류 수",
            "# TYPE docqa_errors_total counter",
            f"docqa_errors_total {snap['errors']}",
            "# HELP docqa_refusals_total 거절 수",
            "# TYPE docqa_refusals_total counter",
            f"docqa_refusals_total {snap['refusals']}",
            "# HELP docqa_prompt_tokens_total 입력 토큰 수",
            "# TYPE docqa_prompt_tokens_total counter",
            f"docqa_prompt_tokens_total {snap['prompt_tokens']}",
            "# HELP docqa_completion_tokens_total 출력 토큰 수",
            "# TYPE docqa_completion_tokens_total counter",
            f"docqa_completion_tokens_total {snap['completion_tokens']}",
            "# HELP docqa_latency_p50_seconds 지연 p50",
            "# TYPE docqa_latency_p50_seconds gauge",
            f"docqa_latency_p50_seconds {snap['latency_p50_s']}",
            "# HELP docqa_latency_p95_seconds 지연 p95",
            "# TYPE docqa_latency_p95_seconds gauge",
            f"docqa_latency_p95_seconds {snap['latency_p95_s']}",
        ]
        return "\n".join(lines) + "\n"


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * (q / 100.0)
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    weight = rank - low
    return values[low] * (1.0 - weight) + values[high] * weight


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.start
