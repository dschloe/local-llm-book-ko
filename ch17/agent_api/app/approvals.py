import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PendingApproval:
    approval_id: str
    run_id: str
    tool_name: str
    arguments: dict[str, Any]
    call_id: str
    messages: list[dict[str, Any]]
    tools_used: list[str]
    evidence: list[str]
    expires_at: float
    used: bool = False
    lock: Any = field(default=None)


class ApprovalStore:
    def __init__(self, ttl_s: float, max_items: int) -> None:
        self.ttl_s = max(0.05, ttl_s)
        self.max_items = max(1, max_items)
        self._items: OrderedDict[str, PendingApproval] = OrderedDict()

    def create(
        self,
        run_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        call_id: str,
        messages: list[dict[str, Any]],
        tools_used: list[str],
        evidence: list[str],
    ) -> PendingApproval:
        # 추측하기 어려운 번호를 한 번만 씀
        import asyncio

        self._purge()
        while len(self._items) >= self.max_items:
            self._drop_oldest_finished()
            if len(self._items) >= self.max_items:
                break
        approval_id = secrets.token_urlsafe(24)
        item = PendingApproval(
            approval_id=approval_id,
            run_id=run_id,
            tool_name=tool_name,
            arguments=dict(arguments),
            call_id=call_id,
            messages=list(messages),
            tools_used=list(tools_used),
            evidence=list(evidence),
            expires_at=time.monotonic() + self.ttl_s,
            lock=asyncio.Lock(),
        )
        self._items[approval_id] = item
        return item

    def get(self, approval_id: str) -> PendingApproval | None:
        # 만료된 번호도 남겨 두어 410으로 구분함
        self._purge(keep_expired=True)
        item = self._items.get(approval_id)
        if item is not None and item.expires_at < time.monotonic():
            # 만료를 확인하면 대화 원문을 지움
            item.messages = []
        return item

    def finish(self, item: PendingApproval) -> None:
        # 쓴 승인의 대화 원문은 지우고, 재사용 거절은 유효 시간 동안 유지함
        item.messages = []
        item.used = True
        item.expires_at = time.monotonic() + self.ttl_s

    def _purge(self, keep_expired: bool = False) -> None:
        now = time.monotonic()
        drop = []
        for key, item in self._items.items():
            if item.expires_at >= now:
                continue
            if keep_expired:
                # 만료를 확인하면 대화 원문을 지움
                item.messages = []
                continue
            drop.append(key)
        for key in drop:
            self._items.pop(key, None)
        while len(self._items) > self.max_items:
            self._drop_oldest_finished()
            if len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def _drop_oldest_finished(self) -> None:
        for key, item in list(self._items.items()):
            if item.used:
                self._items.pop(key, None)
                return
        if self._items:
            self._items.popitem(last=False)
