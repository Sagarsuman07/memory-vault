"""Thread-safe, process-local request quota and cooldown tracking."""
from __future__ import annotations

from collections import deque
from threading import RLock
import time


class ProviderQuota:
    """Conservative RPM/RPD gate shared by all workers in this process.

    Limits of zero disable local prediction; provider-side 429 responses still
    trigger a cooldown. Provider quotas are account/project scoped, not key scoped.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._requests: dict[str, deque[float]] = {}
        self._cooldowns: dict[str, float] = {}

    def reserve(self, provider: str, rpm: int = 0, rpd: int = 0) -> bool:
        now = time.monotonic()
        with self._lock:
            if self._cooldowns.get(provider, 0.0) > now:
                return False
            events = self._requests.setdefault(provider, deque())
            while events and now - events[0] >= 86400:
                events.popleft()
            recent_minute = sum(1 for stamp in events if now - stamp < 60)
            if (rpm > 0 and recent_minute >= rpm) or (rpd > 0 and len(events) >= rpd):
                return False
            events.append(now)
            return True

    def rate_limited(self, provider: str, retry_after: float | None = None,
                     daily: bool = False) -> None:
        delay = max(0.0, retry_after or (86400.0 if daily else 60.0))
        with self._lock:
            self._cooldowns[provider] = max(
                self._cooldowns.get(provider, 0.0), time.monotonic() + delay
            )

    def clear_cooldown(self, provider: str) -> None:
        with self._lock:
            self._cooldowns.pop(provider, None)


quota_tracker = ProviderQuota()
