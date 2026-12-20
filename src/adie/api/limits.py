"""Limits that protect the service from oversized and too frequent requests."""

from __future__ import annotations

import time
from threading import Lock

from starlette.types import ASGIApp, Message, Receive, Scope, Send


class BodyLimit:
    """Refuse large bodies, including those sent in chunks without announcing their size."""

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return
        body, more = bytearray(), True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return  # the client left
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.limit:
                headers = [(b"content-type", b"application/json"), (b"connection", b"close")]
                await send({"type": "http.response.start", "status": 413, "headers": headers})
                await send(
                    {"type": "http.response.body", "body": b'{"detail":"request too large"}'}
                )
                return
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


class RateLimit:
    """A bucket per caller that refills continuously. ``per_minute`` is also its size."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = Lock()

    def wait(self, caller: str, now: float | None = None) -> float:
        """Take one token. Returns 0, or the seconds to wait when there is none."""
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, then = self._buckets.get(caller, (float(self.per_minute), now))
            tokens = min(self.per_minute, tokens + (now - then) * self.per_minute / 60)
            allowed = tokens >= 1
            self._buckets[caller] = (tokens - allowed, now)
        return 0.0 if allowed else (1 - tokens) * 60 / self.per_minute
