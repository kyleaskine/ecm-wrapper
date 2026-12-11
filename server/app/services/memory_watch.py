"""
Logs requests during which the API process's memory grew a lot.

PERFORMANCE_PLAN.md item 7. From 2026-12-09 12:30Z to 2026-12-10 13:00Z the
process held 250-400 MB instead of about 100 MB. The memory came back without
a restart, so this was not a leak. None of the following explained it: the
request mix in the nginx log, residue upload sizes, dashboard or P-1 page
traffic, or submissions whose raw_output hit the 1 MB cap. Next time, this
log line names the request.

What is measured is the process's anonymous memory: its heap, whether in RAM
or in swap (RssAnon + VmSwap in /proc/self/status). Plain RSS would not do on
the droplet. It also rises when swapped-out pages are read back in, and that
is not new memory.

The measurement covers the whole request, from arrival until the response
has been sent. It sees growth that is still held when the request ends, not
memory the request used and gave back before then. Route handlers run in a
thread pool, so growth during one request can come from another one. The
log line says how many other requests overlapped.
"""
import logging
import time
from typing import Callable, Optional

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

GROWTH_WARN_MB = 50
PATH_MAX_LEN = 200
_STATUS_FILE = "/proc/self/status"


def anonymous_memory_bytes() -> Optional[int]:
    """RssAnon + VmSwap of this process, or None where /proc has no such
    fields (not Linux)."""
    fields = {}
    try:
        with open(_STATUS_FILE, "rb") as status:
            for line in status:
                if line.startswith((b"RssAnon:", b"VmSwap:")):
                    name, value = line.split(b":", 1)
                    fields[name] = int(value.split()[0]) * 1024  # kB
    except (OSError, ValueError):
        return None
    if b"RssAnon" not in fields:
        return None
    return fields[b"RssAnon"] + fields.get(b"VmSwap", 0)


def _mb(n: int) -> str:
    return f"{n / (1024 * 1024):.0f} MB"


class MemoryWatchMiddleware:
    """Logs a warning for every HTTP request during which the process's
    anonymous memory grew by GROWTH_WARN_MB or more.

    Plain ASGI. The counters are touched only on the event loop, so they
    need no lock.
    """

    def __init__(self, app: ASGIApp, growth_warn_mb: float = GROWTH_WARN_MB,
                 reader: Callable[[], Optional[int]] = anonymous_memory_bytes):
        self.app = app
        self.threshold = int(growth_warn_mb * 1024 * 1024)
        self.reader = reader
        self.in_flight = 0
        self.started = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        before = self.reader() if scope["type"] == "http" else None
        if before is None:
            await self.app(scope, receive, send)
            return

        # Requests already running, plus those that start before this one ends
        already_running = self.in_flight
        started_before = self.started
        self.in_flight += 1
        self.started += 1
        start = time.perf_counter()
        received = 0
        status: Optional[int] = None

        async def receive_and_count() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
            return message

        async def send_and_note(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive_and_count, send_and_note)
        finally:
            self.in_flight -= 1
            overlapped = already_running + (self.started - started_before - 1)
            after = self.reader()
            if after is not None and after - before >= self.threshold:
                logger.warning(
                    "Memory grew %s during %s %r (status %s, request body %s, "
                    "%.2f s, %d other requests overlapped): %s -> %s",
                    _mb(after - before), scope.get("method", "?"),
                    scope.get("path", "")[:PATH_MAX_LEN], status,
                    f"{received / 1e6:.1f} MB" if received >= 100_000 else f"{received} B",
                    time.perf_counter() - start, overlapped, _mb(before), _mb(after),
                )
