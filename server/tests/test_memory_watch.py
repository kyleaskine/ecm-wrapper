"""
The memory-growth log (app/services/memory_watch.py), PERFORMANCE_PLAN.md item 7.
"""
import asyncio
import logging
import sys

import pytest

from app.main import app
from app.services.memory_watch import MemoryWatchMiddleware, anonymous_memory_bytes

LOGGER = "app.services.memory_watch"
MB = 1024 * 1024


def http_scope(method="POST", path="/api/v1/submit_result"):
    return {"type": "http", "method": method, "path": path, "headers": []}


def make_app(body_to_hold=0, status=200, started=None, release=None, fail=False, held=None):
    """An ASGI app that reads the request, optionally holds memory in `held`,
    and replies."""
    async def asgi(scope, receive, send):
        while (await receive()).get("more_body"):
            pass
        if body_to_hold and held is not None:
            held.append(b"x" * body_to_hold)  # written, so it is resident
        if started:
            started.set()
        if release:
            await release.wait()
        if fail:
            raise RuntimeError("handler failed")
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    return asgi


def run(middleware, scope=None, body=b"{}"):
    sent = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope or http_scope(), receive, send))
    return sent


def readings(*values):
    it = iter(values)
    return lambda: next(it)


def warnings_of(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


@pytest.fixture(autouse=True)
def capture(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_reads_this_process_memory_and_sees_real_growth(caplog):
    memory = anonymous_memory_bytes()
    assert memory is not None and memory > 0
    held: list = []
    sent = run(MemoryWatchMiddleware(make_app(body_to_hold=80 * MB, held=held)), body=b"y" * 300_000)
    assert sent[0]["status"] == 200
    [line] = warnings_of(caplog)
    assert line.startswith("Memory grew ")
    assert "during POST '/api/v1/submit_result' (status 200, request body 0.3 MB" in line
    assert "0 other requests overlapped" in line
    held.clear()


def test_small_growth_is_not_logged(caplog):
    run(MemoryWatchMiddleware(make_app(), reader=readings(100 * MB, 149 * MB)))
    assert warnings_of(caplog) == []


def test_growth_at_the_threshold_is_logged(caplog):
    run(MemoryWatchMiddleware(make_app(status=201), reader=readings(100 * MB, 150 * MB)),
        body=b"z" * 40)
    assert warnings_of(caplog) == [
        "Memory grew 50 MB during POST '/api/v1/submit_result' (status 201, "
        "request body 40 B, 0.00 s, 0 other requests overlapped): 100 MB -> 150 MB"]


def test_overlapping_requests_are_counted():
    async def two_requests():
        a_started, b_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        values = iter(range(0, 10 * 30 * MB, 30 * MB))
        watch = MemoryWatchMiddleware(
            make_app(started=a_started, release=release), reader=lambda: next(values))

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            pass

        first = asyncio.ensure_future(watch(http_scope(path="/a"), receive, send))
        await a_started.wait()
        watch.app = make_app(started=b_started, release=release)
        second = asyncio.ensure_future(watch(http_scope(path="/b"), receive, send))
        await b_started.wait()
        assert watch.in_flight == 2
        release.set()
        await asyncio.gather(first, second)
        assert watch.in_flight == 0

    logger = logging.getLogger(LOGGER)
    records = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger.addHandler(handler)
    try:
        asyncio.run(two_requests())
    finally:
        logger.removeHandler(handler)
    lines = sorted(r.getMessage() for r in records)
    assert len(lines) == 2
    assert all("1 other requests overlapped" in line for line in lines)


def test_a_failing_request_is_still_logged(caplog):
    watch = MemoryWatchMiddleware(make_app(fail=True), reader=readings(0, 90 * MB))
    with pytest.raises(RuntimeError):
        run(watch)
    [line] = warnings_of(caplog)
    assert "(status None," in line
    assert watch.in_flight == 0


def test_the_logged_path_is_escaped_and_bounded(caplog):
    path = "/api/v1/x\nFAKE LOG LINE" + "p" * 500
    run(MemoryWatchMiddleware(make_app(), reader=readings(0, 60 * MB)),
        scope=http_scope(method="GET", path=path))
    [line] = warnings_of(caplog)
    assert "\n" not in line and "\\nFAKE LOG LINE" in line
    assert "p" * 200 not in line


def test_passes_through_without_proc_or_for_non_http(caplog):
    calls = []

    def reader():
        calls.append(1)
        return None

    sent = run(MemoryWatchMiddleware(make_app(), reader=reader))
    assert sent[0]["status"] == 200 and calls == [1]

    async def lifespan_app(scope, receive, send):
        calls.append("app")

    async def receive():
        return {}

    async def send(message):
        pass

    asyncio.run(MemoryWatchMiddleware(lifespan_app, reader=reader)({"type": "lifespan"}, receive, send))
    assert calls == [1, "app"]  # the reader is not called for non-HTTP scopes
    assert warnings_of(caplog) == []


def test_installed_on_the_app(client):
    assert MemoryWatchMiddleware in [m.cls for m in app.user_middleware]
    assert client.get("/health").status_code == 200
