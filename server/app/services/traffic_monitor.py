"""
In-process record of public dashboard traffic, shown on the admin dashboard.

Crawlers make most of the requests to the public pages (/api/v1/dashboard/...):
about three quarters of ~800 a day in November 2026. After PERFORMANCE_PLAN.md
item 4 those requests are cheap, so no page cache was built (item 4b was
skipped). This module keeps enough numbers to notice if that changes:
requests and handler time per minute for the last 24 hours, the share from
self-declared bots, and the top user agents and routes. The admin dashboard
flags it when the public pages' handler time reaches HOUR_BUSY_WARN of the
last hour, or MINUTE_BUSY_WARN of a busy minute within it; that is the cue to
revisit 4b.

Handler time is wall time from the request's arrival to the start of its
response, summed over requests: overlapping requests add up, so it can exceed
the time elapsed, and it includes waits on the database droplet. It is a
measure of load, not of CPU. Sending the body to slow clients is not counted.

The numbers live in this process only. They reset when the worker restarts
(deploys, and --limit-max-requests, about weekly), and the dashboard says
what they cover.
"""
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from starlette.types import ASGIApp, Message, Receive, Scope, Send

PUBLIC_PREFIX = "/api/v1/dashboard"
WINDOW_MINUTES = 24 * 60

# Warn when public pages' handler time reaches this share of the time
HOUR_BUSY_WARN = 0.10    # 6 minutes in the last hour
MINUTE_BUSY_WARN = 0.50  # 30 seconds in one minute of the last hour...
MINUTE_WARN_MIN_REQUESTS = 20  # ...with this many requests (not one slow one)

# Bounds on what one hour can hold: user agents are client-chosen
MAX_KEYS_PER_HOUR = 200
USER_AGENT_MAX_LEN = 200
ROUTE_MAX_LEN = 200
UNMATCHED = "(unmatched)"

_DECLARED_BOT = re.compile(
    r"bot|crawl|spider|slurp|scrap|fetch|preview|headless|curl|wget|python|"
    r"httpx|go-http|java/|libwww|okhttp|axios",
    re.IGNORECASE,
)


def is_declared_bot(user_agent: str) -> bool:
    """True for user agents that say they are automated, or send none.

    Many scrapers send ordinary (often outdated) browser strings, so this
    undercounts crawlers; the load numbers do not depend on it.
    """
    return not user_agent or bool(_DECLARED_BOT.search(user_agent))


def route_label(scope: Scope) -> str:
    """The route template the request matched, e.g.
    /api/v1/dashboard/composites/{composite_id}/details, or UNMATCHED.

    Never the raw path, which the client chooses: a 404 for every junk path
    would otherwise fill the counters with long strings. scope["route"] is
    the public dashboard router's own route, whose path is relative to that
    router's prefix, PUBLIC_PREFIX.
    """
    route_path = getattr(scope.get("route"), "path", None)
    if not isinstance(route_path, str):
        return UNMATCHED
    return (PUBLIC_PREFIX + route_path)[:ROUTE_MAX_LEN]


@dataclass
class _Minute:
    requests: int = 0
    seconds: float = 0.0
    bot_requests: int = 0


@dataclass
class _Hour:
    user_agents: Counter = field(default_factory=Counter)  # (agent, declared bot)
    routes: Counter = field(default_factory=Counter)


def _count(counter: Counter, key: Any, other: Any) -> None:
    if key in counter or len(counter) < MAX_KEYS_PER_HOUR:
        counter[key] += 1
    else:
        counter[other] += 1


def _utc(timestamp: float) -> datetime:
    return datetime.fromtimestamp(timestamp, timezone.utc).replace(tzinfo=None)


class TrafficMonitor:
    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._lock = threading.Lock()
        self._minutes: Dict[int, _Minute] = {}
        self._hours: Dict[int, _Hour] = {}
        self.started_at = clock()

    def record(self, route: str, user_agent: str, seconds: float) -> None:
        """One request: its route_label(), user agent and handler time."""
        minute = int(self._clock() // 60)
        bot = is_declared_bot(user_agent)
        user_agent = user_agent[:USER_AGENT_MAX_LEN] or "(none)"
        route = route[:ROUTE_MAX_LEN]
        with self._lock:
            bucket = self._minutes.get(minute)
            if bucket is None:
                bucket = self._minutes[minute] = _Minute()
                self._prune(minute)
            bucket.requests += 1
            bucket.seconds += seconds
            bucket.bot_requests += bot
            hour = self._hours.setdefault(minute // 60, _Hour())
            _count(hour.user_agents, (user_agent, bot), ("(other)", False))
            _count(hour.routes, route, "(other)")

    def _prune(self, minute: int) -> None:
        oldest = minute - WINDOW_MINUTES + 1
        for m in [m for m in self._minutes if m < oldest]:
            del self._minutes[m]
        for h in [h for h in self._hours if (h + 1) * 60 <= oldest]:
            del self._hours[h]

    def snapshot(self, top: int = 5) -> Dict[str, Any]:
        """Numbers for the admin dashboard, with any warnings."""
        now = self._clock()
        minute = int(now // 60)
        with self._lock:
            self._prune(minute)
            minutes = {m: (b.requests, b.seconds, b.bot_requests) for m, b in self._minutes.items()}
            user_agents: Counter = Counter()
            routes: Counter = Counter()
            for hour in self._hours.values():
                user_agents.update(hour.user_agents)
                routes.update(hour.routes)
            # The tables keep whole hours, so they can reach back further
            # than the per-minute numbers
            tables_since = min(self._hours, default=minute // 60) * 3600

        def totals(rows: List[tuple]) -> Dict[str, Any]:
            requests = sum(r[0] for r in rows)
            seconds = sum(r[1] for r in rows)
            bots = sum(r[2] for r in rows)
            return {
                "requests": requests,
                "seconds": seconds,
                "bot_pct": bots / requests * 100 if requests else 0.0,
                "avg_ms": seconds / requests * 1000 if requests else 0.0,
            }

        last_hour = totals([v for m, v in minutes.items() if m > minute - 60])
        last_hour["busy_pct"] = last_hour["seconds"] / 3600 * 100
        window = totals(list(minutes.values()))

        def peak_of(items) -> Optional[Dict[str, Any]]:
            items = list(items)
            if not items:
                return None
            peak_minute, (requests, seconds, _) = max(items, key=lambda kv: kv[1][1])
            return {"at": _utc(peak_minute * 60), "requests": requests,
                    "seconds": seconds, "busy_pct": seconds / 60 * 100}

        peak = peak_of(minutes.items())
        # A busy minute warns only while it is recent, and only when many
        # requests made it busy: one request that ran into the 60 s timeout
        # is not crawler load
        busy_minute = peak_of((m, v) for m, v in minutes.items()
                              if m > minute - 60 and v[0] >= MINUTE_WARN_MIN_REQUESTS)

        warnings = []
        if last_hour["busy_pct"] >= HOUR_BUSY_WARN * 100:
            warnings.append(
                f"Public pages used {last_hour['seconds'] / 60:.1f} min of handler time "
                f"in the last hour ({last_hour['busy_pct']:.0f}% of the hour, "
                f"{last_hour['requests']} requests)."
            )
        if busy_minute and busy_minute["busy_pct"] >= MINUTE_BUSY_WARN * 100:
            warnings.append(
                f"Public pages used {busy_minute['seconds']:.0f} s of handler time in the "
                f"minute at {busy_minute['at']:%Y-%m-%d %H:%M} UTC "
                f"({busy_minute['requests']} requests)."
            )

        return {
            "since": _utc(max(self.started_at, now - WINDOW_MINUTES * 60)),
            "covered_hours": min(now - self.started_at, WINDOW_MINUTES * 60) / 3600,
            "last_hour": last_hour,
            "window": window,
            "peak_minute": peak,
            "top_user_agents": [(ua, n, bot) for (ua, bot), n in user_agents.most_common(top)],
            "top_routes": routes.most_common(top),
            "tables_since": _utc(max(self.started_at, tables_since)),
            "warnings": warnings,
            "hour_busy_warn_pct": HOUR_BUSY_WARN * 100,
            "minute_busy_warn_pct": MINUTE_BUSY_WARN * 100,
            "minute_warn_min_requests": MINUTE_WARN_MIN_REQUESTS,
        }


traffic_monitor = TrafficMonitor()


class PublicTrafficMiddleware:
    """Times every request to the public pages into traffic_monitor, from
    arrival to the start of the response.

    Plain ASGI, so other requests pass straight through.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "") if scope["type"] == "http" else ""
        if not (path == PUBLIC_PREFIX or path.startswith(PUBLIC_PREFIX + "/")):
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        response_started: List[float] = []

        async def send_and_time(message: Message) -> None:
            if message["type"] == "http.response.start" and not response_started:
                response_started.append(time.perf_counter())
            await send(message)

        try:
            await self.app(scope, receive, send_and_time)
        finally:
            end = response_started[0] if response_started else time.perf_counter()
            user_agent = next((value.decode("latin-1") for key, value in scope.get("headers", [])
                               if key == b"user-agent"), "")
            # The router has filled in scope["route"] by now
            traffic_monitor.record(route_label(scope), user_agent, end - start)
