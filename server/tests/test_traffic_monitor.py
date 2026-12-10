"""
The public-page traffic monitor behind the admin dashboard's crawler-load
panel (app/services/traffic_monitor.py).
"""
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from app.services import traffic_monitor as tm
from app.services.traffic_monitor import TrafficMonitor, is_declared_bot

BROWSER = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36"
CRAWLER = "Mozilla/5.0 (compatible; ElevenlabsCrawler/1.0; +https://elevenlabs.io/docs/bots)"
START = 1_800_000_000.0  # on a minute boundary


class Clock:
    def __init__(self):
        self.now = START

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def monitor(clock):
    return TrafficMonitor(clock=clock)


def test_declared_bots():
    assert is_declared_bot(CRAWLER)
    assert is_declared_bot("Mozilla/5.0 (compatible; Amazonbot/0.1)")
    assert is_declared_bot("python-requests/2.32")
    assert is_declared_bot("")
    assert not is_declared_bot(BROWSER)


ROOT = "/api/v1/dashboard/"
CURVES = "/api/v1/dashboard/curves"


def test_quiet_traffic_has_no_warnings(monitor, clock):
    for i in range(30):
        clock.now = START + i * 100
        monitor.record(ROOT, CRAWLER if i % 3 else BROWSER, 0.2)

    snap = monitor.snapshot()

    assert snap["warnings"] == []
    assert snap["window"]["requests"] == 30
    assert snap["window"]["avg_ms"] == pytest.approx(200)
    assert snap["window"]["bot_pct"] == pytest.approx(20 / 30 * 100)
    assert snap["last_hour"]["requests"] == 30  # all within 2,900 s
    assert snap["last_hour"]["busy_pct"] == pytest.approx(6.0 / 3600 * 100)
    assert snap["top_user_agents"][0] == (CRAWLER, 20, True)
    assert snap["top_routes"] == [(ROOT, 30)]


def test_last_hour_counts_only_the_last_hour(monitor, clock):
    monitor.record(ROOT, BROWSER, 1.0)
    clock.now = START + 2 * 3600
    monitor.record(ROOT, BROWSER, 2.0)
    snap = monitor.snapshot()
    assert snap["last_hour"]["requests"] == 1
    assert snap["last_hour"]["busy_pct"] == pytest.approx(2.0 / 3600 * 100)
    assert snap["window"]["requests"] == 2


def test_busy_hour_warns(monitor, clock):
    # 400 requests at 1 s each, spread over the hour: 11% of it
    for i in range(400):
        clock.now = START + i * 9
        monitor.record(CURVES, CRAWLER, 1.0)
    snap = monitor.snapshot()
    assert snap["warnings"] == [
        "Public pages used 6.7 min of handler time in the last hour (11% of the hour, 400 requests)."]


def test_busy_minute_warns(monitor, clock):
    clock.now = START + 3600
    for _ in range(80):
        monitor.record("/api/v1/dashboard/p1-testing-status", CRAWLER, 0.4)
    snap = monitor.snapshot()
    assert snap["peak_minute"]["requests"] == 80
    assert snap["peak_minute"]["seconds"] == pytest.approx(32)
    assert any("32 s of handler time in the minute" in w and "(80 requests)" in w
               for w in snap["warnings"])


def test_one_slow_request_does_not_warn(monitor, clock):
    # A request that ran into the 60 s timeout fills its minute on its own
    monitor.record(CURVES, BROWSER, 60.0)
    snap = monitor.snapshot()
    assert snap["peak_minute"]["seconds"] == pytest.approx(60)
    assert snap["warnings"] == []


def test_busy_minute_stops_warning_after_an_hour(monitor, clock):
    for _ in range(80):
        monitor.record(CURVES, CRAWLER, 0.5)
    assert monitor.snapshot()["warnings"]
    clock.now = START + 3600
    snap = monitor.snapshot()
    assert snap["warnings"] == []
    assert snap["peak_minute"]["requests"] == 80  # still shown as the busiest


def test_old_minutes_are_dropped(monitor, clock):
    monitor.record("/api/v1/dashboard/composites/{composite_id}/details", CRAWLER, 50.0)
    clock.now = START + 25 * 3600
    monitor.record(ROOT, BROWSER, 0.1)
    snap = monitor.snapshot()
    assert snap["window"]["requests"] == 1
    assert snap["peak_minute"]["seconds"] == pytest.approx(0.1)
    assert snap["top_routes"] == [(ROOT, 1)]
    assert snap["covered_hours"] == 24


def test_tables_say_which_hours_they_cover(monitor, clock):
    clock.now = START + 30 * 60  # half past the hour
    monitor.record(ROOT, BROWSER, 0.1)
    clock.now = START + 24 * 3600 + 40 * 60  # the minute counts have dropped it...
    snap = monitor.snapshot()
    assert snap["window"]["requests"] == 0
    assert snap["top_routes"] == [(ROOT, 1)]  # ...the hour table has not
    assert snap["tables_since"] == datetime.fromtimestamp(START, timezone.utc).replace(tzinfo=None)
    assert snap["since"] > snap["tables_since"]


def test_bot_flag_comes_from_the_full_user_agent(monitor):
    hidden = "Mozilla/5.0 " + "x" * 300 + " SomeBot/1.0"
    monitor.record(ROOT, hidden, 0.1)
    monitor.record(ROOT, "(none)", 0.1)
    rows = {ua: bot for ua, _, bot in monitor.snapshot()["top_user_agents"]}
    assert rows[hidden[:tm.USER_AGENT_MAX_LEN]] is True
    assert rows["(none)"] is False  # a client that literally sends "(none)"


def test_distinct_keys_are_bounded(monitor):
    for i in range(tm.MAX_KEYS_PER_HOUR + 50):
        monitor.record(f"/r{i}" + "z" * 1000, f"agent-{chr(65 + i % 26)}{'x' * (i // 26)}", 0.01)
    monitor.record(ROOT, "y" * 1000, 0.01)
    snap = monitor.snapshot(top=1000)
    agents = {ua: n for ua, n, _ in snap["top_user_agents"]}
    assert len(agents) == tm.MAX_KEYS_PER_HOUR + 1
    assert agents["(other)"] == 51
    routes = dict(snap["top_routes"])
    assert len(routes) == tm.MAX_KEYS_PER_HOUR + 1 and routes["(other)"] == 51
    assert max(len(r) for r in routes) <= tm.ROUTE_MAX_LEN


class TestThroughTheApp:
    @pytest.fixture
    def fresh(self, clock):
        monitor = TrafficMonitor(clock=clock)
        with patch.object(tm, "traffic_monitor", monitor):
            yield monitor

    def test_middleware_records_route_templates_of_public_pages_only(self, client, fresh):
        client.get("/api/v1/dashboard/leaderboard", headers={"User-Agent": CRAWLER})
        client.get("/api/v1/dashboard/composites/999999/details", headers={"User-Agent": BROWSER})
        client.get("/api/v1/dashboard/composites/5/details", headers={"User-Agent": BROWSER})
        client.get("/api/v1/dashboard/" + "j" * 5000, headers={"User-Agent": CRAWLER})  # 404
        client.get("/health", headers={"User-Agent": CRAWLER})
        client.get("/api/v1/dashboardx", headers={"User-Agent": CRAWLER})

        snap = fresh.snapshot()
        assert snap["window"]["requests"] == 4
        assert dict(snap["top_routes"]) == {
            "/api/v1/dashboard/leaderboard": 1,
            "/api/v1/dashboard/composites/{composite_id}/details": 2,
            tm.UNMATCHED: 1,
        }
        assert snap["window"]["seconds"] > 0

    def test_admin_dashboard_shows_panel_and_warning(self, admin_client, fresh):
        page = admin_client.get("/api/v1/admin/dashboard").text
        assert "Public Page Traffic" in page
        assert "Public page load is high" not in page

        for _ in range(80):
            fresh.record(CURVES, CRAWLER, 0.5)
        page = admin_client.get("/api/v1/admin/dashboard").text
        assert "Public page load is high" in page
        assert "40 s of handler time in the minute" in page
        assert "ElevenlabsCrawler" in page
