"""
Dashboard queries (PERFORMANCE_PLAN.md item 4).

- get_aggregated_attempts finds the most recently worked composites from the
  newest attempts, caps the detail rows per composite, and applies a
  client_id filter to the stats and detail rows as well as to the choice of
  composites.
- The P-1/P+1 status page counts, filters and pages in SQL.
- The leaderboard and the dashboards' counters use fewer queries for the
  same numbers.
"""
import itertools
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from unittest.mock import patch

import pytest

from app.constants import get_b1_above_tlevel
from app.models.attempts import ECMAttempt
from app.models.composites import Composite
from app.utils import query_helpers
from app.utils.query_helpers import get_aggregated_attempts
from conftest import create_composite

NOW = datetime.utcnow()
_numbers = itertools.count(10**30 + 1)


def composite(db, target: Optional[float] = 40.0, **kwargs) -> int:
    """A composite with a distinct 31-digit number; returns its id."""
    number = str(next(_numbers))
    factored = kwargs.pop("is_fully_factored", False)
    created = create_composite(number, target_t_level=target, **kwargs)
    if factored:
        db.get(Composite, created["id"]).is_fully_factored = True
        db.commit()
    return created["id"]


def attempt(db, composite_id: int, minutes_ago: float, client_id: str = "c1",
            method: str = "ecm", b1: int = 50000, curves: int = 10,
            superseded_by: Optional[int] = None) -> int:
    row = ECMAttempt(
        composite_id=composite_id, client_id=client_id, method=method, b1=b1,
        b2=None if method != "ecm" else b1 * 100, curves_requested=curves,
        curves_completed=curves, program="gmp-ecm", superseded_by=superseded_by,
        created_at=NOW - timedelta(minutes=minutes_ago),
    )
    db.add(row)
    db.commit()
    return row.id


def ids(aggregated) -> List[int]:
    return [entry["composite"].id for entry in aggregated]


class TestRecentComposites:
    @pytest.fixture
    def busy(self, db_session) -> Dict[str, int]:
        """A has the 30 newest attempts; then B, C and D, newest first."""
        db = db_session
        c = {name: composite(db) for name in "ABCD"}
        for minute in range(1, 31):
            attempt(db, c["A"], minute)
        attempt(db, c["B"], 31)
        attempt(db, c["C"], 32)
        attempt(db, c["B"], 33)
        attempt(db, c["A"], 34)
        attempt(db, c["D"], 40)
        attempt(db, c["C"], 50)
        return c

    def test_widens_the_window_until_it_holds_enough_composites(self, db_session, busy):
        # The first window (10 per composite asked for) holds only A
        with patch.object(query_helpers, "RECENT_ATTEMPTS_WINDOW", 1):
            first_two, _ = get_aggregated_attempts(db_session, limit=2, attempts_per_composite=0)
            page_two, _ = get_aggregated_attempts(db_session, limit=2, offset=2, attempts_per_composite=0)
            everything, _ = get_aggregated_attempts(db_session, limit=10, attempts_per_composite=0)
        assert ids(first_two) == [busy["A"], busy["B"]]
        assert ids(page_two) == [busy["C"], busy["D"]]
        assert ids(everything) == [busy[n] for n in "ABCD"]

    def test_window_and_full_aggregation_agree(self, db_session, busy):
        # A method filter takes the full-aggregation path
        windowed, _ = get_aggregated_attempts(db_session, limit=10)
        full, _ = get_aggregated_attempts(db_session, limit=10, method="ecm")
        assert ids(windowed) == ids(full) == [busy[n] for n in "ABCD"]
        for w, f in zip(windowed, full):
            for key in ("attempt_count", "total_curves", "earliest_attempt", "latest_attempt"):
                assert w[key] == f[key]
            assert [a.id for a in w["attempts"]] == [a.id for a in f["attempts"]]
        assert windowed[0]["attempt_count"] == 31
        assert windowed[0]["latest_attempt"] == NOW - timedelta(minutes=1)

    def test_ties_at_the_window_edge_follow_the_tie_break(self, db_session):
        db = db_session
        busy, low, high = composite(db), composite(db), composite(db)
        for minute in range(1, 20):
            attempt(db, busy, minute)
        attempt(db, low, 30)
        attempt(db, high, 30)  # same created_at as low's
        # The window (20 attempts) has room for only one of the tied pair
        with patch.object(query_helpers, "RECENT_ATTEMPTS_WINDOW", 1):
            windowed, _ = get_aggregated_attempts(db, limit=2, attempts_per_composite=0)
        full, _ = get_aggregated_attempts(db, limit=2, method="ecm", attempts_per_composite=0)
        assert ids(windowed) == ids(full) == [busy, high]

    def test_detail_rows_are_capped_per_composite(self, db_session, busy):
        # Used to take limit * attempts_per_composite newest attempts overall,
        # so A's 31 attempts filled every slot and B got none
        aggregated, _ = get_aggregated_attempts(db_session, limit=2, attempts_per_composite=5)
        a_rows, b_rows = (entry["attempts"] for entry in aggregated)
        assert len(a_rows) == 5 and len(b_rows) == 2
        assert [r.created_at for r in a_rows] == [NOW - timedelta(minutes=m) for m in range(1, 6)]

    def test_no_detail_rows_when_not_asked_for(self, db_session, busy):
        aggregated, _ = get_aggregated_attempts(db_session, limit=4, attempts_per_composite=0)
        assert all(entry["attempts"] == [] for entry in aggregated)

    def test_total_only_when_asked_for(self, db_session, busy):
        assert get_aggregated_attempts(db_session, limit=1)[1] == 4
        assert get_aggregated_attempts(db_session, limit=1, with_total=False)[1] is None
        assert get_aggregated_attempts(db_session, limit=1, client_id="c1")[1] == 4
        assert get_aggregated_attempts(db_session, limit=1, client_id="nobody")[1] == 0

    def test_client_filter_applies_to_stats_and_detail_rows(self, db_session):
        db = db_session
        shared, theirs = composite(db), composite(db)
        attempt(db, shared, 1, client_id="c2", curves=100)
        attempt(db, shared, 2, client_id="c1", curves=10)
        attempt(db, shared, 3, client_id="c1", curves=10)
        attempt(db, shared, 4, client_id="c2", curves=100)
        attempt(db, theirs, 5, client_id="c2")

        aggregated, total = get_aggregated_attempts(db, client_id="c1")

        assert total == 1
        (entry,) = aggregated
        assert entry["composite"].id == shared
        assert (entry["attempt_count"], entry["total_curves"]) == (2, 20)
        assert entry["latest_attempt"] == NOW - timedelta(minutes=2)
        assert {a.client_id for a in entry["attempts"]} == {"c1"}


class TestP1Status:
    @pytest.fixture
    def coverage(self, db_session) -> Dict[str, int]:
        db = db_session
        c = {
            "both": composite(db, 40.0),
            "pm1": composite(db, 40.0),
            "pp1": composite(db, 45.0),
            "below": composite(db, 50.0),
            "bare": composite(db, 35.0),
            "ecm_only": composite(db, 30.0),
        }
        # Not on the page at all
        for excluded in (composite(db, 40.0, is_fully_factored=True),
                         composite(db, 40.0, is_active=False),
                         composite(db, None)):
            attempt(db, excluded, 1, method="pm1", b1=10**12)

        req = get_b1_above_tlevel  # the B1 a composite's target requires
        attempt(db, c["both"], 1, method="pm1", b1=req(40), curves=1)
        attempt(db, c["both"], 2, method="pp1", b1=req(40) * 2, curves=3)
        attempt(db, c["pm1"], 3, method="pm1", b1=req(40) // 10, curves=1)
        attempt(db, c["pm1"], 4, method="pm1", b1=req(40), curves=1)
        attempt(db, c["pm1"], 5, method="pp1", b1=req(40) - 1, curves=3)
        attempt(db, c["pp1"], 6, method="pp1", b1=req(45), curves=3)
        attempt(db, c["below"], 7, method="pm1", b1=req(50) - 1, curves=1)
        attempt(db, c["ecm_only"], 8, method="ecm", b1=10**12, curves=1000)
        return c

    def get(self, client, **params):
        response = client.get("/api/v1/dashboard/p1-testing-status", params=params)
        assert response.status_code == 200
        return response.context

    def test_summary_and_rows(self, client, coverage):
        ctx = self.get(client)
        assert ctx["summary"] == {
            "total": 6, "pm1_complete": 2, "pp1_complete": 2, "both_complete": 1, "neither": 3,
            "pm1_pct": 2 / 6 * 100, "pp1_pct": 2 / 6 * 100, "both_pct": 1 / 6 * 100,
            "neither_pct": 3 / 6 * 100, "total_pm1_curves": 4, "total_pp1_curves": 9,
        }
        rows = {row["id"]: row for row in ctx["composites"]}
        assert rows[coverage["pm1"]] == {
            "id": coverage["pm1"], "digit_length": 31, "target_t_level": 40.0,
            "required_b1": get_b1_above_tlevel(40), "pm1_done": True, "pp1_done": False,
            "pm1_max_b1": get_b1_above_tlevel(40), "pp1_max_b1": get_b1_above_tlevel(40) - 1,
            "pm1_curves": 2, "pp1_curves": 3, "coverage_score": 1,
        }
        assert rows[coverage["bare"]]["pm1_max_b1"] == 0 and rows[coverage["bare"]]["pm1_curves"] == 0
        assert rows[coverage["ecm_only"]]["coverage_score"] == 0
        # Ordered by target t-level, then id
        assert [row["id"] for row in ctx["composites"]] == [
            coverage[n] for n in ("ecm_only", "bare", "both", "pm1", "pp1", "below")]

    @pytest.mark.parametrize("status_filter, expected", [
        ("none", ["ecm_only", "bare", "below"]),
        ("pm1_only", ["pm1"]),
        ("pp1_only", ["pp1"]),
        ("complete", ["both"]),
        ("bogus", ["ecm_only", "bare", "both", "pm1", "pp1", "below"]),
    ])
    def test_status_filter(self, client, coverage, status_filter, expected):
        ctx = self.get(client, status_filter=status_filter)
        assert [row["id"] for row in ctx["composites"]] == [coverage[n] for n in expected]
        assert ctx["total"] == len(expected)
        assert ctx["summary"]["total"] == 6  # the summary ignores the status filter

    def test_pagination_and_target_range(self, client, coverage):
        ctx = self.get(client, limit=2, offset=1, min_target_tlevel=35, max_target_tlevel=45)
        assert [row["id"] for row in ctx["composites"]] == [coverage["both"], coverage["pm1"]]
        assert ctx["summary"]["total"] == ctx["total"] == 4
        assert (ctx["page"], ctx["total_pages"], ctx["showing_from"], ctx["showing_to"]) == (1, 2, 2, 3)
        assert ctx["has_prev"] and ctx["has_next"]

        beyond = self.get(client, offset=100)
        assert beyond["composites"] == [] and beyond["total"] == 6

    def test_empty(self, client):
        ctx = self.get(client)
        assert ctx["composites"] == [] and ctx["total"] == 0
        assert ctx["summary"]["total"] == 0 and ctx["summary"]["pm1_pct"] == 0


class TestRequiredB1:
    def test_p1_work_assigns_the_b1_its_filter_and_the_status_page_use(self, client, db_session):
        # target 0.0 used to be assigned the t35 B1 (`target or 35.0`), while
        # the SQL filter and the status page used the table lookup
        c = composite(db_session, 0.0)
        data = client.get("/api/v1/p1-work", params={"client_id": "p1-client"}).json()
        assert data["composite_id"] == c
        assert data["pm1_b1"] == get_b1_above_tlevel(0.0) == 50000
        page = client.get("/api/v1/dashboard/p1-testing-status").context
        assert page["composites"][0]["required_b1"] == data["pm1_b1"]


@pytest.mark.parametrize("path", ["/api/v1/dashboard/curves", "/api/v1/dashboard/p1-testing-status"])
def test_huge_offsets_are_rejected_not_a_server_error(client, path):
    # Offsets reach SQL (OFFSET, and the /curves window), which takes bigints
    assert client.get(path, params={"offset": 10**18}).status_code == 422
    assert client.get(path, params={"offset": 10**7}).status_code == 200


class TestLeaderboard:
    def test_totals_and_ranking(self, client, db_session):
        db = db_session
        c = composite(db)
        attempt(db, c, 10, client_id="small", curves=5)
        attempt(db, c, 20, client_id="big", curves=50)
        attempt(db, c, 30, client_id="big", curves=50)
        stage2 = attempt(db, c, 40, client_id="tie", curves=5)
        attempt(db, c, 50, client_id="tie", curves=999, superseded_by=stage2)  # superseded
        attempt(db, c, 60 * 24 * 40, client_id="old", curves=10**6)  # outside 30 days

        response = client.get("/api/v1/dashboard/leaderboard")

        assert response.status_code == 200
        ctx = response.context
        assert [(r.client_id, r.total_curves, r.attempt_count) for r in ctx["top_by_curves"]] == [
            ("big", 100, 2), ("small", 5, 1), ("tie", 5, 1)]
        assert ctx["total_curves_period"] == 110
        assert ctx["active_clients"] == 3


class TestCounters:
    def test_public_dashboard_counts(self, client, db_session):
        db = db_session
        low, high = composite(db, priority=1), composite(db, priority=9)
        composite(db, priority=9, is_fully_factored=True)
        stage2 = attempt(db, low, 1)
        attempt(db, low, 2, superseded_by=stage2)
        attempt(db, high, 3)
        attempt(db, high, 4)

        everything = client.get("/api/v1/dashboard/").context
        assert (everything["total_composites"], everything["fully_factored"],
                everything["total_attempts"]) == (3, 1, 3)

        nine = client.get("/api/v1/dashboard/", params={"priority": 9}).context
        assert (nine["total_composites"], nine["fully_factored"], nine["total_attempts"]) == (2, 1, 2)
        assert ids(nine["attempts"]) == [high]

    def test_admin_summary_counts(self, admin_client, db_session):
        from conftest import create_work_assignment

        db = db_session
        a = composite(db)
        composite(db, None)
        composite(db, is_fully_factored=True)
        attempt(db, a, 1)
        create_work_assignment(a, "worker")

        summary = admin_client.get("/api/v1/admin/stats/summary").json()

        assert summary["overview"] == {
            "total_composites": 3, "factored_composites": 1, "unfactored_composites": 2,
            "active_work_assignments": 1, "active_clients": 1,
        }
        assert summary["recent_activity_24h"] == {"new_attempts": 1, "factors_found": 0}
        assert summary["t_level_targeting"] == {"composites_with_targets": 1}
