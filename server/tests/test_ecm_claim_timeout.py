"""ECM assignments receive the same B1-based deadlines as residues."""
from datetime import datetime, timedelta

import pytest

from conftest import create_composite
from app.models.work_assignments import WorkAssignment


def make_composite(current_t=0.0):
    return create_composite(
        '1' * 195 + '3', current_t_level=current_t, target_t_level=85.0,
    )


def assert_assignment(response, db_session, days, b1):
    """The claim length, and the B1 recorded: the one the client starts at."""
    assert response.status_code == 200
    data = response.json()
    assert data['work_id']
    assignment = db_session.get(WorkAssignment, data['work_id'])
    assert assignment is not None
    assert assignment.expires_at - assignment.assigned_at == timedelta(days=days)
    assert datetime.fromisoformat(data['expires_at']) == assignment.expires_at
    assert assignment.b1 == b1
    # B2 and curves are the client's choice: nothing is recorded for them
    assert assignment.b2 is None
    assert assignment.curves_requested == 0


@pytest.mark.parametrize('current_t, b1, days', [
    (0.0, 250_000, 1),          # one batch: at least MIN_BATCH_B1
    (24.5, 250_000, 1),
    (59.99, 260_000_000, 1),
    (60.0, 850_000_000, 2),
    (64.99, 850_000_000, 2),
    (65.0, 2_900_000_000, 5),
    (69.99, 2_900_000_000, 5),
    (80.0, 25_000_000_000, 5),  # past the table: its last row
])
def test_stage1_uses_next_tlevel_b1(client, db_session, current_t, b1, days):
    make_composite(current_t)
    response = client.get('/api/v1/ecm-work', params={
        'client_id': 'gpu-producer', 'stage1_only': True,
    })
    assert_assignment(response, db_session, days, b1)


@pytest.mark.parametrize('b1, current_t, days', [
    (849_999_999, 0.0, 1),
    (850_000_000, 0.0, 2),
    (2_899_999_999, 0.0, 2),
    (2_900_000_000, 0.0, 5),
    (7_600_000_000, 0.0, 5),
    (43_000_000, 65.0, 1),
])
def test_explicit_b1_overrides_automatic_selection(client, db_session, b1, current_t, days):
    make_composite(current_t)
    response = client.get('/api/v1/ecm-work', params={
        'client_id': 'gpu-producer', 'stage1_only': True, 'requested_b1': b1,
    })
    assert_assignment(response, db_session, days, b1)


@pytest.mark.parametrize('days', [1, 2, 5, 14])
def test_explicit_timeout_remains_an_exact_override(client, db_session, days):
    make_composite(65.0)
    response = client.get('/api/v1/ecm-work', params={
        'client_id': 'gpu-producer', 'stage1_only': True, 'timeout_days': days,
    })
    assert_assignment(response, db_session, days, 2_900_000_000)


@pytest.mark.parametrize('invalid', [
    {'timeout_days': 0}, {'timeout_days': -1}, {'requested_b1': 0},
])
def test_invalid_request_does_not_assign_work(client, db_session, invalid):
    make_composite()
    response = client.get('/api/v1/ecm-work', params={
        'client_id': 'gpu-producer', 'stage1_only': True, **invalid,
    })
    assert response.status_code == 422
    assert db_session.query(WorkAssignment).count() == 0


@pytest.mark.parametrize('current_t, b1, days', [
    (0.0, 11_000, 1),           # a t-level climb has no batch minimum
    (20.0, 50_000, 1),
    (59.99, 260_000_000, 1),
    (60.0, 850_000_000, 2),
    (64.99, 850_000_000, 2),
    (65.0, 2_900_000_000, 5),
    (80.0, 25_000_000_000, 5),
])
def test_tlevel_request_uses_next_tlevel_b1(client, db_session, current_t, b1, days):
    # ecm_client.py --standard [--gpu] without --b1 sends no hints, then
    # climbs from the next t-level step: from t60 that is B1=850e6. Before
    # 2026-12 these recorded and were timed from a server suggestion that
    # never exceeded 86e6, so every claim was one day.
    make_composite(current_t)
    response = client.get('/api/v1/ecm-work', params={'client_id': 'tlevel-worker'})
    assert_assignment(response, db_session, days, b1)


def test_progress_report_never_shortens_the_claim(client, db_session):
    # /ecm-work records no curve count, so the old curves x B1 estimate gave
    # a progress report a 5-minute deadline, cutting a 5-day claim short.
    make_composite(65.0)
    work_id = client.get('/api/v1/ecm-work', params={'client_id': 'w'}).json()['work_id']
    assert client.post(f'/api/v1/work/{work_id}/claim', params={'client_id': 'w'}).status_code == 200
    assert client.post(f'/api/v1/work/{work_id}/start', params={'client_id': 'w'}).status_code == 200
    before = db_session.get(WorkAssignment, work_id).expires_at
    response = client.put(f'/api/v1/work/{work_id}/progress',
                          params={'client_id': 'w', 'curves_completed': 1})
    assert response.status_code == 200
    db_session.expire_all()
    assignment = db_session.get(WorkAssignment, work_id)
    assert assignment.expires_at >= before
    # and the claim restarts at the B1's tier, as a submission renews it
    assert assignment.expires_at - datetime.utcnow() > timedelta(days=4, hours=23)


def test_requested_b1_beyond_storable_range_is_rejected(client, db_session):
    # requested_b1 is stored (BIGINT): past the submit bound it is a 422,
    # not a failed insert (500)
    make_composite()
    response = client.get('/api/v1/ecm-work', params={
        'client_id': 'w', 'requested_b1': 10**20,
    })
    assert response.status_code == 422
    assert db_session.query(WorkAssignment).count() == 0
