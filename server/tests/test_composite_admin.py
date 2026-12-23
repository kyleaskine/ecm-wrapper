"""Admin composite deletion and bulk uploads."""
import pytest
from sqlalchemy.exc import IntegrityError

from conftest import create_composite
from app.models.composites import Composite
from app.models.projects import Project, ProjectComposite
from app.services.composites import CompositeService

BULK = "/api/v1/admin/composites/bulk-structured"


def bulk(admin_client, numbers, project_name="OPN"):
    return admin_client.post(BULK, json={
        "composites": [{"number": n} for n in numbers],
        "project_name": project_name,
    })


class TestDeleteComposite:
    def test_composite_in_a_project_is_deleted(self, admin_client, db_session):
        assert bulk(admin_client, ["1000003", "1000033"]).status_code == 200
        doomed, kept = (db_session.query(Composite).filter_by(number=n).one().id
                        for n in ("1000003", "1000033"))

        response = admin_client.delete(f"/api/v1/admin/composites/{doomed}")

        assert response.status_code == 200
        assert response.json()["deleted_project_links"] == 1
        db_session.expire_all()
        assert db_session.get(Composite, doomed) is None
        # The project and its other members stay
        assert db_session.query(Project).filter_by(name="OPN").count() == 1
        assert [link.composite_id for link in db_session.query(ProjectComposite)] == [kept]


def reject_number(monkeypatch, number, times):
    """Make the database reject one item, as an overlapping upload that commits
    the same number first does: the item's flush violates a unique constraint."""
    original = CompositeService.get_or_create_composite
    calls = {"n": 0}

    def get_or_create(self, db, value, **kwargs):
        if value == number and calls["n"] < times:
            calls["n"] += 1
            existing = db.query(Composite).first()
            db.add(Composite(number=existing.number, current_composite=value,
                             digit_length=len(value)))
            db.flush()  # raises IntegrityError, which breaks the transaction
        return original(self, db, value, **kwargs)

    monkeypatch.setattr(CompositeService, "get_or_create_composite", get_or_create)
    return calls


class TestBulkUpload:
    def test_rejected_item_does_not_lose_the_others(self, admin_client, db_session, monkeypatch):
        create_composite("999999937")
        reject_number(monkeypatch, "1000033", times=2)  # the retry fails too

        response = bulk(admin_client, ["1000003", "1000033", "1000037"])

        assert response.status_code == 200
        data = response.json()
        assert data["new_composites"] == 2
        assert data["invalid_numbers"] == 1
        assert "1000033" in data["errors"][0]
        assert "UNIQUE" in data["errors"][0] or "unique" in data["errors"][0]
        assert sorted(c.number for c in db_session.query(Composite)) == \
            ["1000003", "1000037", "999999937"]
        assert db_session.query(ProjectComposite).count() == 2

    def test_overlapping_upload_is_retried(self, admin_client, db_session, monkeypatch):
        create_composite("999999937")
        calls = reject_number(monkeypatch, "1000033", times=1)

        data = bulk(admin_client, ["1000003", "1000033"]).json()

        assert calls["n"] == 1
        assert (data["new_composites"], data["invalid_numbers"]) == (2, 0)
        assert db_session.query(ProjectComposite).count() == 2

    def test_nothing_stored_is_a_400_that_names_the_item(self, admin_client, db_session, monkeypatch):
        create_composite("999999937")
        reject_number(monkeypatch, "1000033", times=2)

        response = bulk(admin_client, ["1000033"])

        assert response.status_code == 400
        assert "1000033" in response.json()["detail"]
        assert db_session.query(Composite).count() == 1
        assert db_session.query(Project).count() == 0  # rolled back with the rest

    def test_invalid_numbers_alone_still_return_200(self, admin_client):
        # The trackers read invalid_numbers and errors from a 200
        response = bulk(admin_client, ["12a45"])
        assert response.status_code == 200
        assert response.json()["invalid_numbers"] == 1
