"""POST /composites/top-progress: ranking and project names."""
from sqlalchemy import event

from conftest import get_test_engine

URL = "/api/v1/composites/top-progress"


def upload(admin_client, project, rows):
    response = admin_client.post("/api/v1/admin/composites/bulk-structured", json={
        "composites": [{"number": n, "prior_t_level": t, "is_active": True} for n, t in rows],
        "project_name": project,
    })
    assert response.status_code == 200


def test_project_names_and_ranking(admin_client):
    # 60-digit numbers: target t-level 30ish, so a prior sets the progress
    a, b, c = ("1" * 59 + d for d in "379")
    upload(admin_client, "OPN", [(a, 20.0), (b, 10.0)])
    upload(admin_client, "Aliquot", [(a, 20.0)])
    upload(admin_client, None, [(c, 15.0)])

    data = admin_client.post(URL, json={}).json()

    ranked = [(item["number"], sorted(item["projects"])) for item in data["composites"]]
    assert ranked == [(a, ["Aliquot", "OPN"]), (c, []), (b, ["OPN"])]
    assert data["total"] == 3


def test_statement_count_does_not_grow_with_the_list(admin_client):
    engine, _ = get_test_engine()
    for size, start in ((2, 0), (20, 100)):
        upload(admin_client, f"p{size}",
               [(str(10**59 + 7 + 2 * (start + i)), 5.0) for i in range(size)])
    statements = []
    listener = lambda *args: statements.append(1)  # noqa: E731
    event.listen(engine, "before_cursor_execute", listener)
    try:
        for project in ("p2", "p20"):
            statements.clear()
            items = admin_client.post(URL, json={"project_name": project, "limit": 100}).json()["composites"]
            assert all(item["projects"] == [project] for item in items)
            if project == "p2":
                small = len(statements)
    finally:
        event.remove(engine, "before_cursor_execute", listener)
    assert len(statements) == small
