"""Column sorting for the dashboard table.

The table is server-paginated, so sorting has to happen in the query. Sorting
the fifteen rows the browser happens to be holding would reorder the page and
call it a sorted table, which is worse than not offering the control at all.

Scoping is covered by tests/test_mongodb_scoping.py. This file covers what the
sweep cannot see: whether the whitelist holds, and whether paging stays stable
under a low-cardinality sort key.

No MongoDB — tests/fake_mongo.py runs the query in memory.
"""

from datetime import datetime, timedelta, timezone

from shared import mongodb
from tests.fake_mongo import install_fake_db

USER_ID = "aaaaaaaaaaaaaaaaaaaaaaaa"


def _application(*, company="Acme", role="Engineer", status="applied", days_ago=0):
    return {
        "_id": mongodb.ObjectId(),
        "user_id": USER_ID,
        "company_name": company,
        "role": role,
        "status": status,
        "applied_at": datetime.now(timezone.utc) - timedelta(days=days_ago),
    }


async def _companies(**kwargs) -> list[str]:
    result = await mongodb.get_applications(user_id=USER_ID, **kwargs)
    return [doc["company_name"] for doc in result["applications"]]


async def test_defaults_to_newest_first(monkeypatch):
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(company="Old", days_ago=10),
        _application(company="New", days_ago=1),
        _application(company="Middle", days_ago=5),
    ])

    assert await _companies() == ["New", "Middle", "Old"]


async def test_sorts_by_a_whitelisted_column_in_both_directions(monkeypatch):
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(company="Cirrus"),
        _application(company="Acme"),
        _application(company="Borealis"),
    ])

    assert await _companies(sort_by="company_name", sort_dir=1) == ["Acme", "Borealis", "Cirrus"]
    assert await _companies(sort_by="company_name", sort_dir=-1) == ["Cirrus", "Borealis", "Acme"]


async def test_an_unknown_column_falls_back_instead_of_erroring(monkeypatch):
    """A stale bookmark carrying ?sort_by=nonsense should still render the
    table. This is a read; there is nothing to protect the user from."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(company="Old", days_ago=10),
        _application(company="New", days_ago=1),
    ])

    assert await _companies(sort_by="not_a_column") == ["New", "Old"]


async def test_a_field_outside_the_whitelist_is_not_reachable(monkeypatch):
    """`sort` takes a field path, so an unchecked value orders by any field in
    the document. Ordering by a field the API never returns leaks it a page at
    a time — a slow read, but a read."""
    db = install_fake_db(monkeypatch)
    # The whitelist substitutes the *field*; the caller's direction is still
    # honoured. So the scores are set to disagree with the date at the same
    # direction — ascending by score gives Newest→Oldest, ascending by date
    # gives Oldest→Newest. A fixture where the two agree proves nothing.
    db.applications.documents.extend([
        {**_application(company="Oldest", days_ago=10), "secret_score": 99},
        {**_application(company="Newest", days_ago=1), "secret_score": 1},
    ])

    ordered = await _companies(sort_by="secret_score", sort_dir=1)

    assert "secret_score" not in mongodb.SORTABLE_FIELDS
    assert ordered == ["Oldest", "Newest"], "the hidden field decided the order"


async def test_paging_is_stable_when_sorting_by_a_low_cardinality_column(monkeypatch):
    """Sorting by status leaves every "applied" row tied. Without a
    tie-breaker Mongo may order ties differently between calls, and the user
    sees one row on both pages while another never appears at all."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(company=f"Co{i}", status="applied", days_ago=i) for i in range(6)
    ])

    first = await _companies(sort_by="status", sort_dir=1, skip=0, limit=3)
    second = await _companies(sort_by="status", sort_dir=1, skip=3, limit=3)

    assert first == ["Co0", "Co1", "Co2"]
    assert second == ["Co3", "Co4", "Co5"]
    assert set(first).isdisjoint(second)


async def test_the_total_is_unaffected_by_ordering(monkeypatch):
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([_application(company=f"Co{i}") for i in range(5)])

    result = await mongodb.get_applications(user_id=USER_ID, sort_by="role", limit=2)

    assert result["total"] == 5
    assert len(result["applications"]) == 2
