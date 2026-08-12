"""`shared.mongodb.get_application_analytics` — the numbers behind the dashboard.

Scoping (does it filter on `user_id`?) is covered systematically by
tests/test_mongodb_scoping.py, which drives every data-access function through
the same harness. This file covers the things that are specific to this
function and that a scoping sweep cannot see: whether a quiet day is reported
as a zero or silently dropped, whether the funnel can go *up*, and what the
response rate divides by.

No MongoDB — tests/fake_mongo.py evaluates the aggregate pipelines in memory.
"""

from datetime import datetime, timedelta, timezone

from shared import mongodb
from tests.fake_mongo import install_fake_db

USER_ID = "aaaaaaaaaaaaaaaaaaaaaaaa"
OTHER_USER_ID = "bbbbbbbbbbbbbbbbbbbbbbbb"


def _application(*, user_id=USER_ID, status="applied", days_ago=0, company="Acme"):
    return {
        "_id": mongodb.ObjectId(),
        "user_id": user_id,
        "status": status,
        "company_name": company,
        "applied_at": datetime.now(timezone.utc) - timedelta(days=days_ago),
    }


async def test_quiet_days_are_reported_as_zero_not_dropped(monkeypatch):
    """A gap in the data must render as a flat line, not as a chart that
    closes the gap and implies activity that never happened."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(days_ago=0),
        _application(days_ago=6),
    ])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=7)

    assert len(result["series"]) == 7, "a 7-day window must yield exactly 7 points"
    assert [p["applied"] for p in result["series"]] == [1, 0, 0, 0, 0, 0, 1]
    dates = [p["date"] for p in result["series"]]
    assert dates == sorted(dates), "the series must be chronological"


async def test_all_time_returns_only_days_that_have_data(monkeypatch):
    """`days=0` drops the window filter, so there is no start date to
    zero-fill from — an unbounded zero-fill would run to the epoch."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([_application(days_ago=0), _application(days_ago=400)])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=0)

    assert len(result["series"]) == 2
    assert result["total"] == 2


async def test_the_window_excludes_older_applications(monkeypatch):
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(days_ago=1),
        _application(days_ago=60),
    ])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=7)

    assert result["total"] == 1
    assert sum(p["applied"] for p in result["series"]) == 1


async def test_another_users_rows_are_invisible(monkeypatch):
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(),
        _application(user_id=OTHER_USER_ID),
        _application(user_id=OTHER_USER_ID, status="offer"),
    ])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=30)

    assert result["total"] == 1
    assert result["by_status"] == {"applied": 1}
    assert [c["company"] for c in result["top_companies"]] == ["Acme"]


async def test_the_funnel_never_widens_as_it_deepens(monkeypatch):
    """An offer implies an interview happened, even for a row that was never
    observed sitting at `interview`. Counting only the literal current status
    would draw a funnel where a later stage is wider than an earlier one."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(status="applied"),
        _application(status="ghosted"),
        _application(status="rejected"),
        _application(status="interview"),
        _application(status="offer"),
    ])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=30)
    counts = [stage["count"] for stage in result["funnel"]]

    assert [s["stage"] for s in result["funnel"]] == ["applied", "interview", "offer"]
    assert counts == [5, 2, 1]
    assert counts == sorted(counts, reverse=True), "a funnel stage cannot exceed the one above it"


async def test_a_rejection_counts_as_a_response(monkeypatch):
    """Silence and a "no" are different outcomes. Folding a rejection into
    "no reply" would make the response rate measure something nobody asked
    about."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(status="rejected"),
        _application(status="ghosted"),
    ])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=30)

    assert result["responded"] == 1
    assert result["response_rate"] == 0.5


async def test_failed_sends_are_outside_the_response_rate(monkeypatch):
    """An email that never left cannot be ignored by a recruiter. Counting it
    as an unanswered application would punish the user for their own outage."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(status="offer"),
        _application(status="failed"),
    ])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=30)

    assert result["total"] == 1, "a failed send is not an application that reached anyone"
    assert result["response_rate"] == 1.0
    assert result["by_status"]["failed"] == 1, "it is still reported, just not in the rate"


async def test_no_applications_is_a_zero_rate_not_a_crash(monkeypatch):
    install_fake_db(monkeypatch)

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=30)

    assert result["total"] == 0
    assert result["response_rate"] == 0.0
    assert result["top_companies"] == []
    assert len(result["series"]) == 30


async def test_top_companies_is_ranked_and_capped(monkeypatch):
    db = install_fake_db(monkeypatch)
    for index in range(10):
        # Company i gets i+1 applications, so the ranking is unambiguous.
        for _ in range(index + 1):
            db.applications.documents.append(_application(company=f"Company {index}"))

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=30)

    assert len(result["top_companies"]) == 8, "capped at 8"
    assert result["top_companies"][0] == {"company": "Company 9", "count": 10}
    counts = [c["count"] for c in result["top_companies"]]
    assert counts == sorted(counts, reverse=True)


async def test_form_sessions_are_counted_over_the_same_window(monkeypatch):
    db = install_fake_db(monkeypatch)
    now = datetime.now(timezone.utc)
    db.form_sessions.documents.extend([
        {"_id": "p1", "user_id": USER_ID, "created_at": now},
        {"_id": "p2", "user_id": USER_ID, "created_at": now - timedelta(days=60)},
        {"_id": "p3", "user_id": OTHER_USER_ID, "created_at": now},
    ])

    week = await mongodb.get_application_analytics(user_id=USER_ID, days=7)
    quarter = await mongodb.get_application_analytics(user_id=USER_ID, days=90)

    assert week["forms"] == 1
    assert quarter["forms"] == 2, "the older session is inside the wider window"


async def test_the_series_counts_the_same_applications_as_the_total(monkeypatch):
    """The KPI tile prints `total` and the chart beside it plots `series`.

    A failed send is a row in the collection but not an application that went
    out, so counting it in one and not the other gives a dashboard whose own
    two numbers disagree — the reader adds up the chart, gets a different
    figure from the tile six inches away, and stops trusting both.
    """
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(status="applied", days_ago=1),
        _application(status="interview", days_ago=2),
        _application(status="rejected", days_ago=3),
        _application(status="ghosted", days_ago=4),
        _application(status="failed", days_ago=5),
        _application(status="failed", days_ago=6),
    ])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=30)

    assert sum(point["applied"] for point in result["series"]) == result["total"]
    assert result["total"] == 4, "the two failed sends must not be counted as applications"


async def test_a_failed_send_is_still_visible_under_its_own_status(monkeypatch):
    """Excluding failures from the application count must not hide them —
    a broken SMTP key is something the user needs to see, just not as an
    application that a recruiter ignored."""
    db = install_fake_db(monkeypatch)
    db.applications.documents.extend([
        _application(status="applied", days_ago=1),
        _application(status="failed", days_ago=2),
    ])

    result = await mongodb.get_application_analytics(user_id=USER_ID, days=30)

    assert result["by_status"]["failed"] == 1
