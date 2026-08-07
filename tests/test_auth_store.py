"""Unit tests for the pure helper(s) in modules.auth.store that don't need
a database — just plain dicts in, plain dicts out.

_reattach_utc() specifically: it must fix up *any* naive datetime field on
the document, not just "created_at" by name. A later task adding a second
datetime field (updated_at, last_login_at, ...) should get the same
tz-aware guarantee for free, not silently regress with no test catching
it.
"""

from datetime import datetime, timezone

from modules.auth.store import _reattach_utc


def test_reattach_utc_fixes_naive_created_at():
    naive = datetime(2026, 1, 1, 12, 0, 0)
    assert naive.tzinfo is None

    doc = _reattach_utc({"created_at": naive})

    assert doc["created_at"].tzinfo is not None
    assert doc["created_at"].utcoffset().total_seconds() == 0


def test_reattach_utc_fixes_any_naive_datetime_field_not_just_created_at():
    """The whole point of iterating fields instead of hardcoding
    "created_at": a second (hypothetical, future) datetime field must get
    the same treatment with zero changes to this function."""
    naive_created = datetime(2026, 1, 1, 12, 0, 0)
    naive_updated = datetime(2026, 2, 2, 8, 30, 0)

    doc = _reattach_utc({
        "created_at": naive_created,
        "updated_at": naive_updated,
        "email": "user@example.com",
    })

    assert doc["created_at"].tzinfo is not None
    assert doc["updated_at"].tzinfo is not None
    assert doc["email"] == "user@example.com"  # non-datetime fields untouched


def test_reattach_utc_leaves_already_aware_datetimes_alone():
    aware = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    doc = _reattach_utc({"created_at": aware})
    assert doc["created_at"] is aware  # untouched, not replaced


def test_reattach_utc_handles_none_document():
    assert _reattach_utc(None) is None


def test_reattach_utc_handles_document_with_no_datetime_fields():
    doc = _reattach_utc({"email": "user@example.com", "settings": {"llm_provider": "gemini"}})
    assert doc == {"email": "user@example.com", "settings": {"llm_provider": "gemini"}}
