"""Two-user isolation for uploaded files, driven through the real HTTP routes.

Companion to tests/test_jobs_isolation.py and tests/test_gform_isolation.py,
same shape and same reasoning — the real `get_current_user`, the real
`modules.auth.store` lookups, the real path construction in
`shared/storage.py`. Only the I/O edges move: the Motor database
(tests/fake_mongo.py), the upload root (`tmp_path`), the document parser and
the vector store.

What it pins is narrow and concrete. Before Task 1.5d every user's résumé was
written to the single path `./uploads/resume.pdf` from seven places, and the
four routes in `modules/mail/routers/ingest.py` had no authentication at all.
So:

  * Bob uploading a résumé overwrote Alice's, and the next
    `/apply/confirm` Alice ran attached *Bob's* PDF to *her* outbound email —
    to a real third-party HR address. Silent in both directions.
  * `DELETE /profile/uploads/resume` deleted everybody's résumé, from anyone,
    with no token.

`test_uploading_does_not_overwrite_another_users_file` and
`test_deleting_leaves_another_users_file_alone` are the two that matter.
`test_no_module_hardcodes_the_old_fixed_upload_filenames` is the sweep: seven
sites is enough that the interesting failure mode is "six were fixed".

No MongoDB, no network, no real files. tests/conftest.py's
`real_data_directories_stay_untouched` fixture independently asserts ./uploads
is byte-identical after every test in the suite.
"""

import asyncio
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import service
from modules.auth import store as auth_store
from modules.mail.routers import ingest as ingest_router
from shared import storage
from tests.fake_mongo import install_fake_db

STATUS_URL = "/api/shared/profile/status"
UPLOADS_URL = "/api/shared/profile/uploads"
INGEST_URL = "/api/shared/ingest"

ALICE_PDF = b"%PDF-1.4 alice resume bytes"
BOB_PDF = b"%PDF-1.4 bob resume bytes"

# Everything in the repository that could still hold a fixed upload path.
# Anchored on this file rather than the working directory, so the sweep at the
# bottom does not quietly pass by finding nothing when pytest is invoked from
# somewhere other than the backend root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SOURCE_ROOTS = (_REPO_ROOT / "modules", _REPO_ROOT / "shared")
_STORAGE_MODULE = _REPO_ROOT / "shared" / "storage.py"


@pytest.fixture
def uploads_root(tmp_path, monkeypatch):
    """Redirect the whole upload tree into tmp_path.

    `shared/storage.py` reads `UPLOADS_ROOT` at call time rather than binding
    it at import, so patching the module attribute is enough to move every
    path every route builds — which is the point of having one module build
    them all.
    """
    root = tmp_path / "uploads"
    monkeypatch.setattr(storage, "UPLOADS_ROOT", str(root))
    return root


@pytest.fixture
def db(monkeypatch):
    # modules/auth/store.py does `from shared.mongodb import get_db`, which
    # binds the function object into that module at import time — patching
    # shared.mongodb.get_db alone would leave the user lookups talking to a
    # real Motor client. Both namespaces have to be redirected.
    return install_fake_db(monkeypatch, auth_store)


@pytest.fixture
def ingested(monkeypatch):
    """Records what `POST /ingest` hands the vector store.

    Stubs out both the document parser (which would otherwise run a real PDF
    through pypdf) and `vectorstore.ingest_profile` (which would otherwise
    reach ChromaDB and the Gemini embedding API). The recorder doubles as the
    assertion that the route passes the *caller's* id down.
    """
    calls = []

    def _fake_parse(content: bytes, filename: str):
        return [{"text": content.decode("latin-1"), "metadata": {"source": filename}}]

    def _fake_ingest(chunks, *, user_id):
        calls.append({"chunks": chunks, "user_id": user_id})
        return len(chunks)

    monkeypatch.setattr(ingest_router, "_parse_uploaded_file", _fake_parse)
    monkeypatch.setattr(ingest_router.vectorstore, "ingest_profile", _fake_ingest)
    monkeypatch.setattr(
        ingest_router.vectorstore,
        "get_profile_status",
        lambda *, user_id: {"status": "empty", "chunks": 0, "sources": []},
    )
    return calls


@pytest.fixture
def client(db, uploads_root):
    return TestClient(main.app)  # no `with`: lifespan (Mongo) never runs


class User:
    """A registered user plus the Authorization header for its access token."""

    def __init__(self, user_id: str, token: str):
        self.id = user_id
        self.headers = {"Authorization": f"Bearer {token}"}


def _make_user(email: str) -> User:
    user = asyncio.run(auth_store.create_user(email, b"$2b$12$not-a-real-hash"))
    user_id = str(user["_id"])
    return User(user_id, service.create_access_token(user_id))


@pytest.fixture
def users(db):
    return _make_user("alice@example.com"), _make_user("bob@example.com")


def _upload(client, user: User, content: bytes, filename: str = "my_resume.pdf"):
    return client.post(
        INGEST_URL,
        files=[("files", (filename, content, "application/pdf"))],
        headers=user.headers,
    )


def _upload_canonical(client, user: User, content: bytes, *, file_type="resume", filename):
    return client.post(
        f"{UPLOADS_URL}/{file_type}",
        files=[("file", (filename, content, "application/pdf"))],
        headers=user.headers,
    )


# ── POST /profile/uploads/{file_type}: the canonical filing route ──
#
# `/ingest` infers a document's kind from the *client's own filename*, mapping
# a PDF to the résumé slot only when that name happens to contain "resume" or
# "cv". This route is told the kind in the path, so it does not guess — which
# is what makes the onboarding résumé step satisfiable by a file the user
# named after themselves.


def test_a_resume_named_anything_still_lands_in_the_resume_slot(client, users, ingested):
    alice, _ = users

    response = _upload_canonical(client, alice, b"%PDF cv bytes", filename="Alice_2026_final.pdf")

    assert response.status_code == 200
    assert response.json()["file_type"] == "resume"
    listed = client.get(UPLOADS_URL, headers=alice.headers).json()
    assert listed["resume"]["uploaded"] is True, (
        "a file whose name contains neither 'resume' nor 'cv' must still be filed "
        "as the résumé when the route was told that is what it is"
    )


def test_the_same_file_through_ingest_does_not_land_in_the_slot(client, users, ingested):
    """The bug this route exists for, pinned from the other side. If this ever
    starts passing by filing the résumé anyway, `/ingest` grew kind-inference
    and this route's reason to exist should be re-examined."""
    alice, _ = users

    _upload(client, alice, b"%PDF cv bytes", filename="Alice_2026_final.pdf")

    listed = client.get(UPLOADS_URL, headers=alice.headers).json()
    assert listed["resume"]["uploaded"] is False


def test_one_users_canonical_upload_is_invisible_to_another(client, users, ingested):
    alice, bob = users

    _upload_canonical(client, alice, b"%PDF alice", filename="a.pdf")

    assert client.get(UPLOADS_URL, headers=bob.headers).json()["resume"]["uploaded"] is False
    assert [call["user_id"] for call in ingested] == [alice.id]


def test_uploading_a_cover_letter_does_not_wipe_the_resume(client, users, ingested):
    """`vectorstore.ingest_profile` is a full refresh — it deletes and
    re-creates the collection. Handing it only the newly uploaded file's
    chunks would erase the résumé the letters are written from, silently."""
    alice, _ = users
    _upload_canonical(client, alice, b"%PDF resume text", filename="r.pdf")

    _upload_canonical(client, alice, b"%PDF cover text", file_type="cover_letter", filename="c.pdf")

    listed = client.get(UPLOADS_URL, headers=alice.headers).json()
    assert listed["resume"]["uploaded"] is True
    assert listed["cover_letter"]["uploaded"] is True
    last_ingest = ingested[-1]["chunks"]
    assert {chunk["text"] for chunk in last_ingest} == {"%PDF resume text", "%PDF cover text"}, (
        "the re-ingest must carry every document on disk, not just the new one"
    )


def test_a_second_upload_replaces_rather_than_accumulates(client, users, ingested):
    alice, _ = users
    _upload_canonical(client, alice, b"%PDF first", filename="first.pdf")

    _upload_canonical(client, alice, b"%PDF second", filename="second.pdf")

    assert {chunk["text"] for chunk in ingested[-1]["chunks"]} == {"%PDF second"}


def test_an_unknown_file_type_is_rejected(client, users, ingested):
    alice, _ = users

    response = _upload_canonical(client, alice, b"%PDF x", file_type="passport", filename="p.pdf")

    assert response.status_code == 400


def test_a_non_pdf_is_rejected_rather_than_stored_under_a_pdf_name(client, users, ingested):
    """Both canonical names end in .pdf and `attachment_paths` only looks for
    those, so a .docx written there would be attached to real outbound mail
    and be unopenable by the recipient."""
    alice, _ = users

    response = _upload_canonical(client, alice, b"PK docx bytes", filename="resume.docx")

    assert response.status_code == 400
    assert client.get(UPLOADS_URL, headers=alice.headers).json()["resume"]["uploaded"] is False


def test_an_empty_upload_is_rejected(client, users, ingested):
    alice, _ = users

    response = _upload_canonical(client, alice, b"", filename="empty.pdf")

    assert response.status_code == 400


def test_the_canonical_route_needs_authentication(client, users, ingested):
    response = client.post(
        f"{UPLOADS_URL}/resume", files=[("file", ("r.pdf", b"%PDF x", "application/pdf"))]
    )

    assert response.status_code == 401


# ── Where the bytes land ──


def test_an_upload_lands_in_the_callers_own_directory(client, users, ingested, uploads_root):
    alice, _ = users

    response = _upload(client, alice, ALICE_PDF)

    assert response.status_code == 200
    assert (uploads_root / alice.id / "resume.pdf").read_bytes() == ALICE_PDF
    # The pre-1.5d path, which every user shared.
    assert not (uploads_root / "resume.pdf").exists()


def test_nothing_is_ever_written_at_the_root_of_the_upload_tree(
    client, users, ingested, uploads_root
):
    """The behavioural form of "no fixed path remains": every file the
    application writes must be one directory deeper than it used to be."""
    alice, bob = users
    _upload(client, alice, ALICE_PDF, "resume.pdf")
    _upload(client, bob, BOB_PDF, "cover_letter.pdf")
    _upload(client, bob, BOB_PDF, "portfolio.pdf")

    stray = [child.name for child in uploads_root.iterdir() if child.is_file()]

    assert stray == [], f"{stray} was written to the shared upload root"
    assert {child.name for child in uploads_root.iterdir()} == {alice.id, bob.id}


def test_uploading_does_not_overwrite_another_users_file(client, users, ingested, uploads_root):
    """The destructive half of Part A. With one fixed path, Bob's upload
    replaced Alice's résumé — and Alice's next /apply/confirm attached Bob's
    CV to an email addressed to her recruiter."""
    alice, bob = users

    _upload(client, alice, ALICE_PDF)
    _upload(client, bob, BOB_PDF)

    assert (uploads_root / alice.id / "resume.pdf").read_bytes() == ALICE_PDF
    assert (uploads_root / bob.id / "resume.pdf").read_bytes() == BOB_PDF


def test_the_canonical_filing_rules_are_unchanged(client, users, ingested, uploads_root):
    """Only the directory moved. `resume.pdf` / `cover_letter.pdf` are part of
    the response contract Task 1.6 builds against, and a PDF matching neither
    rule still keeps its own name."""
    alice, _ = users

    _upload(client, alice, ALICE_PDF, "Alice_CV_2026.pdf")
    _upload(client, alice, b"cover", "my cover letter.pdf")
    _upload(client, alice, b"other", "portfolio.pdf")

    directory = uploads_root / alice.id
    assert {child.name for child in directory.iterdir()} == {
        "resume.pdf",
        "cover_letter.pdf",
        "portfolio.pdf",
    }


# Filename shapes that try to leave the caller's directory, each with the
# canonical name a filing rule forces it onto — or `None` when it matches no
# rule and therefore keeps its own name, which is the branch where the
# client's string genuinely becomes part of a path.
#
# `None` is not laziness: on that branch the landing name is
# `os.path.basename(filename)`, and **basename is platform-dependent**.
# `..\bob\planted.pdf` is a traversal on Windows and a perfectly legal
# single filename on POSIX (`posixpath.basename` leaves it whole), so
# hardcoding "planted.pdf" would make this test pass on the dev box and fail
# on Linux — where Phase 2 deploys. The expectation is derived from the same
# platform semantics `shared/storage.py` runs under; the *security* assertion
# is hardcoded, because nothing escaping the caller's directory holds
# everywhere and is the actual point.
_ESCAPE_ATTEMPTS = [
    ("../{bob}/resume.pdf", "resume.pdf"),
    ("../{bob}/planted.pdf", None),
    ("..\\{bob}\\planted.pdf", None),
    ("/etc/planted.pdf", None),
    ("....//{bob}//planted.pdf", None),
]


@pytest.mark.parametrize("escape,canonical", _ESCAPE_ATTEMPTS)
def test_an_upload_filename_cannot_escape_the_callers_directory(
    client, users, ingested, uploads_root, escape, canonical
):
    """The one place a client-supplied string becomes part of a path.

    A PDF matching neither filing rule keeps its own name, and that name comes
    straight off the multipart header — so without `os.path.basename` in
    `storage.save_upload` a caller can write `../<bob>/planted.pdf` straight
    through the directory boundary this whole task exists to draw, and (with a
    résumé-shaped name) leave a document behind that Bob's next
    /apply/confirm attaches and emails for them. The per-user directory is
    only a boundary if the filename cannot step over it.
    """
    alice, bob = users
    filename = escape.format(bob=bob.id)

    _upload(client, alice, b"planted", filename)

    # Unconditional, platform-independent, and the reason the test exists:
    # the caller's directory is the only thing that appeared.
    assert not (uploads_root / bob.id).exists(), "the upload escaped into another user's directory"
    assert [child.name for child in uploads_root.iterdir()] == [alice.id]

    # Where it landed *inside* that directory: the filing rule if one matched,
    # otherwise whatever this platform's basename() yields.
    assert (uploads_root / alice.id / (canonical or os.path.basename(filename))).read_bytes() == b"planted"


@pytest.mark.parametrize("escape,_canonical", _ESCAPE_ATTEMPTS)
def test_save_upload_always_resolves_inside_the_callers_directory(uploads_root, escape, _canonical):
    """The same property stated without any expectation to get wrong.

    The test above has to say *where* the file landed, and that answer is
    platform-dependent. This one asserts only the invariant — the resolved
    destination's parent is the caller's own directory — which is true on
    every platform, for every filename, and is what "the directory is a
    boundary" actually means. If a future filing rule is added, this keeps
    holding without being updated.
    """
    alice, bob = "6a76db085601ae5c18e7143d", "6a76db085601ae5c18e7143e"

    destination = storage.save_upload(b"planted", escape.format(bob=bob), user_id=alice)

    assert destination is not None, "the upload was not stored at all"
    expected = Path(storage.user_uploads_dir(user_id=alice)).resolve()
    assert Path(destination).resolve().parent == expected


# ── Listing and deleting ──


def test_listing_shows_only_the_callers_files(client, users, ingested, uploads_root):
    alice, bob = users
    _upload(client, alice, ALICE_PDF)

    alice_body = client.get(UPLOADS_URL, headers=alice.headers).json()
    bob_body = client.get(UPLOADS_URL, headers=bob.headers).json()

    assert alice_body["resume"] == {
        "filename": "resume.pdf",
        "size_bytes": len(ALICE_PDF),
        "uploaded": True,
    }
    assert bob_body["resume"] == {"filename": None, "size_bytes": 0, "uploaded": False}
    # Response shape is unchanged — Task 1.6 builds against it.
    assert set(alice_body) == {"resume", "cover_letter"}
    assert alice_body["cover_letter"] == {"filename": None, "size_bytes": 0, "uploaded": False}


def test_deleting_leaves_another_users_file_alone(client, users, ingested, uploads_root):
    """`DELETE /profile/uploads/resume` had no auth and one target: it wiped
    the résumé of whoever had uploaded last, for anyone who asked."""
    alice, bob = users
    _upload(client, alice, ALICE_PDF)
    _upload(client, bob, BOB_PDF)

    response = client.delete(f"{UPLOADS_URL}/resume", headers=bob.headers)

    assert response.json() == {"status": "success", "message": "resume deleted"}
    assert not (uploads_root / bob.id / "resume.pdf").exists()
    assert (uploads_root / alice.id / "resume.pdf").read_bytes() == ALICE_PDF


def test_deleting_a_file_the_caller_never_uploaded_is_a_warning_not_a_hit(
    client, users, ingested, uploads_root
):
    """The 404-not-403 principle, in this router's own response vocabulary:
    Alice's résumé existing must be indistinguishable from nobody's existing.
    Bob gets the same "nothing to delete" either way, and Alice's file
    survives."""
    alice, bob = users
    _upload(client, alice, ALICE_PDF)

    with_alices_file = client.delete(f"{UPLOADS_URL}/resume", headers=bob.headers).json()
    with_nothing = client.delete(f"{UPLOADS_URL}/cover_letter", headers=bob.headers).json()

    assert with_alices_file["status"] == "warning"
    assert with_nothing["status"] == "warning"
    assert (uploads_root / alice.id / "resume.pdf").exists()


def test_the_owner_can_still_upload_list_and_delete(client, users, ingested, uploads_root):
    """The control. Every isolation assertion above would also pass if the
    routes had simply stopped working for everyone."""
    alice, _ = users

    assert _upload(client, alice, ALICE_PDF).status_code == 200
    assert client.get(UPLOADS_URL, headers=alice.headers).json()["resume"]["uploaded"] is True
    assert client.delete(f"{UPLOADS_URL}/resume", headers=alice.headers).json()["status"] == "success"
    assert client.get(UPLOADS_URL, headers=alice.headers).json()["resume"]["uploaded"] is False


# ── The vector store gets the caller too ──


def test_ingest_passes_the_callers_id_to_the_vector_store(client, users, ingested, uploads_root):
    alice, bob = users

    _upload(client, alice, ALICE_PDF)
    _upload(client, bob, BOB_PDF)

    assert [call["user_id"] for call in ingested] == [alice.id, bob.id]


def test_profile_status_asks_for_the_callers_profile(client, users, ingested, monkeypatch):
    asked = []
    monkeypatch.setattr(
        ingest_router.vectorstore,
        "get_profile_status",
        lambda *, user_id: asked.append(user_id) or {"status": "empty", "chunks": 0, "sources": []},
    )
    alice, _ = users

    body = client.get(STATUS_URL, headers=alice.headers).json()

    assert asked == [alice.id]
    assert body == {
        "status": "empty",
        "chunks": 0,
        "sources": [],
        "message": "No profile ingested yet.",
    }


# ── Auth is actually required ──


@pytest.mark.parametrize(
    "method,url,kwargs",
    [
        ("get", STATUS_URL, {}),
        ("get", UPLOADS_URL, {}),
        ("delete", f"{UPLOADS_URL}/resume", {}),
        ("post", INGEST_URL, {}),
    ],
)
def test_the_ingest_routes_require_a_token(client, users, method, url, kwargs):
    """All four were reachable with no credentials at all before Task 1.5d —
    including the one that deletes files and the one that rewrites the
    profile."""
    anonymous = getattr(client, method)(url, **kwargs)
    garbage = getattr(client, method)(url, headers={"Authorization": "Bearer not-a-jwt"}, **kwargs)

    assert anonymous.status_code == 401, f"{method.upper()} {url} is reachable without a token"
    assert garbage.status_code == 401


def test_a_client_supplied_user_id_cannot_widen_the_scope(client, users, ingested, uploads_root):
    """`user_id` comes from the token and nowhere else. Naming Bob's in the
    query string changes nothing — and the ingest route has a body, so name it
    there too."""
    alice, bob = users
    _upload(client, bob, BOB_PDF)

    listed = client.get(f"{UPLOADS_URL}?user_id={bob.id}", headers=alice.headers).json()
    client.post(
        f"{INGEST_URL}?user_id={bob.id}",
        files=[("files", ("resume.pdf", ALICE_PDF, "application/pdf"))],
        data={"user_id": bob.id},
        headers=alice.headers,
    )

    assert listed["resume"]["uploaded"] is False
    assert ingested[-1]["user_id"] == alice.id
    assert (uploads_root / bob.id / "resume.pdf").read_bytes() == BOB_PDF


# ── shared/storage.py's own guarantee ──


@pytest.mark.parametrize(
    "user_id",
    [
        "",
        "..",
        "../6a76db085601ae5c18e7143d",
        "6a76db085601ae5c18e7143",       # 23 chars
        "6a76db085601ae5c18e7143dd",     # 25 chars
        "6A76DB085601AE5C18E7143D",      # uppercase: a different directory on Linux
        "6a76db085601ae5c18e7143d\n",    # why the match is `fullmatch`, not `match`
        "6a76db085601ae5c18e7143d/../x",
        None,
        b"6a76db085601ae5c18e7143d",
    ],
)
def test_a_malformed_user_id_never_becomes_a_path(user_id):
    """The assertion the brief asks to live here rather than be assumed from
    `get_current_user` three modules away. A `ValueError`, not a bare
    `assert`: `python -O` strips asserts, and this is the check that keeps one
    user's files out of another's directory."""
    with pytest.raises(ValueError):
        storage.user_uploads_dir(user_id=user_id)
    with pytest.raises(ValueError):
        storage.attachment_paths(user_id=user_id)
    with pytest.raises(ValueError):
        storage.save_upload(b"x", "resume.pdf", user_id=user_id)


def test_attachment_paths_resolve_per_user(uploads_root):
    """The helper `apply.py` and `reapply.py` both call — they used to hold
    byte-identical private copies of it, which is how one fixed path survived
    being fixed once."""
    alice, bob = "6a76db085601ae5c18e7143d", "6a76db085601ae5c18e7143e"
    storage.save_upload(ALICE_PDF, "resume.pdf", user_id=alice)

    assert storage.attachment_paths(user_id=alice) == {
        "resume": str(uploads_root / alice / "resume.pdf"),
        "cover_letter": None,
    }
    assert storage.attachment_paths(user_id=bob) == {"resume": None, "cover_letter": None}


def test_no_module_hardcodes_the_old_fixed_upload_filenames():
    """The sweep. Part A had seven sites and two of them were byte-identical
    copies of each other, so the realistic failure is not "the fix was wrong",
    it is "six of seven were replaced" — and the seventh keeps quietly serving
    one user's résumé with another user's application.

    Every path is built in `shared/storage.py` now, so the two canonical
    filenames must appear in exactly that one file. A new site cannot
    reintroduce a fixed path without failing here.
    """
    swept, offenders = 0, []
    for root in _SOURCE_ROOTS:
        for path in root.rglob("*.py"):
            if path == _STORAGE_MODULE:
                continue
            swept += 1
            text = path.read_text(encoding="utf-8")
            if "resume.pdf" in text or "cover_letter.pdf" in text:
                offenders.append(str(path.relative_to(_REPO_ROOT)))

    assert swept > 10, "the sweep found almost no source files — it is checking the wrong tree"
    assert offenders == [], (
        f"{offenders} still name an upload file directly. Every uploaded-file path "
        "is built in shared/storage.py, from the authenticated user's id — a literal "
        "filename anywhere else is a path that is not per-user."
    )
