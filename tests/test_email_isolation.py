"""Per-user Resend keys on the send path (Task 1.5e).

The bug this file is the regression net for: `email_service.py` used to do
`resend.api_key = settings.resend_api_key` — one process-global credential
for every user of a multi-tenant server. The `resend` SDK offers no
alternative; `resend/request.py` reads that global when it builds the
Authorization header, at send time. So the SDK is gone and this module's
`send_email` takes the key as its first parameter and puts it into one
request's headers.

`test_two_concurrent_sends_never_cross_their_api_keys` and
`test_two_users_confirming_concurrently_each_send_on_their_own_key` are the
load-bearing ones — the first at the service boundary, the second driving
both users through the real `/apply/confirm` handler. Both are written so a
regression to *any* shared "current key" location fails them: the fake
transport below yields control inside `__aenter__`, before the request is
built, which is precisely the window in which a global would be overwritten
by the other in-flight send. See the report for the deliberate-break run.

Nothing here touches the network or sends email: `httpx.AsyncClient` is
replaced wholesale with `FakeResend`'s session object, using the
module-attribute monkeypatch technique tests/test_keys_router.py
establishes (patch the attribute on the *module object* the code under test
looks the name up on, at call time). No MongoDB either — tests/fake_mongo.py
stands in for it — and no real .env: `platform_settings` below pins the
platform sender configuration for every test in this file, so a developer's
own SENDER_EMAIL cannot decide whether these pass.
"""

import ast
import asyncio
import base64
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import keys_service, service as auth_service, store as auth_store
from modules.mail.models.schemas import ApprovedDraft, ConfirmRequest, CoverEmail
from modules.mail.routers import apply as apply_router
from modules.mail.services import email_service
from shared import crypto, mongodb, storage, vectorstore
from tests.fake_mongo import install_fake_db

CONFIRM_URL = "/api/mail/apply/confirm"
REAPPLY_CONFIRM_URL = "/api/mail/reapply/confirm"

KEY_A = "resend-test-key-a-not-a-real-credential"
KEY_B = "resend-test-key-b-not-a-real-credential"

PLATFORM_EMAIL = "apply@platform.example"
PLATFORM_NAME = "JobberAI"


# ── The fake transport ──


class _RecordedRequest:
    """One captured outbound Resend call."""

    def __init__(self, url: str, headers: dict, payload: dict):
        self.url = url
        self.headers = headers
        self.payload = payload

    @property
    def api_key(self) -> str:
        """The key this particular request actually authenticated with —
        the single value every isolation assertion in this file turns on."""
        authorization = self.headers.get("Authorization", "")
        prefix = "Bearer "
        return authorization[len(prefix):] if authorization.startswith(prefix) else authorization


class FakeResend:
    """Stand-in for `httpx.AsyncClient`, implementing only what
    email_service uses: the async context manager and `.post()`.

    Two details are deliberate rather than incidental:

    * `__aenter__` awaits. That gives gathered sends a real interleaving
      point *before* the request headers are built, which is the window a
      module-global key would be clobbered in. Without it, each send would
      run start to finish and a global-key implementation would pass.
    * every request is recorded with its headers, so isolation is asserted
      on what went out on the wire, not on timing.
    """

    def __init__(self):
        self.requests: list[_RecordedRequest] = []
        self.events: list[str] = []
        self.timeouts: list = []
        self._responder = self._default_responder
        self._raises = None

    @staticmethod
    def _default_responder(request: _RecordedRequest) -> httpx.Response:
        # The id echoes the key the request was made with, so a caller can
        # assert its *own* response came back from its *own* credential.
        return httpx.Response(200, json={"id": f"resend-id-for-{request.api_key}"})

    def install(self, monkeypatch):
        monkeypatch.setattr(httpx, "AsyncClient", self._session_factory)
        return self

    def respond_with(self, response: httpx.Response):
        self._responder = lambda _request: response

    def fail_with(self, exc: Exception):
        self._raises = exc

    def _session_factory(self, *_args, **kwargs):
        self.timeouts.append(kwargs.get("timeout"))
        return _FakeSession(self)


class _FakeSession:
    def __init__(self, recorder: FakeResend):
        self._recorder = recorder

    async def __aenter__(self):
        self._recorder.events.append("open")
        await asyncio.sleep(0.01)  # a real yield — see FakeResend's docstring
        return self

    async def __aexit__(self, *_exc_info):
        return False

    async def post(self, url, headers=None, json=None):
        if self._recorder._raises is not None:
            raise self._recorder._raises
        request = _RecordedRequest(url, headers or {}, json or {})
        self._recorder.events.append("post")
        self._recorder.requests.append(request)
        await asyncio.sleep(0.01)
        return self._recorder._responder(request)


class _PlatformSettings:
    """Stands in for MailerSettings so these tests never read the
    developer's .env — the platform sender is what selects sender mode (b),
    and it must be the test that decides it, not the machine."""

    def __init__(self, email: str = "", name: str = ""):
        self.platform_sender_email = email
        self.platform_sender_name = name


@pytest.fixture
def resend(monkeypatch) -> FakeResend:
    return FakeResend().install(monkeypatch)


@pytest.fixture(autouse=True)
def platform_settings(monkeypatch):
    """Default platform configuration for every test here: a shared sender
    address is available, so mode (b) works. Tests that need mode (b)
    unavailable re-patch with an empty address."""
    monkeypatch.setattr(
        email_service,
        "get_settings",
        lambda: _PlatformSettings(PLATFORM_EMAIL, PLATFORM_NAME),
    )


def _user(
    *,
    user_id="507f1f77bcf86cd799439011",
    email="user@example.com",
    resend_key=None,
    sender_email=None,
    reply_to_email=None,
) -> dict:
    return {
        "_id": user_id,
        "email": email,
        "settings": {
            "gemini_api_key": None,
            "resend_api_key": crypto.encrypt(resend_key) if resend_key else None,
            "sender_email": sender_email,
            "reply_to_email": reply_to_email,
            "llm_provider": "gemini",
        },
    }


async def _send(api_key=KEY_A, **overrides):
    kwargs = {
        "to": "hr@company.example",
        "subject": "Application",
        "body": "Hello",
        "sender_email": PLATFORM_EMAIL,
    }
    kwargs.update(overrides)
    return await email_service.send_email(api_key, **kwargs)


# ── The key is a parameter of this one request, and nothing else ──


async def test_the_supplied_key_is_the_one_in_the_authorization_header(resend):
    await _send(KEY_A)

    assert len(resend.requests) == 1
    request = resend.requests[0]
    assert request.url == "https://api.resend.com/emails"
    assert request.headers["Authorization"] == f"Bearer {KEY_A}"
    assert request.api_key == KEY_A


async def test_sequential_sends_with_different_keys_each_use_their_own(resend):
    await _send(KEY_A)
    await _send(KEY_B)

    assert [r.api_key for r in resend.requests] == [KEY_A, KEY_B]


async def test_two_concurrent_sends_never_cross_their_api_keys(resend):
    """The load-bearing test for this whole task.

    Two users' sends are in flight at the same time, each with its own key.
    Every request that leaves must carry the key belonging to the send that
    made it. With `resend.api_key` (or any other single shared location) the
    second send overwrites the first's credential during the await inside
    `__aenter__`, and the first user's email goes out authenticated as the
    second user.
    """
    result_a, result_b = await asyncio.gather(
        _send(KEY_A, to="a-recruiter@company.example"),
        _send(KEY_B, to="b-recruiter@company.example"),
    )

    # The two sends genuinely overlapped: both sessions opened before either
    # request was built. If this ever reads open/post/open/post the test has
    # stopped exercising concurrency and its result means nothing.
    assert resend.events == ["open", "open", "post", "post"]

    by_recipient = {r.payload["to"][0]: r.api_key for r in resend.requests}
    assert by_recipient == {
        "a-recruiter@company.example": KEY_A,
        "b-recruiter@company.example": KEY_B,
    }

    # And each caller got back the response generated from its own key.
    assert result_a == {"id": f"resend-id-for-{KEY_A}"}
    assert result_b == {"id": f"resend-id-for-{KEY_B}"}


async def test_the_key_is_never_left_behind_on_the_service_module(resend):
    """Belt-and-braces against the shape of the old bug reappearing: after a
    send, no attribute anywhere on the service module holds the key."""
    await _send(KEY_A)

    leaked = [
        name
        for name in dir(email_service)
        if isinstance(getattr(email_service, name), str) and KEY_A in getattr(email_service, name)
    ]
    assert leaked == []


# ── The request Resend actually receives ──


async def test_the_payload_carries_sender_reply_to_subject_and_body(resend):
    await _send(
        KEY_A,
        to="hr@company.example",
        subject="Backend Engineer application",
        body="Dear hiring team,",
        sender_email="me@mydomain.example",
        sender_name="Alex Doe",
        reply_to_email="replies@mydomain.example",
    )

    payload = resend.requests[0].payload
    assert payload["from"] == "Alex Doe <me@mydomain.example>"
    assert payload["to"] == ["hr@company.example"]
    assert payload["subject"] == "Backend Engineer application"
    assert payload["text"] == "Dear hiring team,"
    assert payload["reply_to"] == "replies@mydomain.example"


async def test_a_sender_without_a_display_name_is_a_bare_address(resend):
    """The hardcoded `Aryan Seth <...>` that used to be in this payload is
    gone; with no name supplied the address stands alone rather than
    acquiring somebody else's."""
    await _send(KEY_A, sender_email="me@mydomain.example", sender_name=None)

    assert resend.requests[0].payload["from"] == "me@mydomain.example"


async def test_reply_to_is_omitted_entirely_when_there_is_none(resend):
    await _send(KEY_A, reply_to_email=None)

    assert "reply_to" not in resend.requests[0].payload


async def test_several_recipients_split_on_commas_and_semicolons(resend):
    await _send(KEY_A, to="one@a.example, two@b.example; three@c.example")

    assert resend.requests[0].payload["to"] == [
        "one@a.example",
        "two@b.example",
        "three@c.example",
    ]


async def test_a_send_with_no_usable_recipient_never_reaches_the_provider(resend):
    with pytest.raises(email_service.EmailSendError):
        await _send(KEY_A, to="  ,  ; ")

    assert resend.requests == []


async def test_the_client_is_built_with_a_timeout(resend):
    await _send(KEY_A)

    assert resend.timeouts and all(t for t in resend.timeouts)


# ── Attachments: base64 on the wire, with their own filenames ──


@pytest.fixture
def attachments(tmp_path) -> dict:
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 resume bytes\x00\x01\x02")
    cover = tmp_path / "cover_letter.pdf"
    cover.write_bytes(b"%PDF-1.4 cover letter bytes")
    return {"resume": resume, "cover_letter": cover}


async def test_attachments_are_base64_encoded_with_their_own_filenames(resend, attachments):
    """Phase 0 deferred this: the SDK documented `list(f.read())`, so base64
    would have been wrong *there*. Calling the REST API, base64 is the wire
    format — and, unlike the SDK idiom, checkable."""
    await _send(
        KEY_A,
        attachment_paths=[str(attachments["resume"]), str(attachments["cover_letter"])],
    )

    sent = resend.requests[0].payload["attachments"]
    assert [a["filename"] for a in sent] == ["resume.pdf", "cover_letter.pdf"]
    assert base64.b64decode(sent[0]["content"]) == attachments["resume"].read_bytes()
    assert base64.b64decode(sent[1]["content"]) == attachments["cover_letter"].read_bytes()
    # Not the SDK's byte-array idiom, which would serialize as a JSON list.
    assert isinstance(sent[0]["content"], str)


async def test_a_filename_is_the_basename_not_the_users_directory_path(resend, tmp_path):
    """`storage.attachment_paths` hands back paths under `uploads/<user_id>/`
    (Task 1.5d). The user id must not ride along into the recipient's inbox
    as part of the attachment name."""
    nested = tmp_path / "507f1f77bcf86cd799439011"
    nested.mkdir()
    resume = nested / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")

    await _send(KEY_A, attachment_paths=[str(resume)])

    assert resend.requests[0].payload["attachments"][0]["filename"] == "resume.pdf"


async def test_a_missing_attachment_path_is_skipped_rather_than_losing_the_email(
    resend, attachments, tmp_path
):
    await _send(
        KEY_A,
        attachment_paths=[str(tmp_path / "never-uploaded.pdf"), str(attachments["resume"])],
    )

    sent = resend.requests[0].payload["attachments"]
    assert [a["filename"] for a in sent] == ["resume.pdf"]


async def test_no_attachments_key_at_all_when_there_is_nothing_to_attach(resend):
    await _send(KEY_A, attachment_paths=None)

    assert "attachments" not in resend.requests[0].payload


# ── Provider errors: reported usefully, never carrying the key ──


async def test_a_401_says_the_key_was_rejected_and_redacts_an_echoed_key(resend):
    resend.respond_with(
        httpx.Response(401, json={"message": f"API key is invalid: {KEY_A}"})
    )

    with pytest.raises(email_service.EmailSendError) as exc_info:
        await _send(KEY_A)

    message = str(exc_info.value)
    assert "rejected your API key" in message
    assert KEY_A not in message
    assert "[REDACTED]" in message


async def test_a_422_is_reported_as_a_refused_email_not_as_a_bad_key(resend):
    """A malformed recipient must not send the user off to re-enter a
    perfectly good credential."""
    resend.respond_with(httpx.Response(422, json={"message": "Invalid `to` field"}))

    with pytest.raises(email_service.EmailSendError) as exc_info:
        await _send(KEY_A)

    message = str(exc_info.value)
    assert "rejected your API key" not in message
    assert "Invalid `to` field" in message


async def test_a_403_is_an_unverified_domain_not_a_rejected_key(resend):
    """The same argument as the 422 above, applied to the status that gets it
    wrong most often in practice.

    `keys_service` treats 403 as an invalid key, and on `GET /domains` it is.
    On `POST /emails` it is overwhelmingly "the domain is not verified" — and
    because Resend verifies domains *per account*, that is this app's single
    most likely send failure: every user of a shared platform sender has to
    verify that domain in their own Resend account. Telling them their API
    key was rejected sends them to replace a working credential and does not
    mention the actual problem.
    """
    resend.respond_with(httpx.Response(403, json={"message": (
        "The apply.platform.example domain is not verified. Please add and "
        "verify your domain on https://resend.com/domains"
    )}))

    with pytest.raises(email_service.EmailSendError) as exc_info:
        await _send(KEY_A)

    message = str(exc_info.value)
    # Not "your key is bad" — nothing here should send someone to Settings
    # to re-enter a credential that is working fine.
    assert "rejected your API key" not in message
    assert "API key" not in message
    # And it says what is actually wrong, in Resend's own words.
    assert "domain is not verified" in message
    assert "403" in message


async def test_a_401_is_still_the_one_status_that_means_a_bad_key(resend):
    """The companion to the 403 test: narrowing the set must not have
    swallowed the case it exists for."""
    resend.respond_with(httpx.Response(401, json={"message": "Invalid API key"}))

    with pytest.raises(email_service.EmailSendError) as exc_info:
        await _send(KEY_A)

    assert "rejected your API key" in str(exc_info.value)


async def test_a_huge_provider_error_page_is_truncated_before_it_can_be_returned(resend):
    resend.respond_with(httpx.Response(502, text="<html>" + ("Bad Gateway. " * 500) + "</html>"))

    with pytest.raises(email_service.EmailSendError) as exc_info:
        await _send(KEY_A)

    assert len(str(exc_info.value)) < 400


async def test_a_transport_failure_is_an_email_send_error_with_the_key_redacted(resend):
    resend.fail_with(httpx.ConnectTimeout(f"timed out (key {KEY_A})"))

    with pytest.raises(email_service.EmailSendError) as exc_info:
        await _send(KEY_A)

    assert KEY_A not in str(exc_info.value)


async def test_a_key_with_a_trailing_newline_is_stripped_rather_than_leaked(resend):
    """Found while auditing this task, and not hypothetical.

    An un-stripped key makes httpx refuse to build the header and raise
    `LocalProtocolError`, whose message quotes the header bytes *escaped*
    (`b'Bearer re_...\\n'`). A literal redaction of the un-stripped value
    does not match that, so the key body reached `SendResult.error` and from
    there the HTTP response. Stripping the key on the way in — the same thing
    PUT /me/keys does at the schema boundary — closes both halves: the send
    works, and any error text that does occur redacts cleanly.
    """
    result = await _send(KEY_A + "\n")

    assert resend.requests[0].api_key == KEY_A
    assert result == {"id": f"resend-id-for-{KEY_A}"}


async def test_an_un_stripped_key_still_redacts_out_of_a_transport_error(resend):
    resend.fail_with(httpx.ConnectTimeout(f"connect failed for {KEY_A}"))

    with pytest.raises(email_service.EmailSendError) as exc_info:
        await _send(KEY_A + "\n")

    assert KEY_A not in str(exc_info.value)


async def test_a_transport_error_is_truncated_as_well_as_redacted(resend):
    """Every other path into `SendResult.error` is length-capped by
    `provider_message`; this one used to redact and then hand back an
    unbounded `httpx.HTTPError` string."""
    resend.fail_with(httpx.ConnectError("connection reset. " * 500))

    with pytest.raises(email_service.EmailSendError) as exc_info:
        await _send(KEY_A)

    assert len(str(exc_info.value)) < 400
    assert "[truncated]" in str(exc_info.value)


async def test_an_empty_key_is_refused_before_any_request(resend):
    with pytest.raises(email_service.EmailSendError):
        await _send("   ")

    assert resend.requests == []


async def test_a_success_with_no_json_body_is_not_an_error(resend):
    resend.respond_with(httpx.Response(200, text=""))

    assert await _send(KEY_A) == {}


# ── The two-mode sender rule ──


def test_mode_a_a_user_with_their_own_sender_email_sends_as_themselves():
    identity = email_service.resolve_sender(
        _user(sender_email="me@mydomain.example", reply_to_email="replies@mydomain.example")
    )

    assert identity.mode == email_service.OWN_DOMAIN
    assert identity.from_email == "me@mydomain.example"
    assert identity.reply_to == "replies@mydomain.example"


def test_mode_a_omits_reply_to_when_the_user_set_none():
    """Nothing to add: Resend routes replies to `from`, which is already the
    user's own address in this mode."""
    identity = email_service.resolve_sender(_user(sender_email="me@mydomain.example"))

    assert identity.mode == email_service.OWN_DOMAIN
    assert identity.reply_to is None


def test_mode_b_a_user_who_configured_nothing_still_gets_replyable_email():
    """The first-run state, and the majority case: no verified domain, no
    settings touched. The platform sends, and replies come back to the
    address the user registered with."""
    identity = email_service.resolve_sender(_user(email="alice@gmail.example"))

    assert identity.mode == email_service.PLATFORM
    assert identity.from_email == PLATFORM_EMAIL
    assert identity.from_name == PLATFORM_NAME
    assert identity.reply_to == "alice@gmail.example"


def test_mode_b_prefers_an_explicit_reply_to_over_the_account_email():
    identity = email_service.resolve_sender(
        _user(email="alice@gmail.example", reply_to_email="alice.work@other.example")
    )

    assert identity.mode == email_service.PLATFORM
    assert identity.reply_to == "alice.work@other.example"


def test_a_blank_sender_email_is_not_a_configured_one():
    """A whitespace-only value saved into settings must not select mode (a)
    and produce `from: " "`."""
    identity = email_service.resolve_sender(_user(sender_email="   "))

    assert identity.mode == email_service.PLATFORM


def test_with_no_user_sender_and_no_platform_sender_the_send_is_refused(monkeypatch):
    monkeypatch.setattr(email_service, "get_settings", lambda: _PlatformSettings(""))

    with pytest.raises(email_service.SenderNotConfigured) as exc_info:
        email_service.resolve_sender(_user())

    # Exported, not an inline literal: this and KEY_NOT_CONFIGURED_DETAIL are
    # both 400s, so the status code alone cannot tell a UI whether to say
    # "add a key" or "choose a sender address". Comparing against the
    # constants can — which only works if the text is reachable from outside.
    assert str(exc_info.value) == email_service.SENDER_NOT_CONFIGURED_DETAIL


def test_the_three_configuration_details_are_distinguishable_from_each_other():
    """What Task 1.6 branches on. The two 400s in particular must never
    collapse into the same string."""
    details = [
        email_service.KEY_NOT_CONFIGURED_DETAIL,
        email_service.KEY_UNREADABLE_DETAIL,
        email_service.SENDER_NOT_CONFIGURED_DETAIL,
    ]

    assert len(set(details)) == 3
    assert all(detail.strip() for detail in details)


async def test_both_modes_produce_the_from_header_they_promise(resend):
    """The rule, end to end through `send_email`, for both modes."""
    own = email_service.resolve_sender(_user(sender_email="me@mydomain.example"))
    platform = email_service.resolve_sender(_user(email="alice@gmail.example"))

    for identity in (own, platform):
        await _send(
            KEY_A,
            sender_email=identity.from_email,
            sender_name=identity.from_name,
            reply_to_email=identity.reply_to,
        )

    own_payload, platform_payload = (r.payload for r in resend.requests)
    assert own_payload["from"] == "me@mydomain.example"
    assert "reply_to" not in own_payload
    assert platform_payload["from"] == f"{PLATFORM_NAME} <{PLATFORM_EMAIL}>"
    assert platform_payload["reply_to"] == "alice@gmail.example"


# ── Sourcing the key from the authenticated user ──


def test_resolve_send_credentials_returns_the_callers_own_decrypted_key():
    api_key, identity = email_service.resolve_send_credentials(_user(resend_key=KEY_A))

    assert api_key == KEY_A
    assert identity.mode == email_service.PLATFORM


def test_resolve_send_credentials_raises_not_configured_for_a_first_run_user():
    with pytest.raises(keys_service.KeyNotConfigured):
        email_service.resolve_send_credentials(_user(resend_key=None))


def test_resolve_send_credentials_raises_undecryptable_for_an_unreadable_key():
    user = _user()
    user["settings"]["resend_api_key"] = "not-a-fernet-token"

    with pytest.raises(keys_service.KeyUndecryptable):
        email_service.resolve_send_credentials(user)


# ── Through the real routes ──


@pytest.fixture
def db(monkeypatch):
    # modules/auth/store.py binds `get_db` by value at import time, so both
    # namespaces have to be redirected — see install_fake_db's docstring.
    return install_fake_db(monkeypatch, auth_store)


@pytest.fixture
def client(db, bypass_onboarding_gate):
    # `bypass_onboarding_gate` (tests/conftest.py): every route driven from
    # this file sits behind the onboarding gate, and this file is about what
    # happens past it. The gate's own behaviour is tests/test_onboarding.py.
    return TestClient(main.app)  # no `with`: lifespan (Mongo) never runs


@pytest.fixture(autouse=True)
def no_side_effect_logging(monkeypatch):
    """`/apply/confirm` logs each sent email to ChromaDB after the send. Not
    what this file is about, and it would reach a real vector store."""
    monkeypatch.setattr(vectorstore, "log_application", lambda *a, **k: None)


class Sender:
    """A registered user, their access token, and a batch of theirs that is
    ready to confirm."""

    def __init__(self, email: str, *, resend_key=None, sender_email=None):
        user = asyncio.run(auth_store.create_user(email, b"$2b$12$not-a-real-hash"))
        self.id = str(user["_id"])
        self.email = email
        updates = {}
        if resend_key:
            updates["resend_api_key"] = crypto.encrypt(resend_key)
        if sender_email:
            updates["sender_email"] = sender_email
        if updates:
            asyncio.run(auth_store.update_user_settings(self.id, updates))
        self.headers = {"Authorization": f"Bearer {auth_service.create_access_token(self.id)}"}
        self.batch_id = f"batch-{self.id}"
        self.draft_id = f"draft-{self.id}"
        asyncio.run(
            mongodb.save_batch(
                self.batch_id,
                # Carries both id fields so the one batch can be pointed at
                # either confirm route: /apply/confirm keys its lookup on
                # `draft_id`, /reapply/confirm on `original_app_id`.
                [{
                    "draft_id": self.draft_id,
                    "original_app_id": self.draft_id,
                    "job_info": {"company_name": "Acme", "role": "Engineer",
                                 "hr_email": f"hr-for-{email}"},
                }],
                user_id=self.id,
            )
        )

    def confirm_body(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "approved_drafts": [{
                "draft_id": self.draft_id,
                "cover_email": {"subject": "Application", "body": "Hello"},
                "attach_resume": False,
                "attach_cover_letter": False,
            }],
        }

    def confirm_request(self) -> ConfirmRequest:
        return ConfirmRequest(
            batch_id=self.batch_id,
            approved_drafts=[ApprovedDraft(
                draft_id=self.draft_id,
                cover_email=CoverEmail(subject="Application", body="Hello"),
                attach_resume=False,
                attach_cover_letter=False,
            )],
        )

    def document(self) -> dict:
        return asyncio.run(auth_store.get_user_by_id(self.id))


def test_confirm_sends_on_the_callers_own_key_end_to_end(client, db, resend):
    alice = Sender("alice@example.com", resend_key=KEY_A)

    response = client.post(CONFIRM_URL, json=alice.confirm_body(), headers=alice.headers)

    assert response.status_code == 200, response.text
    assert response.json()["results"][0]["status"] == "sent"
    assert [r.api_key for r in resend.requests] == [KEY_A]
    assert resend.requests[0].payload["to"] == ["hr-for-alice@example.com"]
    # The key never comes back out in the response body.
    assert KEY_A not in response.text


def test_confirm_without_a_resend_key_is_an_actionable_400_and_sends_nothing(client, db, resend):
    """The common first-run state. Not a 500, and not silently reported as a
    per-draft send failure either — the whole request stops with a message
    naming the fix, before anything leaves the building."""
    alice = Sender("alice@example.com")

    response = client.post(CONFIRM_URL, json=alice.confirm_body(), headers=alice.headers)

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == email_service.KEY_NOT_CONFIGURED_DETAIL
    assert "Settings" in response.json()["detail"]
    assert resend.requests == []


def test_confirm_with_an_unreadable_stored_key_is_409_not_400_and_not_500(client, db, resend):
    """Distinct from the first-run 400: something *is* stored, so the fix is
    "re-enter it", not "add one"."""
    alice = Sender("alice@example.com")
    asyncio.run(auth_store.update_user_settings(alice.id, {"resend_api_key": "not-a-fernet-token"}))

    response = client.post(CONFIRM_URL, json=alice.confirm_body(), headers=alice.headers)

    assert response.status_code == 409, response.text
    assert response.json()["detail"] == email_service.KEY_UNREADABLE_DETAIL
    assert resend.requests == []


def test_reapply_confirm_without_a_resend_key_is_the_same_400(client, db, resend):
    """Both send routers were threaded, not just the one."""
    alice = Sender("alice@example.com")
    body = {
        "batch_id": alice.batch_id,
        "approved_drafts": [{
            "original_app_id": "app-1",
            "cover_email": {"subject": "Application", "body": "Hello"},
            "hr_email": "hr@company.example",
            "attach_resume": False,
            "attach_cover_letter": False,
        }],
    }

    response = client.post(REAPPLY_CONFIRM_URL, json=body, headers=alice.headers)

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == email_service.KEY_NOT_CONFIGURED_DETAIL
    assert resend.requests == []


def test_a_rejected_key_stays_a_per_draft_failure_distinct_from_the_first_run_400(
    client, db, resend
):
    """The distinction the brief asks for, asserted directly: "you never
    configured a key" is a 400 for the request; "Resend says your key is
    wrong" is a 200 whose draft result failed. A UI can tell them apart
    without parsing prose."""
    alice = Sender("alice@example.com", resend_key=KEY_A)
    resend.respond_with(httpx.Response(401, json={"message": f"Invalid key {KEY_A}"}))

    response = client.post(CONFIRM_URL, json=alice.confirm_body(), headers=alice.headers)

    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert result["status"] == "failed"
    assert "rejected your API key" in result["error"]
    assert KEY_A not in response.text


def test_confirming_an_empty_approval_list_needs_no_key_at_all(client, db, resend):
    """A no-op confirm must not start demanding a credential. This is also
    the pre-1.5e contract test_jobs_isolation.py's ownership tests rely on:
    the owner of a batch gets a 200 for an empty approval list."""
    alice = Sender("alice@example.com")

    response = client.post(
        CONFIRM_URL,
        json={"batch_id": alice.batch_id, "approved_drafts": []},
        headers=alice.headers,
    )

    assert response.status_code == 200, response.text
    assert response.json()["results"] == []
    assert resend.requests == []


def test_the_batch_ownership_404_still_wins_over_the_missing_key_400(client, db, resend):
    """Credential resolution happens after the ownership check, so a user
    poking at somebody else's batch id learns nothing about it."""
    alice = Sender("alice@example.com")
    bob = Sender("bob@example.com", resend_key=KEY_B)

    body = alice.confirm_body()
    body["batch_id"] = bob.batch_id
    response = client.post(CONFIRM_URL, json=body, headers=alice.headers)

    assert response.status_code == 404
    assert resend.requests == []


def test_two_users_confirming_concurrently_each_send_on_their_own_key(db, resend, monkeypatch):
    """The router-level companion to
    `test_two_concurrent_sends_never_cross_their_api_keys` — the same
    property, but with the key coming from where it really comes from: two
    different authenticated user documents, decrypted per request.

    Driven by awaiting both handler coroutines under `asyncio.gather` rather
    than through TestClient, which is synchronous and would serialize them —
    and a serialized run cannot observe this class of bug at all.
    """
    alice = Sender("alice@example.com", resend_key=KEY_A, sender_email="alice@mydomain.example")
    bob = Sender("bob@example.com", resend_key=KEY_B)
    monkeypatch.setattr(storage, "attachment_paths", lambda *, user_id: {})
    # Resolved out here: these are what `get_current_user` would hand the
    # handler, and loading them inside the gather would mean an asyncio.run
    # inside a running loop.
    alice_doc, bob_doc = alice.document(), bob.document()

    async def _both():
        return await asyncio.gather(
            apply_router.apply_confirm(alice.confirm_request(), current_user=alice_doc),
            apply_router.apply_confirm(bob.confirm_request(), current_user=bob_doc),
        )

    alice_response, bob_response = asyncio.run(_both())

    assert alice_response.results[0].status == "sent", alice_response.results[0].error
    assert bob_response.results[0].status == "sent", bob_response.results[0].error
    assert resend.events == ["open", "open", "post", "post"]  # genuinely interleaved

    by_recipient = {r.payload["to"][0]: r for r in resend.requests}
    alice_request = by_recipient["hr-for-alice@example.com"]
    bob_request = by_recipient["hr-for-bob@example.com"]

    # Each user's email went out on that user's key...
    assert alice_request.api_key == KEY_A
    assert bob_request.api_key == KEY_B
    # ...and under that user's own resolved sender identity: Alice has a
    # verified domain (mode a), Bob has not (mode b, replies to his account).
    assert alice_request.payload["from"] == "alice@mydomain.example"
    assert bob_request.payload["from"] == f"{PLATFORM_NAME} <{PLATFORM_EMAIL}>"
    assert bob_request.payload["reply_to"] == "bob@example.com"


# ── The SDK is gone, and stays gone ──


_REPO_ROOT = Path(__file__).resolve().parent.parent
_SOURCE_ROOTS = (_REPO_ROOT / "modules", _REPO_ROOT / "shared", _REPO_ROOT / "main.py")


def _application_sources():
    for root in _SOURCE_ROOTS:
        if root.is_file():
            yield root
        else:
            yield from root.rglob("*.py")


def _resend_sdk_offences(path: Path) -> list[str]:
    """Real `import resend` / `from resend import ...` statements and real
    `resend.api_key = ...` assignments — found via the AST, so that the
    several places whose *comments* explain why the SDK was dropped don't
    register as the thing they warn about."""
    offences = []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "resend" for alias in node.names):
                offences.append("import resend")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "resend":
                offences.append("from resend import ...")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "api_key"
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "resend"
                ):
                    offences.append("resend.api_key = ...")
    return offences


def test_the_two_configuration_400s_are_told_apart_by_their_exported_constants(
    client, db, resend, monkeypatch
):
    """Both are 400 on the same endpoint, so a UI needs the detail text — and
    needs it to be something it can import rather than transcribe."""
    monkeypatch.setattr(email_service, "get_settings", lambda: _PlatformSettings(""))
    no_key = Sender("alice@example.com")
    no_sender = Sender("bob@example.com", resend_key=KEY_B)

    first = client.post(CONFIRM_URL, json=no_key.confirm_body(), headers=no_key.headers)
    second = client.post(CONFIRM_URL, json=no_sender.confirm_body(), headers=no_sender.headers)

    assert first.status_code == second.status_code == 400
    assert first.json()["detail"] == email_service.KEY_NOT_CONFIGURED_DETAIL
    assert second.json()["detail"] == email_service.SENDER_NOT_CONFIGURED_DETAIL
    assert resend.requests == []


# ── Batch economics: encode once, and don't run forever ──


def test_one_attachment_is_read_and_encoded_once_for_the_whole_batch(
    client, db, resend, monkeypatch, tmp_path
):
    """A 30-draft batch used to re-read and re-base64 the same résumé 30
    times, synchronously, on the event loop — a smaller copy of the stall
    this task exists to remove."""
    alice = Sender("alice@example.com", resend_key=KEY_A)
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 resume")
    monkeypatch.setattr(
        storage, "attachment_paths", lambda *, user_id: {"resume": str(resume)}
    )

    reads = []
    real_encode = email_service.encode_attachments
    monkeypatch.setattr(
        email_service,
        "encode_attachments",
        lambda paths: (reads.append(list(paths)), real_encode(paths))[1],
    )

    body = alice.confirm_body()
    draft = body["approved_drafts"][0]
    draft["attach_resume"] = True
    body["approved_drafts"] = [dict(draft, draft_id=alice.draft_id) for _ in range(5)]

    response = client.post(CONFIRM_URL, json=body, headers=alice.headers)

    assert response.status_code == 200, response.text
    assert [r["status"] for r in response.json()["results"]] == ["sent"] * 5
    # Five emails went out...
    assert len(resend.requests) == 5
    # ...and every one of them carried the attachment...
    for request in resend.requests:
        assert request.payload["attachments"][0]["filename"] == "resume.pdf"
        assert base64.b64decode(request.payload["attachments"][0]["content"]) == b"%PDF-1.4 resume"
    # ...but the file was read and encoded exactly once.
    assert reads == [[str(resume)]]


def test_a_batch_that_runs_out_of_time_reports_the_rest_rather_than_hanging(
    client, db, resend, monkeypatch
):
    """Sequential sends with a 30s timeout each are 30N seconds against an
    unresponsive Resend — long enough that a proxy kills the request and the
    results array is lost. The budget bounds it and still tells the user
    exactly which drafts were sent and which were never attempted."""
    alice = Sender("alice@example.com", resend_key=KEY_A)
    # Small enough that the first send's own fake latency exhausts it, so the
    # first draft always goes and the rest never do.
    monkeypatch.setattr(email_service, "BATCH_TIME_BUDGET_SECONDS", 0.001)

    body = alice.confirm_body()
    draft = body["approved_drafts"][0]
    body["approved_drafts"] = [draft, dict(draft), dict(draft)]

    response = client.post(CONFIRM_URL, json=body, headers=alice.headers)

    assert response.status_code == 200, response.text
    results = response.json()["results"]
    assert [r["status"] for r in results] == ["sent", "failed", "failed"]
    assert results[1]["error"] == email_service.BATCH_BUDGET_EXHAUSTED_DETAIL
    # The crucial half: the drafts that were not attempted really were not
    # sent, and the user is told so rather than left guessing.
    assert len(resend.requests) == 1


def test_a_normal_batch_is_nowhere_near_the_budget(client, db, resend):
    alice = Sender("alice@example.com", resend_key=KEY_A)
    body = alice.confirm_body()
    body["approved_drafts"] = [dict(body["approved_drafts"][0]) for _ in range(4)]

    response = client.post(CONFIRM_URL, json=body, headers=alice.headers)

    assert [r["status"] for r in response.json()["results"]] == ["sent"] * 4


def test_send_budget_reads_the_constant_at_construction_not_at_import(monkeypatch):
    """A default argument would bind the constant once, at import, and make
    the knob (and the test above) silently ineffective."""
    monkeypatch.setattr(email_service, "BATCH_TIME_BUDGET_SECONDS", -1.0)

    assert email_service.SendBudget().exhausted() is True


def test_no_application_module_imports_the_resend_sdk_or_sets_a_global_key():
    """`resend.api_key = ...` is the bug. `import resend` is the only way to
    reach it, and the SDK offers no per-client alternative — so the import
    itself is the thing to forbid."""
    offenders = [
        f"{path.relative_to(_REPO_ROOT)}: {offence}"
        for path in _application_sources()
        for offence in _resend_sdk_offences(path)
    ]

    assert offenders == []


def test_the_send_path_never_reaches_for_a_thread():
    """`asyncio.to_thread` around a send is the specific move that turns the
    old cooperative race into a preemptive one. There is no key global left
    for it to corrupt, but the send path is async precisely so that nobody
    needs a thread here — keep it that way. AST again, so the docstring that
    explains this may keep saying `asyncio.to_thread`."""
    tree = ast.parse(
        (_REPO_ROOT / "modules" / "mail" / "services" / "email_service.py").read_text(
            encoding="utf-8"
        )
    )
    threaded = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "to_thread"
    ]

    assert threaded == []


def test_send_email_is_async():
    assert asyncio.iscoroutinefunction(email_service.send_email)
