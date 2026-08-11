"""The cover email is written as the *sending user*, not the operator (Task 1.5g).

The bug this file is the regression net for: `COVER_EMAIL_PROMPT` opened with
"You are writing a job application cover email as Aryan Seth", carried a block
headed `CANDIDATE IDENTITY (HARDCODED — use exactly as-is)` holding one real
person's name, degree, employer, portfolio, GitHub, LinkedIn, email address
and phone number, and signed every letter with them. Task 1.5e had already
fixed the envelope, so after it a second user's application mail went out from
their own address, on their own Resend key — signed as the operator, with the
operator's personal phone number in the body, to a recruiter who then had it.

`test_two_users_drafting_concurrently_never_cross_their_identities` is the
load-bearing one: two authenticated users draft at the same time through the
real `/apply/unified` handler, and each rendered prompt must carry only its own
person. It is written so a regression to *any* shared identity — a module
global, a re-read inside a node, or the hardcoded block coming back — fails it:
the stubbed LLM yields control mid-call, which is precisely the window a shared
value would be overwritten in. See the task report for the deliberate-break
run against the unfixed template.

Every assertion here is on the **rendered** prompt string, not on the template.
A template can be clean and still render somebody else's name if the wiring
hands it the wrong identity, and that is the failure that reaches an inbox.

No Gemini, no MongoDB, no network: `shared.llm.generate_text` /
`extract_job_unified` are replaced with recorders using the module-attribute
monkeypatch technique tests/test_keys_router.py establishes, and
tests/fake_mongo.py stands in for the database.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

import main
from modules.auth import service as auth_service, store as auth_store
from modules.mail.routers import apply as apply_router
from modules.mail.routers import reapply as reapply_router
from modules.mail.services import identity as identity_service
from modules.mail.services import llm as llm_service
from modules.mail.utils.prompts import BATCH_REGENERATE_PROMPT, COVER_EMAIL_PROMPT
from shared import llm as shared_llm
from shared import mongodb, vectorstore
from tests.fake_mongo import install_fake_db

UNIFIED_URL = "/api/mail/apply/unified"
REGENERATE_URL = "/api/mail/apply/regenerate"
REAPPLY_DRAFT_URL = "/api/mail/reapply/draft"

# The operator's own details, as they used to sit in the template. Nothing this
# app renders for anybody may contain them.
OPERATOR_LEAKS = (
    "Aryan Seth",
    "+91-9795785251",
    "9795785251",
    "iiitianaryan@gmail.com",
    "aryantechie.in",
    "aryanseth9795",
    "IIIT Bhagalpur",
    "UltraTech",
)

ALICE = {
    "full_name": "Alice Aurora Nakamura",
    "headline": "MSc Distributed Systems, ETH Zurich (2024)",
    "phone": "+41-79-555-0101",
    "portfolio_url": "https://alice-nakamura.example",
    "github_url": "https://github.com/alice-nakamura",
    "linkedin_url": "https://linkedin.com/in/alice-nakamura",
    "contact_email": "alice.work@alice-nakamura.example",
}

BOB = {
    "full_name": "Bolu Oyelaran",
    "headline": "BSc Computer Science, University of Lagos (2021)",
    "phone": "+234-80-555-0202",
    "portfolio_url": "https://bolu-oyelaran.example",
    "github_url": "https://github.com/bolu-oyelaran",
    "linkedin_url": "https://linkedin.com/in/bolu-oyelaran",
    "contact_email": "bolu.work@bolu-oyelaran.example",
}


# ── Recorders in place of the two things that would reach Gemini ──


class PromptRecorder:
    """Stand-in for `shared.llm.generate_text`, capturing every fully rendered
    prompt the mail service builds.

    The `await asyncio.sleep` is the same deliberate detail as `FakeResend`'s
    awaiting `__aenter__` in tests/test_email_isolation.py: it gives two
    gathered draft runs a real interleaving point *inside* the LLM call, which
    is where a shared "current identity" would be clobbered by the other
    in-flight run. Without it each run would complete start to finish and a
    shared-state implementation would pass.
    """

    def __init__(self):
        self.prompts: list[str] = []

    async def __call__(self, api_key, prompt, temperature=0.4):
        self.prompts.append(prompt)
        await asyncio.sleep(0.01)
        return {"subject": "Application", "body": "Hello"}

    def only(self) -> str:
        assert len(self.prompts) == 1, f"expected exactly one prompt, got {len(self.prompts)}"
        return self.prompts[0]


@pytest.fixture
def prompts(monkeypatch) -> PromptRecorder:
    recorder = PromptRecorder()
    monkeypatch.setattr(shared_llm, "generate_text", recorder)
    return recorder


@pytest.fixture(autouse=True)
def no_gemini_and_no_vector_store(monkeypatch):
    """The rest of the draft graph, stubbed. Extraction would call Gemini with
    an image; the two ChromaDB nodes would reach a real vector store."""

    async def _extract(api_key, text, images_b64, extraction_prompt):
        return {
            "company_name": "Acme",
            "role": "Backend Engineer",
            "description": "Build things",
            "requirements": "Python",
            "hr_email": "hr@acme.example",
        }

    monkeypatch.setattr(shared_llm, "extract_job_unified", _extract)
    monkeypatch.setattr(vectorstore, "check_duplicate", lambda *a, **k: None)
    monkeypatch.setattr(
        vectorstore, "query_profile", lambda *a, **k: ["Shipped a payments service."]
    )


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


class Drafter:
    """A registered user with (optionally) a saved candidate identity."""

    def __init__(self, email: str, **identity_fields):
        user = asyncio.run(auth_store.create_user(email, b"$2b$12$not-a-real-hash"))
        self.id = str(user["_id"])
        self.email = email
        self.identity_fields = identity_fields
        if identity_fields:
            asyncio.run(auth_store.update_user_settings(self.id, dict(identity_fields)))
        self.headers = {"Authorization": f"Bearer {auth_service.create_access_token(self.id)}"}

    def document(self) -> dict:
        return asyncio.run(auth_store.get_user_by_id(self.id))

    def values(self) -> list:
        """Every identity value this user actually saved — what must appear in
        their own prompt and in nobody else's."""
        return [v for v in self.identity_fields.values() if v]


# ── The load-bearing test ──


def test_two_users_drafting_concurrently_never_cross_their_identities(db, prompts, monkeypatch):
    """Two users draft at the same time, each with a completely different
    person's name, phone, email and links.

    Every rendered prompt must carry its own user's identity and **not one
    value belonging to the other**. Driven by awaiting both handler coroutines
    under `asyncio.gather` rather than through TestClient, which is synchronous
    and would serialize them — a serialized run cannot observe this class of
    bug at all.
    """
    alice = Drafter("alice@example.com", **ALICE)
    bob = Drafter("bolu@example.com", **BOB)
    alice_doc, bob_doc = alice.document(), bob.document()

    async def _both():
        return await asyncio.gather(
            apply_router.apply_unified(text="Acme is hiring", files=None, current_user=alice_doc),
            apply_router.apply_unified(text="Acme is hiring", files=None, current_user=bob_doc),
        )

    asyncio.run(_both())

    assert len(prompts.prompts) == 2
    # The two runs genuinely overlapped — both prompts were rendered and handed
    # to the LLM before either call returned. If a future change serializes
    # them this assertion still holds, but the interleaving that makes the
    # test meaningful comes from PromptRecorder's await.
    alice_prompt, bob_prompt = prompts.prompts
    if ALICE["full_name"] not in alice_prompt:  # gather order is not contractual
        alice_prompt, bob_prompt = bob_prompt, alice_prompt

    for value in alice.values():
        assert value in alice_prompt, f"Alice's own {value!r} is missing from her prompt"
        assert value not in bob_prompt, f"Alice's {value!r} leaked into Bolu's prompt"

    for value in bob.values():
        assert value in bob_prompt, f"Bolu's own {value!r} is missing from his prompt"
        assert value not in alice_prompt, f"Bolu's {value!r} leaked into Alice's prompt"


def test_no_rendered_prompt_carries_the_operators_identity(db, prompts):
    """Asserted on the rendered string, not the template: a clean template
    rendered with the wrong identity is still the bug."""
    alice = Drafter("alice@example.com", **ALICE)

    asyncio.run(
        apply_router.apply_unified(text="Acme is hiring", files=None, current_user=alice.document())
    )

    rendered = prompts.only()
    for leak in OPERATOR_LEAKS:
        assert leak not in rendered, f"the operator's {leak!r} is still in the rendered prompt"


def test_the_template_itself_no_longer_carries_a_person(db):
    """The static half of the test above. Cheap, and it fails at the moment
    somebody pastes their own details back in rather than at the moment a
    second user drafts."""
    for template in (COVER_EMAIL_PROMPT, BATCH_REGENERATE_PROMPT):
        for leak in OPERATOR_LEAKS:
            assert leak not in template


def test_the_hardcoded_project_write_ups_are_gone_from_the_template():
    """~50 lines of five specific project write-ups used to be the only source
    of experience in this prompt. They are `{profile_context}`'s job now — the
    caller's own résumé, from the caller's own vector collection."""
    for gone in ("JOBBERAI", "FINZZ", "STOCK LABS", "UR SHOP", "Aditya Birla"):
        assert gone not in COVER_EMAIL_PROMPT


def test_the_retrieved_profile_is_presented_as_the_primary_source(db, prompts):
    """It used to be headed "ADDITIONAL PROFILE CONTEXT ... (from RAG)" and read
    as a footnote to the hardcoded block above it. With that block deleted it
    is the only source of experience there is, and the prompt has to say so or
    the model fills the gap itself."""
    alice = Drafter("alice@example.com", **ALICE)

    asyncio.run(
        apply_router.apply_unified(text="Acme is hiring", files=None, current_user=alice.document())
    )

    rendered = prompts.only()
    assert "ADDITIONAL PROFILE CONTEXT" not in rendered
    assert "CANDIDATE PROFILE" in rendered
    assert "Shipped a payments service." in rendered


# ── The empty-identity case ──


def test_a_user_with_only_a_name_gets_a_clean_signoff(db, prompts):
    """No empty labels, no literal "None", no placeholder brackets — and the
    contact line still present, because `contact_email` falls back to the
    address they registered with."""
    minimal = Drafter("minimal@example.com", full_name="Sam Minimal")

    asyncio.run(
        apply_router.apply_unified(
            text="Acme is hiring", files=None, current_user=minimal.document()
        )
    )

    rendered = prompts.only()
    assert "Sam Minimal" in rendered
    assert "minimal@example.com" in rendered  # the registration-email fallback
    # The unset fields are absent entirely rather than rendered as a bare label
    # or the string "None" — either would be copied straight into the email.
    for absent_label in ("Portfolio:", "GitHub:", "LinkedIn:", "Phone:"):
        assert absent_label not in rendered, f"{absent_label} rendered with nothing after it"
    assert "None" not in rendered
    # The ban on placeholder brackets survived the rewrite. (It has to be
    # matched here rather than asserting the string's *absence* — the ban line
    # quotes the very placeholders it forbids.)
    assert '- NEVER use "[Your Name]", "[Phone]", or any placeholder brackets.' in rendered
    assert identity_service.signoff_block(
        identity_service.resolve_identity(minimal.document())
    ).count("[") == 0


def test_the_signoff_block_omits_unset_lines_rather_than_labelling_them():
    """The renderer itself, directly — the property above without a route
    around it."""
    identity = identity_service.CandidateIdentity(
        full_name="Sam Minimal", contact_email="sam@example.com"
    )

    block = identity_service.signoff_block(identity)

    assert block.strip().endswith("sam@example.com")
    assert "Sam Minimal" in block
    assert "Resume attached." in block
    assert "Portfolio" not in block
    assert "None" not in block


def test_a_full_identity_renders_every_line_it_has():
    identity = identity_service.resolve_identity(
        {"email": "unused@example.com", "settings": dict(ALICE)}
    )

    block = identity_service.signoff_block(identity)

    assert f"Portfolio: {ALICE['portfolio_url']}" in block
    assert f"GitHub: {ALICE['github_url']}" in block
    assert f"LinkedIn: {ALICE['linkedin_url']}" in block
    assert ALICE["phone"] in block
    assert ALICE["contact_email"] in block


def test_contact_email_falls_back_to_the_registration_email():
    identity = identity_service.resolve_identity(
        {"email": "registered@example.com", "settings": {"full_name": "Sam"}}
    )

    assert identity.contact_email == "registered@example.com"


def test_an_explicit_contact_email_wins_over_the_registration_one():
    identity = identity_service.resolve_identity(
        {
            "email": "registered@example.com",
            "settings": {"full_name": "Sam", "contact_email": "sam.work@example.com"},
        }
    )

    assert identity.contact_email == "sam.work@example.com"


def test_a_whitespace_only_field_reads_as_unset_not_as_a_value():
    """A saved blank must not become `Phone: ` in the prompt — the model would
    copy the broken line into the email."""
    identity = identity_service.resolve_identity(
        {"email": "sam@example.com", "settings": {"full_name": " Sam Minimal ", "phone": "   "}}
    )

    assert identity.full_name == "Sam Minimal"
    assert identity.phone is None
    assert "Phone" not in identity_service.identity_block(identity)


# ── Missing full_name: the first-run state, not a 500 and not a placeholder ──


def test_resolve_identity_raises_the_typed_error_when_no_name_is_saved():
    with pytest.raises(identity_service.IdentityNotConfigured):
        identity_service.resolve_identity({"email": "sam@example.com", "settings": {}})


def test_a_blank_saved_name_is_still_the_first_run_state():
    """Clearing your name is allowed (the schema stores a stripped blank);
    drafting with it cleared must land back on the first-run state rather than
    signing a letter with an empty string."""
    with pytest.raises(identity_service.IdentityNotConfigured):
        identity_service.resolve_identity(
            {"email": "sam@example.com", "settings": {"full_name": "   "}}
        )


def test_apply_unified_without_a_name_is_an_actionable_400_and_drafts_nothing(
    client, db, prompts
):
    nameless = Drafter("nameless@example.com")

    response = client.post(UNIFIED_URL, data={"text": "Acme is hiring"}, headers=nameless.headers)

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == identity_service.IDENTITY_NOT_CONFIGURED_DETAIL
    assert "Settings" in response.json()["detail"]
    # Nothing was drafted — the refusal happens before a token is spent, not
    # after a letter has been written with a made-up name.
    assert prompts.prompts == []


def test_apply_regenerate_without_a_name_is_the_same_400(client, db, prompts):
    nameless = Drafter("nameless@example.com")
    asyncio.run(
        mongodb.save_batch(
            "batch-1",
            [{"draft_id": "d1", "job_info": {"role": "Engineer"}, "cover_email": None}],
            user_id=nameless.id,
        )
    )

    response = client.post(
        REGENERATE_URL,
        json={"batch_id": "batch-1", "feedback": "shorter please"},
        headers=nameless.headers,
    )

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == identity_service.IDENTITY_NOT_CONFIGURED_DETAIL
    assert prompts.prompts == []


def test_reapply_draft_without_a_name_is_the_same_400(client, db, prompts):
    nameless = Drafter("nameless@example.com")

    response = client.post(
        REAPPLY_DRAFT_URL,
        json={"start_date": "2020-01-01", "end_date": "2030-01-01"},
        headers=nameless.headers,
    )

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == identity_service.IDENTITY_NOT_CONFIGURED_DETAIL
    assert prompts.prompts == []


def test_the_first_run_details_are_distinguishable_from_the_send_path_ones():
    """Three of the four "go configure something" 400s this app can return now
    live on drafting or sending. A UI (Task 1.6) branches on the text, so they
    must never collapse into the same string."""
    from modules.mail.services import email_service

    details = [
        identity_service.IDENTITY_NOT_CONFIGURED_DETAIL,
        email_service.KEY_NOT_CONFIGURED_DETAIL,
        email_service.SENDER_NOT_CONFIGURED_DETAIL,
        email_service.KEY_UNREADABLE_DETAIL,
    ]

    assert len(set(details)) == 4
    assert all(detail.strip() for detail in details)


# ── writing_notes ──


def test_writing_notes_reach_the_prompt_when_set(db, prompts):
    notes = "Always lead with the Kafka migration, then the payments rewrite."
    author = Drafter("author@example.com", full_name="Sam Author", writing_notes=notes)

    asyncio.run(
        apply_router.apply_unified(
            text="Acme is hiring", files=None, current_user=author.document()
        )
    )

    rendered = prompts.only()
    assert notes in rendered
    assert identity_service.WRITING_NOTES_HEADER in rendered


def test_writing_notes_leave_no_stray_header_when_unset(db, prompts):
    author = Drafter("author@example.com", full_name="Sam Author")

    asyncio.run(
        apply_router.apply_unified(
            text="Acme is hiring", files=None, current_user=author.document()
        )
    )

    # The heading specifically, not the words: the STRICT RULES section refers
    # to this section by name, so it legitimately mentions it either way. What
    # must not appear is the section itself, empty.
    assert identity_service.WRITING_NOTES_HEADER not in prompts.only()


# ── regenerate_batch carries the identity too ──


async def test_regenerate_batch_renders_the_callers_identity(prompts):
    """`BATCH_REGENERATE_PROMPT` never held a hardcoded identity, so this is
    not a leak fix — it is the empty-identity guarantee. This prompt is
    explicitly allowed to modify and merge bodies, a batch legitimately
    contains drafts whose `cover_email` is null (phase 1 saves an errored draft
    that way), and the output shape it demands has a body for every draft. Its
    output is sendable as-is via /apply/confirm, so a body written here with no
    name in scope is a made-up person in a real recruiter's inbox."""
    identity = identity_service.resolve_identity(
        {"email": "alice@example.com", "settings": dict(ALICE)}
    )

    await llm_service.regenerate_batch(
        "not-a-real-key",
        '[{"draft_id": "d1", "cover_email": null}]',
        "fill this one in",
        "Shipped a payments service.",
        identity,
    )

    rendered = prompts.only()
    assert ALICE["full_name"] in rendered
    assert ALICE["contact_email"] in rendered
    assert ALICE["phone"] in rendered
    for leak in OPERATOR_LEAKS:
        assert leak not in rendered


# ── The identity is pinned at invocation, not re-read per node ──


def test_apply_unified_pins_the_identity_into_the_graph_state(client, db, monkeypatch):
    """The companion to test_vectorstore_isolation's `user_id` pinning test:
    the single place `DraftState["identity"]` is populated, driven through the
    real route so the population site itself is covered and not just the node
    that reads it."""
    alice = Drafter("alice@example.com", **ALICE)
    invoked = []

    class _Recorder:
        async def ainvoke(self, state):
            invoked.append(state)
            return {"job_info": {}, "cover_email": None, "draft_status": "error"}

    monkeypatch.setattr(apply_router, "draft_graph", _Recorder())

    response = client.post(UNIFIED_URL, data={"text": "Acme is hiring"}, headers=alice.headers)

    assert response.status_code == 200, response.text
    assert [state["identity"].full_name for state in invoked] == [ALICE["full_name"]]


async def test_the_cover_email_node_fails_loudly_on_a_state_without_an_identity():
    """The node's `except` turns anything raised inside it into a per-draft
    "Email generation failed" string. A state that lost its identity is a
    wiring bug, not a draft that happened not to work, so the read sits outside
    that block — the same arrangement the two ChromaDB nodes use for
    `user_id`."""
    from modules.mail.graph import nodes

    state = {
        "gemini_api_key": "not-a-real-key",
        "job_info": {"company_name": "Acme", "role": "Engineer"},
        "profile_context": "",
    }

    with pytest.raises(KeyError):
        await nodes.generate_cover_email(state)


# ── reapply threads it too ──


def test_reapply_draft_writes_as_the_caller(client, db, prompts):
    """Both drafting routes were threaded, not just the one."""
    alice = Drafter("alice@example.com", **ALICE)
    asyncio.run(
        mongodb.save_application(
            {
                "batch_id": "seed-batch",
                "draft_id": "seed-draft",
                "company_name": "Acme",
                "role": "Engineer",
                "hr_email": "hr@acme.example",
                "job_description": "",
                "cover_email_subject": "Application",
                "cover_email_body": "Hello",
                "status": "applied",
            },
            user_id=alice.id,
        )
    )

    response = client.post(
        REAPPLY_DRAFT_URL,
        json={"start_date": "2020-01-01", "end_date": "2030-01-01"},
        headers=alice.headers,
    )

    assert response.status_code == 200, response.text
    rendered = prompts.only()
    assert ALICE["full_name"] in rendered
    assert ALICE["phone"] in rendered
    for leak in OPERATOR_LEAKS:
        assert leak not in rendered


# ── The identity comes from the user document and nowhere else ──


def test_generate_cover_email_requires_an_identity_argument():
    """No default. A default would be a silent path back to an unsigned — or
    model-invented — letter, which is the whole thing this task removes."""
    import inspect

    parameters = inspect.signature(llm_service.generate_cover_email).parameters
    assert "identity" in parameters
    assert parameters["identity"].default is inspect.Parameter.empty


def test_no_identity_is_left_behind_on_the_service_modules(db, prompts):
    """Belt-and-braces against the shape of the old bug reappearing: after a
    draft, no module attribute anywhere on the prompt or identity modules holds
    the drafting user's name."""
    from modules.mail.utils import prompts as prompt_module

    alice = Drafter("alice@example.com", **ALICE)
    asyncio.run(
        apply_router.apply_unified(text="Acme is hiring", files=None, current_user=alice.document())
    )

    for module in (prompt_module, identity_service, llm_service):
        leaked = [
            name
            for name in dir(module)
            if isinstance(getattr(module, name), str)
            and ALICE["full_name"] in getattr(module, name)
        ]
        assert leaked == [], f"{module.__name__} is holding onto the drafting user's name"
