"""POST /register /login /refresh, GET /me. Mounted at /api/auth in
main.py.

Scope boundary (Task 1.1): this module is the lock, not the doors — no
existing router gets Depends(get_current_user) here. That's Task 1.5.
"""

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status

from modules.auth import keys_service, onboarding, service, store
from modules.auth.deps import get_current_user
from modules.auth.models import (
    PLAIN_SETTINGS_FIELDS,
    KeysResponse,
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPair,
    UpdateKeysRequest,
    UserPublic,
)
from shared import crypto, vectorstore

router = APIRouter(tags=["Auth"])

_INVALID_CREDENTIALS_DETAIL = "Invalid email or password"

# A hash of a fixed, never-used password. verify_password() is run against
# this when the email lookup misses, so an unknown-email login does the same
# bcrypt work (and takes the same time) as a wrong-password login — timing
# must not tell an attacker which half was wrong.
#
# Deliberately computed here, synchronously, at import time rather than
# lazily on first use: a lazy "compute off-thread on first call" version
# would itself break the timing-parity property it exists to protect — the
# very first unknown-email login in the process's life would pay hash+verify
# (~420ms) while every subsequent one, and every wrong-password login
# against a real user, pays only verify (~210ms). That's a timing side
# channel this code didn't have before. Module import happens before
# uvicorn's event loop starts serving any request (and before pytest
# collection runs any coroutine), so this one-time ~210ms cost is paid
# before there is any request — real or test — for it to block. It is not
# part of the per-request blocking this fix wave addresses; only the
# request-path bcrypt calls below are.
_DUMMY_HASH = service.hash_password("dummy-password-used-for-timing-only-not-a-real-account")


def _token_pair(user_id: str) -> TokenPair:
    return TokenPair(
        access_token=service.create_access_token(user_id),
        refresh_token=service.create_refresh_token(user_id),
    )


def _to_public(user: dict) -> UserPublic:
    return UserPublic(id=str(user["_id"]), email=user["email"], created_at=user["created_at"])


@router.post("/register", response_model=TokenPair)
async def register(request: RegisterRequest):
    existing = await store.get_user_by_email(request.email)
    if existing is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    password_hash = await asyncio.to_thread(service.hash_password, request.password)
    try:
        user = await store.create_user(request.email, password_hash)
    except store.EmailAlreadyExistsError:
        # Race: someone else registered the same email between the check
        # above and this insert.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    return _token_pair(str(user["_id"]))


@router.post("/login", response_model=TokenPair)
async def login(request: LoginRequest):
    user = await store.get_user_by_email(request.email)
    if user is None:
        # timing parity, result discarded
        await asyncio.to_thread(service.verify_password, request.password, _DUMMY_HASH)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_INVALID_CREDENTIALS_DETAIL)

    if not await asyncio.to_thread(service.verify_password, request.password, user["password_hash"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_INVALID_CREDENTIALS_DETAIL)

    return _token_pair(str(user["_id"]))


@router.post("/refresh", response_model=TokenPair)
async def refresh(request: RefreshRequest):
    try:
        user_id = service.decode_token(request.refresh_token, expected_type=service.REFRESH_TOKEN_TYPE)
    except service.TokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired refresh token"
        )

    user = await store.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired refresh token"
        )

    return _token_pair(str(user["_id"]))


@router.get("/me", response_model=UserPublic)
async def me(current_user: dict = Depends(get_current_user)):
    return _to_public(current_user)


@router.get("/me/onboarding")
async def get_onboarding(current_user: dict = Depends(get_current_user)):
    """The caller's four-step setup state, for the onboarding wizard.

    Deliberately *not* behind `require_onboarded` — this is the endpoint an
    un-onboarded user calls to find out what they still owe.

    `profile_chunks` is display-only and is the one thing here the gate itself
    does not check (see modules/auth/onboarding.py on why the chunk count is
    too expensive for a per-request dependency). A vector-store failure must
    not take this endpoint down: the wizard would then be unable to tell the
    user what to fix, which is the one job it has. Reported as 0 instead.
    """
    state = onboarding.compute_onboarding_state(current_user)
    try:
        profile = await asyncio.to_thread(
            vectorstore.get_profile_status, user_id=str(current_user["_id"])
        )
        chunks = profile.get("chunks", 0)
    except Exception:
        chunks = 0
    return {**state, "profile_chunks": chunks}


# ── Per-user provider keys (Task 1.2) ──


def _masked_field(
    stored_settings: dict, plaintext_overrides: dict, field: str
) -> tuple[Optional[str], str]:
    """The masked display value *and* machine-readable status for one key
    field, as `(display_value, status)`.

    Prefers a value just validated in *this* request — it's already
    plaintext in memory (we just used it to call the provider), so there's
    no need to write it, then immediately read and decrypt it back.
    Otherwise defers to keys_service.get_user_key() for the stored value.
    Either way, the plaintext only ever exists as a local inside this call
    to keys_service.mask_key() — it's never assigned to anything this
    function (or its caller) returns or logs.

    `status` is one of "unset" / "ok" / "unreadable" (see
    modules.auth.models.KeyStatus). `display_value` is None with status
    "unset" if the field has never been configured, or
    keys_service.UNDECRYPTABLE_DISPLAY_VALUE with status "unreadable" —
    never raises, never 500s — if a value is stored but can't be decrypted
    under the current ENCRYPTION_KEY: that's a recoverable state (overwrite
    it with a fresh PUT), not grounds for taking the whole request down, and
    not grounds for reporting it as usable either — the caller must not
    treat "unreadable" as "ok" just because there's a non-None string to
    show (see KeysResponse's docstring for why `*_configured` and
    `*_status` both exist). This matters for PUT specifically, not just
    GET: a partial update that successfully validates and writes field A
    must not 500 while rendering the response just because sibling field B
    happens to be undecryptable — the write that succeeded must not be
    reported as a failure.
    """
    if field in plaintext_overrides:
        return keys_service.mask_key(plaintext_overrides[field]), "ok"
    try:
        plaintext = keys_service.get_user_key({"settings": stored_settings}, field)
    except keys_service.KeyNotConfigured:
        return None, "unset"
    except keys_service.KeyUndecryptable:
        return keys_service.UNDECRYPTABLE_DISPLAY_VALUE, "unreadable"
    return keys_service.mask_key(plaintext), "ok"


def _to_keys_response(stored_settings: dict, plaintext_overrides: Optional[dict] = None) -> KeysResponse:
    plaintext_overrides = plaintext_overrides or {}
    gemini_masked, gemini_status = _masked_field(stored_settings, plaintext_overrides, "gemini_api_key")
    resend_masked, resend_status = _masked_field(stored_settings, plaintext_overrides, "resend_api_key")
    return KeysResponse(
        gemini_api_key=gemini_masked,
        gemini_configured=gemini_status == "ok",
        gemini_status=gemini_status,
        resend_api_key=resend_masked,
        resend_configured=resend_status == "ok",
        resend_status=resend_status,
        # Every non-secret field, in full, straight off the stored settings —
        # driven by the one list in models.py rather than restated here, so a
        # field added to UserSettings cannot be silently missing from the
        # response.
        **{field: stored_settings.get(field) for field in PLAIN_SETTINGS_FIELDS},
    )


@router.put("/me/keys", response_model=KeysResponse)
async def update_keys(request: UpdateKeysRequest, current_user: dict = Depends(get_current_user)):
    """Accepts any subset of {gemini_api_key, resend_api_key, sender_email,
    reply_to_email}. Each provided API key is validated against its
    provider *before* anything is written to the store — a rejected key
    (or an unreachable provider) must leave the stored settings exactly as
    they were. Fields the caller doesn't send are left untouched (see
    store.update_user_settings's per-field `$set`)."""
    # exclude_unset: a field the caller never mentioned in the JSON body is
    # not a "clear this" instruction, it's "leave it alone" — that's the
    # partial-update contract. exclude_none: an explicit `null` is treated
    # the same way (this task adds no key-clearing feature).
    provided = request.model_dump(exclude_unset=True, exclude_none=True)
    to_store: dict = {}

    # `from None`: InvalidProviderKey/ProviderUnavailableError's own
    # __cause__ can chain back to the raw httpx.RequestError from the
    # failed call — which, for Gemini, carries a `.request.url` containing
    # the plaintext key in its query string (that's the provider's own API
    # shape, not a choice made here). Nothing today prints that chain, but
    # `from None` stops it from riding along on the HTTPException we raise
    # here rather than relying on every downstream consumer (APM,
    # exception middleware, ...) to respect __suppress_context__.
    if "gemini_api_key" in provided:
        key = provided["gemini_api_key"]
        try:
            await keys_service.validate_gemini_key(key)
        except keys_service.InvalidProviderKey as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from None
        except keys_service.ProviderUnavailableError as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
            ) from None
        to_store["gemini_api_key"] = crypto.encrypt(key)

    if "resend_api_key" in provided:
        key = provided["resend_api_key"]
        try:
            await keys_service.validate_resend_key(key)
        except keys_service.InvalidProviderKey as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from None
        except keys_service.ProviderUnavailableError as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
            ) from None
        to_store["resend_api_key"] = crypto.encrypt(key)

    # The non-secret fields need no provider round trip and no encryption —
    # they are stored exactly as sent. Same list that builds the response, so
    # "it round-trips" is structural rather than something to remember.
    for field in PLAIN_SETTINGS_FIELDS:
        if field in provided:
            to_store[field] = provided[field]

    # Every provided key has now passed provider validation (or we've
    # already returned a 400/503 above) — only now do we touch the store.
    if to_store:
        updated = await store.update_user_settings(str(current_user["_id"]), to_store)
        if not updated:
            # The user document vanished between get_current_user()
            # resolving it and this write landing (deleted out from under
            # a still-valid token — the same class of race
            # test_me_401_when_users_record_was_deleted_after_token_issued
            # covers for GET /me). Reporting 200 here would claim a write
            # that never happened.
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    stored_settings = dict(current_user.get("settings") or {})
    stored_settings.update(to_store)
    return _to_keys_response(stored_settings, plaintext_overrides=provided)


@router.get("/me/keys", response_model=KeysResponse)
async def get_keys(current_user: dict = Depends(get_current_user)):
    """Masked view of the caller's stored provider settings, plus a
    per-key `configured: bool`."""
    stored_settings = current_user.get("settings") or {}
    return _to_keys_response(stored_settings)
