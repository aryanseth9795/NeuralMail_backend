"""POST /register /login /refresh, GET /me. Mounted at /api/auth in
main.py.

Scope boundary (Task 1.1): this module is the lock, not the doors — no
existing router gets Depends(get_current_user) here. That's Task 1.5.
"""

from fastapi import APIRouter, Depends, HTTPException, status

from modules.auth import service, store
from modules.auth.deps import get_current_user
from modules.auth.models import (
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPair,
    UserPublic,
)

router = APIRouter(tags=["Auth"])

_INVALID_CREDENTIALS_DETAIL = "Invalid email or password"

# A hash of a fixed, never-used password. verify_password() is run against
# this when the email lookup misses, so an unknown-email login does the same
# bcrypt work (and takes the same time) as a wrong-password login — timing
# must not tell an attacker which half was wrong.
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

    password_hash = service.hash_password(request.password)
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
        service.verify_password(request.password, _DUMMY_HASH)  # timing parity, result discarded
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_INVALID_CREDENTIALS_DETAIL)

    if not service.verify_password(request.password, user["password_hash"]):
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
