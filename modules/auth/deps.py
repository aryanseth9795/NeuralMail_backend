"""FastAPI dependency for resolving the current user from a bearer access
token. Not wired into any existing router yet — that's Task 1.5."""

from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from modules.auth import service, store

_bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> dict:
    """Read `Authorization: Bearer <token>`, decode it as an *access* token,
    and load the corresponding user document.

    Raises 401 (with WWW-Authenticate: Bearer) if: the header is missing,
    the token is malformed/expired, the token is a refresh token (wrong
    `type`), or the token is a valid access token whose user has since been
    deleted.
    """
    if credentials is None:
        raise _unauthorized()

    try:
        user_id = service.decode_token(credentials.credentials, expected_type=service.ACCESS_TOKEN_TYPE)
    except service.TokenError:
        raise _unauthorized()

    user = await store.get_user_by_id(user_id)
    if user is None:
        raise _unauthorized()

    return user
