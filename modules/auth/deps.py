"""FastAPI dependency for resolving the current user from a bearer access
token. Not wired into any existing router yet — that's Task 1.5.

Also home to `get_gemini_api_key()`, the single place the application decides
*which* Gemini key an LLM call runs on — see its docstring."""

from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from modules.auth import service, store
from shared.config import get_shared_settings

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


def get_gemini_api_key() -> str:
    """Resolve the Gemini API key an LLM call should run on.

    # TEMPORARY BRIDGE (Task 1.3 -> Task 1.5)
    # Until routers are behind get_current_user, there is no request user, so we fall
    # back to the process-wide key from settings. Task 1.5 replaces this with the
    # calling user's decrypted key. This is the ONLY place that decision is made.

    Task 1.5's replacement is mechanical: give this function a
    `user: dict = Depends(get_current_user)` parameter and return
    `keys_service.get_user_key(user, "gemini_api_key")` (mapping KeyNotConfigured
    and KeyUndecryptable to 4xx). Nothing below this line in the call chain —
    `shared/llm.py` least of all — needs to change, because every LLM function
    already takes the key as an explicit argument.

    It lives here, rather than in `shared/`, precisely so that swap does not
    force `shared/` to import from `modules/`.
    """
    return get_shared_settings().gemini_api_key
