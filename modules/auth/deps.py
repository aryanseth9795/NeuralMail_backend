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

    Task 1.5's replacement is NOT "give this function a
    `user: dict = Depends(get_current_user)` parameter" — that only resolves
    for a function FastAPI itself calls as part of a route signature. Every
    current call site invokes this function *directly*, as a plain
    synchronous call, not as a FastAPI dependency:

        modules/mail/routers/apply.py:71    (apply_unified)
        modules/mail/routers/apply.py:158   (apply_regenerate — a different handler)
        modules/mail/routers/reapply.py:139
        modules/gform/routers/fill_form.py:48

    Adding a `Depends(...)` default to *this* function's body would do
    nothing for any of those direct calls — FastAPI only resolves Depends
    defaults for parameters of functions it invokes itself (route handlers,
    or dependencies of dependencies), not for a helper called mid-body by
    ordinary Python. Calling this function directly with that signature
    would bind `user` to the raw `fastapi.params.Depends` sentinel object,
    which would fail at call time, not at import — the bug wouldn't surface
    until the endpoint actually ran.

    The actual swap is at each of the four call sites above: each one's
    *route handler* signature gains its own
    `api_key: str = Depends(get_gemini_api_key)` parameter (FastAPI resolves
    the dependency chain — get_gemini_api_key requiring
    `user: dict = Depends(get_current_user)` — before the handler body
    runs), and the handler body's own
    `api_key = get_gemini_api_key()` call is deleted in favor of the
    injected parameter. This function's own signature does change (it gains
    the `user` parameter so FastAPI can resolve it as a dependency), but
    nothing below it in the call chain — `shared/llm.py` least of all —
    needs to change, because every LLM function already takes the key as an
    explicit argument.

    It lives here, rather than in `shared/`, precisely so that swap does not
    force `shared/` to import from `modules/`.
    """
    return get_shared_settings().gemini_api_key
