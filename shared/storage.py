"""Per-user file storage for uploaded profile documents (Task 1.5d).

Before this module, every uploaded résumé and cover letter landed on two
fixed paths — `./uploads/resume.pdf` and `./uploads/cover_letter.pdf` — from
seven different places. With one user that is a filing cabinet. With two it is
a shared mailbox: user B's upload overwrites user A's résumé, and every
`/apply/confirm` afterwards attaches B's PDF to A's outbound email. The bug is
silent in both directions — nothing errors, the wrong file simply goes out.

So the directory carries the owner: `./uploads/{user_id}/resume.pdf`. Every
path this application builds for an uploaded file is built here, by one of the
functions below, from a `user_id` that came out of the authenticated token —
never from a request body, path or query parameter.

Two things are deliberately *not* defensive theatre and one thing genuinely is
a guard:

* **The id.** `user_id` is `str(current_user["_id"])`: a 24-character lowercase
  hex ObjectId that `modules/auth/deps.get_current_user` has already re-derived
  from an HMAC-signed JWT `sub` and round-tripped through `ObjectId()` before
  any handler runs. It cannot contain a separator or a `..`. `validate_user_id`
  below re-checks that anyway, because a guarantee established three modules
  away is not a guarantee this module can see — and this module is the one that
  turns the value into a filesystem path.
* **The filename.** That one is a real guard. `save_upload`'s fallback branch
  stores a PDF under the *client-supplied* filename, so without
  `os.path.basename` a caller could upload `../{other_user_id}/resume.pdf` and
  write straight through the directory boundary this module exists to draw.
  See the comment there.
"""

import os
import re
from typing import Optional

# Root of the upload tree, relative to the process working directory — the
# same location the fixed paths used, so nothing about deployment changes.
UPLOADS_ROOT = "./uploads"

# The two canonical documents. Filenames are part of the API contract
# (`GET /profile/uploads` reports them, Task 1.6 builds against that), so they
# are unchanged from the pre-1.5d fixed paths — only the directory moved.
RESUME_FILENAME = "resume.pdf"
COVER_LETTER_FILENAME = "cover_letter.pdf"

# Public `file_type` key → on-disk filename. Ordered, because
# `GET /profile/uploads` iterates it to build its response.
CANONICAL_FILENAMES: dict[str, str] = {
    "resume": RESUME_FILENAME,
    "cover_letter": COVER_LETTER_FILENAME,
}

# The exact shape str(ObjectId()) produces. Anchors are written out rather
# than left to `fullmatch` so the constraint is legible at a glance; matching
# is done with `fullmatch` regardless, because `$` alone also matches *before*
# a trailing newline and "6a76db085601ae5c18e7143d\n" is not an ObjectId.
_USER_ID_PATTERN = re.compile(r"^[0-9a-f]{24}$")


def validate_user_id(user_id: str) -> str:
    """Return `user_id` if it is a 24-char lowercase hex ObjectId, else raise.

    Lives here, next to the code that concatenates the value into a path,
    rather than being assumed from `get_current_user`. `shared/vectorstore.py`
    imports it too: a user id becomes a ChromaDB *collection name* there, which
    is a different kind of namespace with the same requirement — one caller,
    one namespace, no way to name someone else's.

    A `ValueError` rather than a bare `assert`: `python -O` strips asserts, and
    this is the check that keeps one user's files out of another's directory.
    It is a programming-error guard, not input validation — nothing reaching it
    with a bad value should have got past auth, so raising is correct and the
    500 it produces is the honest answer.
    """
    if not isinstance(user_id, str) or not _USER_ID_PATTERN.fullmatch(user_id):
        raise ValueError(
            f"user_id must be a 24-character lowercase hex ObjectId, got {user_id!r}. "
            "It comes from the authenticated token and nowhere else."
        )
    return user_id


def user_uploads_dir(*, user_id: str) -> str:
    """The caller's own upload directory. Not created — see
    `ensure_user_uploads_dir`."""
    return os.path.join(UPLOADS_ROOT, validate_user_id(user_id))


def ensure_user_uploads_dir(*, user_id: str) -> str:
    """`user_uploads_dir`, created if absent. Returns the directory."""
    directory = user_uploads_dir(user_id=user_id)
    os.makedirs(directory, exist_ok=True)
    return directory


def user_file_path(filename: str, *, user_id: str) -> str:
    """Path to one file inside the caller's upload directory.

    `filename` is a bare name chosen by this application (`resume.pdf`,
    `cover_letter.pdf`) or one already reduced by `save_upload`; it is joined,
    not sanitised, because every caller passes a constant from
    `CANONICAL_FILENAMES`.
    """
    return os.path.join(user_uploads_dir(user_id=user_id), filename)


def attachment_paths(*, user_id: str) -> dict:
    """The caller's résumé and cover letter, as paths that exist or `None`.

    Shape is unchanged from the `_get_attachment_paths()` helpers this replaces
    in `modules/mail/routers/apply.py` and `reapply.py` — which were
    byte-identical to each other, which is how the fixed path survived being
    "fixed" once.
    """
    paths: dict = {}
    for key, filename in CANONICAL_FILENAMES.items():
        path = user_file_path(filename, user_id=user_id)
        paths[key] = path if os.path.exists(path) else None
    return paths


def save_upload(content: bytes, filename: str, *, user_id: str) -> Optional[str]:
    """Store one uploaded document in the caller's directory.

    Preserves the pre-1.5d filing rules exactly: PDFs only, a name containing
    "resume"/"cv" becomes `resume.pdf`, one containing "cover" becomes
    `cover_letter.pdf`, any other PDF keeps its own name, and anything that is
    not a PDF is parsed for chunks but never written to disk.

    Returns the path written, or `None` if the upload was not stored.
    """
    directory = ensure_user_uploads_dir(user_id=user_id)

    name_lower = filename.lower()
    if not name_lower.endswith(".pdf"):
        return None

    if "resume" in name_lower or "cv" in name_lower:
        dest_name = RESUME_FILENAME
    elif "cover" in name_lower:
        dest_name = COVER_LETTER_FILENAME
    else:
        # The one branch where a *client-supplied* string becomes part of a
        # path. `os.path.basename` is load-bearing, not tidiness: `filename`
        # is `UploadFile.filename`, straight off the multipart header, and
        # `os.path.join(directory, "../<other user id>/resume.pdf")` resolves
        # cleanly into another user's directory — writing their résumé for
        # them, which the next /apply/confirm they run would then attach and
        # send. basename() collapses that to `resume.pdf` inside the caller's
        # own directory. (On Windows it strips both separators; on POSIX a
        # backslash is an ordinary character and stays a harmless filename.)
        dest_name = os.path.basename(filename)

    dest = os.path.join(directory, dest_name)
    with open(dest, "wb") as handle:
        handle.write(content)
    return dest
