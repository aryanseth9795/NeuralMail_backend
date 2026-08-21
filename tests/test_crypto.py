"""Pure unit tests for shared.crypto — no DB, no HTTP, no network.

Mirrors the structure of tests/test_auth_service.py's empty-secret-guard
tests (see its `_EmptySecretSettings` class): shared/crypto.py's
`_get_fernet()` reads `get_shared_settings().encryption_key` through the
module-level `get_shared_settings` name it imported, so monkeypatching
`crypto.get_shared_settings` (not `shared.config.get_shared_settings`) is
what actually takes effect inside crypto.py's own calls.
"""

from cryptography.fernet import Fernet, InvalidToken
import pytest

from shared import crypto


# Stands in for the API key shared/crypto.py exists to encrypt. Deliberately
# not in Google's key format — this was a live Gemini key until 2026-08-21,
# and a placeholder that merely *looks* like one still trips secret scanners.
PLAINTEXT = "gemini-test-key-not-a-real-credential"


# ── Round trip ──


def test_encrypt_decrypt_round_trips():
    token = crypto.encrypt(PLAINTEXT)
    assert crypto.decrypt(token) == PLAINTEXT


def test_encrypt_returns_ascii_str_not_bytes():
    token = crypto.encrypt(PLAINTEXT)
    assert isinstance(token, str)
    token.encode("ascii")  # must not raise — Fernet tokens are ASCII


# ── Ciphertext doesn't look like (or equal) the plaintext ──


def test_ciphertext_differs_from_plaintext():
    token = crypto.encrypt(PLAINTEXT)
    assert token != PLAINTEXT
    assert PLAINTEXT not in token


def test_two_encryptions_of_the_same_value_differ():
    """Fernet embeds a timestamp and a random IV in every token, so
    encrypting the same plaintext twice must not produce the same
    ciphertext — even though both decrypt back to the same value."""
    token1 = crypto.encrypt(PLAINTEXT)
    token2 = crypto.encrypt(PLAINTEXT)

    assert token1 != token2
    assert crypto.decrypt(token1) == PLAINTEXT
    assert crypto.decrypt(token2) == PLAINTEXT


# ── Wrong key / tampered ciphertext must raise, never return garbage ──


def test_decrypting_a_token_produced_with_a_different_key_raises():
    other_key = Fernet.generate_key()
    token_from_other_key = Fernet(other_key).encrypt(PLAINTEXT.encode("utf-8")).decode("ascii")

    with pytest.raises(InvalidToken):
        crypto.decrypt(token_from_other_key)


def test_tampered_ciphertext_raises_rather_than_returning_garbage():
    token = crypto.encrypt(PLAINTEXT)
    # Flip a character somewhere in the middle of the token payload (not
    # the first/last chars, to avoid accidentally producing invalid
    # base64 that would raise a different, less interesting error).
    mid = len(token) // 2
    flipped_char = "A" if token[mid] != "A" else "B"
    tampered = token[:mid] + flipped_char + token[mid + 1 :]

    with pytest.raises(InvalidToken):
        crypto.decrypt(tampered)


# ── Empty encryption_key must raise, never silently proceed ──


class _EmptyKeySettings:
    encryption_key = ""


def test_empty_encryption_key_raises_on_encrypt(monkeypatch):
    monkeypatch.setattr(crypto, "get_shared_settings", lambda: _EmptyKeySettings())
    with pytest.raises(RuntimeError):
        crypto.encrypt(PLAINTEXT)


def test_empty_encryption_key_raises_on_decrypt(monkeypatch):
    token = crypto.encrypt(PLAINTEXT)  # encrypted with the real (configured) test key
    monkeypatch.setattr(crypto, "get_shared_settings", lambda: _EmptyKeySettings())
    with pytest.raises(RuntimeError):
        crypto.decrypt(token)
