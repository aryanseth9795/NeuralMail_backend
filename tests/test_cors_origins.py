"""`ALLOWED_ORIGINS` moved out of a literal in main.py so a deployment can set
it, and the parsing is a `str` split rather than a pydantic `list[str]` field
on purpose — see the comment on the setting itself.

These construct `SharedSettings` directly rather than going through
`get_shared_settings()`, which is `@lru_cache()`d and would carry one test's
value into the next.
"""

import os
import subprocess
import sys
from pathlib import Path

from shared.config import SharedSettings


def test_the_default_is_the_local_development_pair():
    assert SharedSettings().allowed_origin_list() == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def test_a_comma_separated_value_is_split():
    settings = SharedSettings(
        allowed_origins="https://app.jobberai.aryantechie.in,https://www.app.jobberai.aryantechie.in"
    )
    assert settings.allowed_origin_list() == [
        "https://app.jobberai.aryantechie.in",
        "https://www.app.jobberai.aryantechie.in",
    ]


def test_surrounding_whitespace_is_stripped():
    """A .env written by a human has spaces after the commas."""
    settings = SharedSettings(allowed_origins=" https://a.example , https://b.example ")
    assert settings.allowed_origin_list() == ["https://a.example", "https://b.example"]


def test_an_empty_value_allows_no_browser_origins():
    """Not a crash and not a wildcard: the `chrome-extension://` rule in
    main.py is independent of this list, so an empty value is the legitimate
    way to say "same-origin only, plus the extension"."""
    assert SharedSettings(allowed_origins="").allowed_origin_list() == []
    assert SharedSettings(allowed_origins="   ,  ,").allowed_origin_list() == []


def test_main_reads_the_setting_rather_than_a_literal():
    """The regression this exists to prevent: someone re-inlining the
    localhost pair into main.py and quietly breaking every deployment.

    In a subprocess, with a value that is deliberately *not* the default.
    Both halves matter. Asserting `main.ALLOWED_ORIGINS ==
    SharedSettings().allowed_origin_list()` in-process passes against a
    hardcoded literal too, because the literal *is* the default — it cannot
    tell "reads the setting" from "happens to match it". And the value can
    only be injected before `main` is imported, which has already happened by
    the time any test runs, so a fresh interpreter is the honest way to do it.
    """
    environment = {**os.environ, "ALLOWED_ORIGINS": "https://from-the-environment.example"}

    result = subprocess.run(
        [sys.executable, "-c", "import main; print(main.ALLOWED_ORIGINS)"],
        cwd=Path(__file__).resolve().parent.parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['https://from-the-environment.example']"
