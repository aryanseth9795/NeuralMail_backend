"""The writing-notes word cap.

`writing_notes` is injected verbatim into the prompt for every draft, so its
ceiling is a per-generation token cost rather than a storage concern. The cap
is enforced here *and* in the browser, which only works if both ends agree on
what a word is — so WORD_COUNT_FIXTURES below is the same table as the one in
frontend/lib/writingNotes.test.ts. If the two implementations ever drift, one
of the two suites fails instead of a user meeting a limit the UI told them
they had not reached.
"""

import pytest
from pydantic import ValidationError

from modules.auth.models import (
    WRITING_NOTES_MAX_WORDS,
    UpdateKeysRequest,
    count_words,
)

# Kept byte-identical to WORD_COUNT_FIXTURES in
# frontend/lib/writingNotes.test.ts.
WORD_COUNT_FIXTURES = [
    ("", 0),
    ("   ", 0),
    ("\n\t  \n", 0),
    ("one", 1),
    ("two words", 2),
    ("  leading and trailing  ", 3),
    ("multiple   internal    spaces", 3),
    ("line\nbreaks\ncount", 3),
    ("tabs\tcount\ttoo", 3),
    ("mixed \n\t whitespace \n runs", 3),
    ("punctuation, isn't a separator", 4),
    ("hyphenated-words count once", 3),
    ("em—dash joins", 2),
    ("trailing newline\n", 2),
    ("CJK 日本語 text", 3),
    ("emoji 🚀 counts", 3),
]


@pytest.mark.parametrize("text,expected", WORD_COUNT_FIXTURES)
def test_word_counting_matches_the_frontend(text, expected):
    assert count_words(text) == expected


def test_a_run_of_non_whitespace_is_one_word_however_long():
    """The rule is deliberately crude — what matters is that JavaScript
    agrees with it."""
    assert count_words("https://example.com/a/very/long/path?q=1") == 1


def test_ordinary_notes_are_accepted():
    request = UpdateKeysRequest(writing_notes="Lead with the internship, then side projects.")
    assert request.writing_notes == "Lead with the internship, then side projects."


def test_notes_are_no_longer_capped_at_2000_characters():
    """The previous cap was `max_length=2000`, which this replaces. Text that
    the old rule rejected on length alone must now go through."""
    text = "word " * 1000  # 5,000 characters, 1,000 words
    assert len(text) > 2000

    assert UpdateKeysRequest(writing_notes=text).writing_notes == text.strip()


def test_exactly_the_limit_is_accepted():
    text = " ".join(["word"] * WRITING_NOTES_MAX_WORDS)

    assert count_words(UpdateKeysRequest(writing_notes=text).writing_notes) == WRITING_NOTES_MAX_WORDS


def test_one_word_over_the_limit_is_rejected():
    text = " ".join(["word"] * (WRITING_NOTES_MAX_WORDS + 1))

    with pytest.raises(ValidationError) as caught:
        UpdateKeysRequest(writing_notes=text)

    message = str(caught.value)
    assert "10,000" in message and "10,001" in message


def test_the_limit_is_not_worked_around_by_whitespace():
    """Stripping happens before counting, so padding the field cannot buy
    extra words — and cannot cost any either."""
    text = "   " + " ".join(["word"] * WRITING_NOTES_MAX_WORDS) + "   \n\n"

    assert UpdateKeysRequest(writing_notes=text) is not None


def test_none_is_still_allowed():
    """Omitting the field entirely is how a partial update leaves it alone."""
    assert UpdateKeysRequest(writing_notes=None).writing_notes is None


def test_blank_still_clears_the_field():
    """A blank identity field means "clear this" — the word cap must not turn
    that into a validation error."""
    assert UpdateKeysRequest(writing_notes="   ").writing_notes == ""


def test_the_rejection_says_what_is_wrong_and_by_how_much():
    """A bare "invalid" would leave the user with a wall of text and no idea
    how much to cut."""
    text = " ".join(["word"] * (WRITING_NOTES_MAX_WORDS + 250))

    with pytest.raises(ValidationError) as caught:
        UpdateKeysRequest(writing_notes=text)

    message = str(caught.value)
    assert "words or fewer" in message
    assert "10,250" in message
