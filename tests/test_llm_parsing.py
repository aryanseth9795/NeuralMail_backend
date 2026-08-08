"""Characterization tests for shared.llm._parse_json_response.

These tests pin the behaviour of `shared.llm._parse_json_response`. They were
written as characterization tests for Task 1.3, which replaced the Gemini SDK
underneath this function and so changed the shape of text it receives; they
are the regression net proving that migration did not change parsing
behaviour. Every one of them passed unmodified across the SDK swap.

One thing is deliberately documented here rather than "fixed":
  - The function is annotated `-> dict` but a JSON array input returns a
    `list` (see test_clean_json_array_returns_list_not_dict).

Two oddities were originally pinned here as current behaviour and have since
been fixed, both in the same salvage path: when `[` preceded `{`, a failing
array salvage aborted the whole attempt instead of falling through to the
object salvage, so a valid `{...}` later in the same text was discarded. The
array salvage can fail two ways — no closing `]` at all, or a `]` that exists
but bounds something that isn't JSON — and both now fall through. Those tests
assert the fixed behaviour and are named for it (see
test_unclosed_array_falls_through_to_object_salvage and
test_closed_but_invalid_array_falls_through_to_object_salvage), which is a
characterization test doing exactly its job.

The reverse direction is NOT symmetric and that is deliberate: a failing
object salvage does not fall through to an array salvage. See the comment in
`shared/llm.py:_parse_json_response` for why.

See .superpowers/sdd/roadmap/task-1.0-report.md for the full write-up of
behavioural oddities found while writing these tests, and
task-1.3-report.md for the salvage fixes.

Note on import safety: importing `shared.llm` does not require a Gemini API
key. Its SDK import (`from google import genai`) is inert, no client is built
at module scope, and settings are only read lazily inside the functions this
test file never calls; `SharedSettings.gemini_api_key` also defaults to `""`.
Every test in this file collecting and running at all is itself evidence of
this: if import required a key, collection would fail before any test could
run.
"""

import json

import pytest

from shared.llm import _parse_json_response


# ---------------------------------------------------------------------------
# Happy paths (cases 1-3)
# ---------------------------------------------------------------------------


def test_clean_json_object():
    """Case 1: a clean JSON object parses straight through."""
    result = _parse_json_response('{"a": 1}')
    assert result == {"a": 1}


def test_clean_json_array_returns_list_not_dict():
    """Case 2: a clean JSON array parses straight through too.

    The function is annotated `-> dict`, but json.loads on a top-level array
    returns a `list`, and this function returns that value unchanged. The
    annotation does not match reality for array inputs. This is a real
    behavioural fact of the current code, pinned here as-is.
    """
    result = _parse_json_response("[1, 2, 3]")
    assert result == [1, 2, 3]
    assert isinstance(result, list)


def test_surrounding_whitespace_is_stripped():
    """Case 3: leading/trailing whitespace and newlines don't break parsing."""
    result = _parse_json_response('  \n\n {"a": 1} \n\n  ')
    assert result == {"a": 1}


# ---------------------------------------------------------------------------
# Fence handling: the regex branch, code_block_match found (cases 4-6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('```json\n{"a": 1}\n```', id="json_tagged_fence"),
        pytest.param('```\n{"a": 1}\n```', id="bare_fence_no_json_tag"),
        pytest.param(
            'Here you go:\n```json\n{"a": 1}\n```\nHope that helps!',
            id="prose_before_and_after_fence",
        ),
    ],
)
def test_fenced_object_is_extracted(text):
    """Cases 4, 5, 6: fenced object (json-tagged, bare, and with surrounding
    prose) is matched by the `re.search` regex branch and parses to the
    object inside the fence, ignoring any prose outside it."""
    result = _parse_json_response(text)
    assert result == {"a": 1}


def test_two_fenced_json_blocks_first_one_wins():
    """Case 7: with two fenced blocks, the non-greedy regex `` ```(?:json)?(.*?)``` ``
    stops at the FIRST closing fence, so only the first block's content is
    parsed. The second block is never seen."""
    text = '```json\n{"a": 1}\n```\nSome text\n```json\n{"b": 2}\n```'
    result = _parse_json_response(text)
    assert result == {"a": 1}


# ---------------------------------------------------------------------------
# Unclosed-fence handling: the else branch (cases 8-9)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('```json\n{"a": 1}', id="unclosed_json_tagged_fence"),
        pytest.param('```\n{"a": 1}', id="unclosed_bare_fence"),
    ],
)
def test_unclosed_fence_is_stripped_by_else_branch(text):
    """Cases 8, 9: a fence with no closing ``` doesn't match the regex (it
    requires both an opening and closing ```), so control falls into the
    `else` branch, which strips a leading ```json or ``` (and a trailing ```
    if present, which it isn't here) via plain string slicing."""
    result = _parse_json_response(text)
    assert result == {"a": 1}


# ---------------------------------------------------------------------------
# Salvage branches: array/object extraction after json.loads fails (cases 10-13)
# ---------------------------------------------------------------------------


def test_prose_wrapped_object_no_fence_is_salvaged():
    """Case 10: no fence at all, but a `{...}` is embedded in prose. The
    initial json.loads fails, then the object-salvage branch (elif,
    lines 53-56) finds '{' and '}' and extracts the substring between them."""
    result = _parse_json_response('Here is the result: {"a": 1} — let me know!')
    assert result == {"a": 1}


def test_prose_wrapped_array_no_fence_is_salvaged():
    """Case 11: no fence at all, but a `[...]` is embedded in prose. The
    initial json.loads fails, then the array-salvage branch (if, lines 49-52)
    finds '[' and ']' and extracts the substring between them."""
    result = _parse_json_response("Found these: [1, 2, 3] total.")
    assert result == [1, 2, 3]


def test_array_before_object_takes_array_salvage_branch():
    """Case 12 (ordering 1 of 2): when '[' appears before '{' in the text,
    start_idx < start_obj_idx, so the `if` branch (array salvage) is taken
    and wins, even though a complete '{...}' is also present later."""
    text = 'prefix [1,2,3] then {"a":1} end'
    result = _parse_json_response(text)
    assert result == [1, 2, 3]


def test_object_before_array_takes_object_salvage_branch():
    """Case 12 (ordering 2 of 2): when '{' appears before '[' in the text,
    start_obj_idx < start_idx, so the `if` condition
    (start_idx < start_obj_idx) is False and the `elif` (object salvage) is
    taken instead, even though a complete '[...]' is also present later."""
    text = 'prefix {"a":1} then [1,2,3] end'
    result = _parse_json_response(text)
    assert result == {"a": 1}


def test_unclosed_array_falls_through_to_object_salvage():
    """Case 13 -- the bug the brief flagged, now fixed.

    Input has '[' before '{', so the array-salvage branch is entered
    (start_idx != -1 and start_idx < start_obj_idx). Inside it, end_idx =
    text.rfind(']') is -1 because there's no closing ']' anywhere in the
    text, so the nested `if end_idx != -1` is False and nothing is returned.

    This USED to be an if/elif chain, which meant the object-salvage branch
    was skipped entirely -- never even evaluated -- and the original
    (unhelpful, position 0) JSONDecodeError from the whole raw string was
    re-raised, silently discarding the complete, valid '{"a":1}' sitting
    later in the same text. One stray unmatched bracket in model prose
    defeated object salvage completely.

    The two salvage attempts are now independent, so a failed array salvage
    falls through to the object salvage instead of aborting. The original
    error is re-raised when neither salvage had anything to try (see
    test_unparseable_input_raises_json_decode_error, still red-lining that
    path).

    This covers the FIRST of the two ways the array attempt can fail (no
    closing ']' at all). See
    test_closed_but_invalid_array_falls_through_to_object_salvage for the
    second, which is the commoner one in practice.
    """
    text = 'prefix [1,2,3 then {"a":1} end'
    assert _parse_json_response(text) == {"a": 1}


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            'Options [a, b] and the result is {"role":"dev"}',
            id="bracketed_prose_list_before_object",
        ),
        pytest.param(
            'Choose one of [Python, Java]. Result: {"role":"dev"}',
            id="enumerated_options_before_object",
        ),
        pytest.param(
            'Pick [A] or [B]. Answer: {"x": 1}',
            id="two_closed_brackets_before_object",
        ),
    ],
)
def test_closed_but_invalid_array_falls_through_to_object_salvage(text):
    """Case 13b -- the array attempt's OTHER failure mode.

    '[' precedes '{', so the array branch is entered, and this time
    text.rfind(']') does find a closing bracket -- so `if end_idx != -1` is
    True and json.loads actually runs on the span. The span is prose, not
    JSON ('[a, b]', '[Python, Java]', '[A] or [B]'), so json.loads raises a
    NEW JSONDecodeError.

    That new error is not the `e` being handled, so an unguarded json.loads
    lets it escape the `except json.JSONDecodeError as e:` block entirely --
    skipping object salvage exactly like the old if/elif chain did, and
    reporting a position inside the array substring (char 1) rather than
    anything about the response. Strictly more misleading than the original
    error it replaced.

    This shape is the likelier of the two in practice: a model enumerating
    options in prose normally does close its bracket. Guarding the array
    attempt's json.loads makes both failure modes fall through to object
    salvage, so the valid trailing object is recovered.
    """
    assert _parse_json_response(text) == json.loads(text[text.index("{"):])


# ---------------------------------------------------------------------------
# Failure modes (cases 14-16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "This is just some prose with no json at all.",
            id="plain_prose_no_json",
        ),
        pytest.param("", id="empty_string"),
        pytest.param("{a: 1, b: }", id="malformed_json_no_salvage_possible"),
    ],
)
def test_unparseable_input_raises_json_decode_error(text):
    """Cases 14, 15, 16: prose with no JSON markers at all, an empty string,
    and malformed JSON that salvage can't rescue (the salvage substring is
    the same malformed text and fails to parse again) all propagate a
    json.JSONDecodeError to the caller."""
    with pytest.raises(json.JSONDecodeError):
        _parse_json_response(text)
