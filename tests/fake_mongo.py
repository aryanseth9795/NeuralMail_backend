"""In-memory stand-in for the Motor database `shared.mongodb.get_db()` returns.

Not a test module (pytest won't collect it) — a helper shared by
test_mongodb_scoping.py and the two-user isolation tests
(test_jobs_isolation.py, test_gform_isolation.py, test_scraper_isolation.py).
It does two jobs, and deliberately does them in one object:

1. It **records** every operation (collection, kind, filter / written document
   / aggregate pipeline) so the systematic scoping test can assert the
   invariant this task exists to protect — every query filters on `user_id`,
   every insert stamps it, and no update `$set`s it to somebody else — with no
   MongoDB anywhere. "Written document" covers both shapes: the document an
   insert stores, and the `$set` body an update applies. An update records
   *both* a filter and a document, because it has two independent ways to get
   the owner wrong.
2. It **actually evaluates** those filters against stored documents, so the
   two-user isolation test can drive the real HTTP routes end to end and
   observe that user A genuinely cannot reach user B's rows. A pure recorder
   would happily pass even with the `user_id` filter deleted, because nothing
   would be doing the filtering; a pure matcher couldn't prove a *new*
   function scopes its query. Both halves are needed.

Query support is exactly the subset shared/mongodb.py and modules/auth/store.py
use: equality, `$gte` / `$lte` / `$regex` / `$options` / `$exists`, `$or`,
`sort`/`skip`/`limit`, and `$match` / `$group` / `$sort` / `$limit` aggregate
stages. Inside `$group`, `_id` may be a field reference or a `$dateToString`,
and an accumulator may be `{"$sum": 1}` or `{"$sum": <expression>}` over the
small expression language in `_eval_expression` (`$cond`, `$in`, field refs) —
that is what `get_application_analytics`'s daily-series pipeline needs.
Anything else raises `UnsupportedQuery` rather than being ignored — a fake
that silently skips an operator it doesn't understand is a fake that turns
scoping tests green for the wrong reason.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from bson import ObjectId


class UnsupportedQuery(Exception):
    """The fake was handed a query operator it does not implement. Raised
    loudly on purpose: silently treating an unknown operator as "matches
    everything" (or "matches nothing") would make a test's result meaningless."""


# ── Query evaluation ──


def _comparable(value: Any) -> Any:
    """Model MongoDB's own comparison semantics for datetimes.

    BSON stores a datetime as a UTC instant with no zone, and the server
    compares instants — so a naive datetime in a query (which
    modules/mail/routers/reapply.py produces, via datetime.strptime) and an
    aware one in a document (which shared/mongodb.py writes, via
    datetime.now(timezone.utc)) compare fine against a real Mongo, while
    comparing them directly in Python raises TypeError. Treat naive as UTC so
    this fake agrees with the database it stands in for, rather than failing
    tests over a client-side artifact.

    (The underlying naive/aware mismatch is real and already logged: the
    shared Motor client is built without tz_aware=True, so datetimes read back
    from every collection here come back naive. Out of scope for Task 1.5a.)
    """
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _match_value(actual: Any, condition: Any) -> bool:
    if isinstance(condition, dict) and any(k.startswith("$") for k in condition):
        for op, operand in condition.items():
            if op == "$options":
                continue  # consumed by $regex below
            elif op == "$gte":
                if actual is None or not _comparable(actual) >= _comparable(operand):
                    return False
            elif op == "$lte":
                if actual is None or not _comparable(actual) <= _comparable(operand):
                    return False
            elif op == "$regex":
                flags = re.IGNORECASE if "i" in (condition.get("$options") or "") else 0
                if actual is None or re.search(operand, str(actual), flags) is None:
                    return False
            elif op == "$exists":
                if (actual is not None) != bool(operand):
                    return False
            else:
                raise UnsupportedQuery(f"query operator {op!r} is not implemented by the fake")
        return True
    return actual == condition


def _match(doc: dict, query: dict) -> bool:
    """Top-level keys are ANDed, which is what makes the `user_id` filter
    actually restrictive here — exactly as MongoDB treats them."""
    for key, condition in query.items():
        if key == "$or":
            if not any(_match(doc, sub) for sub in condition):
                return False
        elif key.startswith("$"):
            raise UnsupportedQuery(f"top-level operator {key!r} is not implemented by the fake")
        elif not _match_value(doc.get(key), condition):
            return False
    return True


def _sort_key(field_name: str):
    # None sorts last in either direction rather than raising when a document
    # is missing the sort field entirely; _comparable keeps a mix of naive and
    # aware datetimes sortable, for the same reason it keeps them comparable.
    return lambda doc: (doc.get(field_name) is None, _comparable(doc.get(field_name)))


# ── Result objects (the attributes shared/mongodb.py reads) ──


@dataclass
class InsertOneResult:
    inserted_id: Any


@dataclass
class InsertManyResult:
    inserted_ids: list


@dataclass
class UpdateResult:
    matched_count: int
    modified_count: int


@dataclass
class DeleteResult:
    deleted_count: int


@dataclass
class Operation:
    """One recorded database call.

    `filter` and `document` are not mutually exclusive. An insert has only a
    document; a read or delete has only a filter; an **update has both** — the
    filter that selects the row and the `$set` body that rewrites it. Code
    reading these back must therefore branch on `kind`, not on which field
    happens to be None (see test_mongodb_scoping._assert_operation_is_scoped).
    """

    collection: str
    kind: str
    filter: Optional[dict] = None
    document: Optional[dict] = None
    pipeline: Optional[list] = None


class _AsyncIterator:
    def __init__(self, docs):
        self._it = iter(docs)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


class _Cursor:
    """What `collection.find(...)` returns: chainable sort/skip/limit, then
    async iteration — the same shape Motor's cursor exposes."""

    def __init__(self, docs):
        self._docs = list(docs)
        self._skip = 0
        self._limit: Optional[int] = None

    def sort(self, key, direction: int = 1):
        """Motor accepts either `sort("field", -1)` or `sort([(f, d), …])`.

        The list form is applied least-significant key first, which is how a
        stable sort composes into a multi-key ordering — reversing that would
        make the tie-breaker the primary sort and hide exactly the paging bug
        the tie-breaker exists to prevent.
        """
        if isinstance(key, str):
            self._docs.sort(key=_sort_key(key), reverse=direction < 0)
            return self

        for field, field_direction in reversed(list(key)):
            self._docs.sort(key=_sort_key(field), reverse=field_direction < 0)
        return self

    def skip(self, n: int):
        self._skip = n
        return self

    def limit(self, n: int):
        self._limit = n
        return self

    def __aiter__(self):
        docs = self._docs[self._skip:]
        if self._limit is not None:
            docs = docs[: self._limit]
        return _AsyncIterator(docs)


class FakeCollection:
    def __init__(self, name: str, database: "FakeDatabase"):
        self.name = name
        self._database = database
        self.documents: list[dict] = []

    def _store(self, document: dict, kind: str) -> dict:
        """Insert one document the way PyMongo/Motor really do it.

        The generated `_id` is written into the **caller's** dict, in place,
        because that is what the driver does — and it is a trap with teeth:
        an ObjectId has no JSON encoder, so a writer that hands its inserted
        dicts back to a route (shared/mongodb.py:save_scraped_jobs does
        exactly that) breaks serialization unless it inserts copies. A fake
        that quietly copied first would let that bug through green.

        What gets *stored* is a copy, matching the server actually holding
        its own document rather than a live reference to the client's.
        """
        if "_id" not in document:
            document["_id"] = ObjectId()
        stored = dict(document)
        self._database._record(Operation(self.name, kind, document=stored))
        self.documents.append(stored)
        return stored

    async def insert_one(self, document: dict):
        return InsertOneResult(self._store(document, "insert_one")["_id"])

    async def insert_many(self, documents: list, ordered: bool = True):
        # One recorded Operation per document, not per call: the scoping
        # sweep asserts on `operation.document`, and a batch insert whose
        # third row is unowned must fail it just as loudly as a single one.
        return InsertManyResult([self._store(doc, "insert_many")["_id"] for doc in documents])

    async def find_one(self, filter: dict):
        self._database._record(Operation(self.name, "find_one", filter=filter))
        for doc in self.documents:
            if _match(doc, filter):
                return dict(doc)
        return None

    def find(self, filter: dict):
        self._database._record(Operation(self.name, "find", filter=filter))
        return _Cursor(dict(d) for d in self.documents if _match(d, filter))

    async def count_documents(self, filter: dict) -> int:
        self._database._record(Operation(self.name, "count_documents", filter=filter))
        return sum(1 for d in self.documents if _match(d, filter))

    async def update_one(self, filter: dict, update: dict):
        unsupported = set(update) - {"$set"}
        if unsupported:
            raise UnsupportedQuery(f"update operators {sorted(unsupported)} are not implemented")
        changes = update.get("$set") or {}
        # Both halves are recorded, and the `document=` half is the one this
        # call used to drop on the floor. An update has *two* places the owner
        # can go wrong — a filter that reaches another user's row, and a `$set`
        # that hands one of your own rows away — and recording only the filter
        # made the second invisible to every layer of test_mongodb_scoping.py.
        # No current writer `$set`s anything but named fields, so nothing was
        # wrong; but a future `update_x(payload, *, user_id)` doing
        # `{"$set": {**payload}}` would have passed the whole sweep while
        # letting a payload `user_id` reassign the row.
        self._database._record(
            Operation(self.name, "update_one", filter=filter, document=dict(changes))
        )
        for doc in self.documents:
            if _match(doc, filter):
                modified = _apply_set(doc, changes)
                return UpdateResult(matched_count=1, modified_count=1 if modified else 0)
        return UpdateResult(matched_count=0, modified_count=0)

    async def delete_one(self, filter: dict):
        self._database._record(Operation(self.name, "delete_one", filter=filter))
        for index, doc in enumerate(self.documents):
            if _match(doc, filter):
                del self.documents[index]
                return DeleteResult(deleted_count=1)
        return DeleteResult(deleted_count=0)

    def aggregate(self, pipeline: list):
        self._database._record(Operation(self.name, "aggregate", pipeline=pipeline))
        docs = [dict(d) for d in self.documents]
        for stage in pipeline:
            if len(stage) != 1:
                raise UnsupportedQuery(f"aggregate stage {stage!r} must have exactly one operator")
            (op, spec), = stage.items()
            if op == "$match":
                docs = [d for d in docs if _match(d, spec)]
            elif op == "$group":
                docs = _group(docs, spec)
            elif op == "$sort":
                for name, direction in reversed(list(spec.items())):
                    docs.sort(key=_sort_key(name), reverse=direction < 0)
            elif op == "$limit":
                if not isinstance(spec, int) or spec < 0:
                    raise UnsupportedQuery(f"$limit {spec!r} must be a non-negative int")
                docs = docs[:spec]
            else:
                raise UnsupportedQuery(f"aggregate stage {op!r} is not implemented by the fake")
        return _AsyncIterator(docs)


def _apply_set(doc: dict, changes: dict) -> bool:
    """Apply a `$set` the way MongoDB does — including dotted paths.

    `doc.update(changes)` was wrong for exactly one writer, and wrong
    silently: `modules/auth/store.py::update_user_settings` `$set`s
    `settings.<field>` (dotted, deliberately, so a partial key update cannot
    clobber the sibling fields a whole-subdocument replace would). Real Mongo
    descends into `settings` and writes the leaf; a flat `dict.update` created
    a *top-level key literally named* `"settings.resend_api_key"` and left
    `settings` untouched. Any test reading a key back after writing it through
    the real store would therefore see None — the write appearing to succeed
    and then vanishing, which is the worst possible failure mode for a fake.

    Returns whether anything actually changed, for `modified_count`.
    """
    modified = False
    for path, value in changes.items():
        target = doc
        *parents, leaf = path.split(".")
        for name in parents:
            child = target.get(name)
            if not isinstance(child, dict):
                child = {}
                target[name] = child
            target = child
        if target.get(leaf) != value:
            modified = True
        target[leaf] = value
    return modified


# Mongo's $dateToString format tokens, restricted to the ones actually used.
# They happen to be spelled identically in strftime, which is exactly why the
# set is allow-listed rather than passed through: a token that means something
# different in the two dialects (%j, %U, ...) would silently produce a
# plausible wrong string instead of an error.
_SUPPORTED_DATE_TOKENS = ("%Y", "%m", "%d")


def _eval_expression(doc: dict, expr: Any) -> Any:
    """Evaluate one aggregation *expression* against a document.

    Distinct from `_match`, which evaluates a query *filter*: `$in` means
    "field is one of these" in a filter and "this value is in that array" in an
    expression, and the two contexts do not share an implementation in
    MongoDB either.

    Supports field references (`"$status"`), literals, `$dateToString`,
    `$cond`, and `$in` — the subset `get_application_analytics` uses. Anything
    else raises, per this module's contract.
    """
    if isinstance(expr, str) and expr.startswith("$"):
        return doc.get(expr[1:])
    if not isinstance(expr, dict):
        return expr
    if len(expr) != 1:
        raise UnsupportedQuery(f"expression {expr!r} must have exactly one operator")
    (op, spec), = expr.items()

    if op == "$dateToString":
        value = _eval_expression(doc, spec["date"])
        if not isinstance(value, datetime):
            raise UnsupportedQuery(f"$dateToString got {value!r}, which is not a datetime")
        fmt = spec["format"]
        leftover = fmt
        for token in _SUPPORTED_DATE_TOKENS:
            leftover = leftover.replace(token, "")
        if "%" in leftover:
            raise UnsupportedQuery(f"$dateToString format {fmt!r} uses an unsupported token")
        return value.strftime(fmt)

    if op == "$cond":
        if not (isinstance(spec, list) and len(spec) == 3):
            raise UnsupportedQuery("$cond is only implemented in its 3-element array form")
        condition, when_true, when_false = spec
        chosen = when_true if _eval_expression(doc, condition) else when_false
        return _eval_expression(doc, chosen)

    if op == "$in":
        if not (isinstance(spec, list) and len(spec) == 2):
            raise UnsupportedQuery("$in as an expression takes exactly [value, array]")
        needle, haystack = spec
        return _eval_expression(doc, needle) in _eval_expression(doc, haystack)

    raise UnsupportedQuery(f"expression operator {op!r} is not implemented by the fake")


def _group(docs: list[dict], spec: dict) -> list[dict]:
    key_expression = spec.get("_id")
    buckets: dict = {}
    for doc in docs:
        key = _eval_expression(doc, key_expression)
        bucket = buckets.setdefault(key, {"_id": key})
        for output, accumulator in spec.items():
            if output == "_id":
                continue
            if not (isinstance(accumulator, dict) and set(accumulator) == {"$sum"}):
                raise UnsupportedQuery(
                    f"$group accumulator {accumulator!r} is not implemented by the fake"
                )
            addend = _eval_expression(doc, accumulator["$sum"])
            if not isinstance(addend, (int, float)):
                raise UnsupportedQuery(f"$sum got {addend!r}, which is not a number")
            bucket[output] = bucket.get(output, 0) + addend
    return list(buckets.values())


@dataclass
class FakeDatabase:
    """Attribute access mints collections on demand (`db.applications`,
    `db.batches`, `db.users`, ...), matching how shared/mongodb.py reaches
    them."""

    operations: list[Operation] = field(default_factory=list)
    _collections: dict = field(default_factory=dict)

    def _record(self, operation: Operation) -> None:
        self.operations.append(operation)

    def collection(self, name: str) -> FakeCollection:
        if name not in self._collections:
            self._collections[name] = FakeCollection(name, self)
        return self._collections[name]

    def __getattr__(self, name: str) -> FakeCollection:
        # Only reached for names not already set on the instance/class, so
        # `operations`, `_collections` and the methods above are unaffected.
        if name.startswith("_"):
            raise AttributeError(name)
        return self.collection(name)


def install_fake_db(monkeypatch, *extra_modules) -> FakeDatabase:
    """Point `shared.mongodb.get_db` (and any module that imported `get_db`
    by value) at a fresh FakeDatabase.

    `extra_modules` exists because of a real gotcha: `modules/auth/store.py`
    does `from shared.mongodb import get_db`, which binds the *function
    object* into that module's namespace at import time. Patching
    `shared.mongodb.get_db` alone would leave the auth store still talking to
    the real Motor client. Pass any such module here.
    """
    from shared import mongodb

    fake = FakeDatabase()
    monkeypatch.setattr(mongodb, "get_db", lambda: fake)
    for module in extra_modules:
        monkeypatch.setattr(module, "get_db", lambda: fake)
    return fake
