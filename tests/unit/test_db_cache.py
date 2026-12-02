"""Tests for `postbound.db._cache` -- the offline (JSON file) persistence of `ResultCache`.

A `ResultCache` writes its content to the offline file when the process exits and reads it back when the next cache
for that file is created. JSON cannot represent the temporal and decimal values that database drivers return, so the
cache tags them while encoding (``{"$date": ...}``) and restores them while decoding. These tests drive that round trip
through the real `ResultCache` with a `FakeDatabase` behind it. The file lives in `tmp_path`, and the cache module's
`atexit` is replaced so that the test triggers the dump itself and no handler is left registered for the end of the
test run.

Not covered here: `ResultCache.create_cache` (process-global registry of caches) and the delegation of all other
`Database` methods to the wrapped database.
"""

from __future__ import annotations

import types
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from postbound.db import ResultCache, _cache
from postbound.db._db import ResultSet
from tests.doubles import FakeDatabase

QUERY = "SELECT * FROM r"

# -- fixtures -----------------------------------------------------------------------------------------------


@pytest.fixture
def exit_handlers(monkeypatch: pytest.MonkeyPatch) -> list[Callable[[], None]]:
    """Collects the handlers that the cache registers with `atexit` instead of registering them for real."""
    handlers: list[Callable[[], None]] = []
    monkeypatch.setattr(_cache, "atexit", types.SimpleNamespace(register=handlers.append))
    return handlers


def round_trip(rows: ResultSet, cache_file: Path, exit_handlers: list[Callable[[], None]]) -> Any:
    """Caches `rows` in `cache_file` and returns the raw result set that a new cache for the same file provides."""
    writer = ResultCache(FakeDatabase(results={"from r": rows}), offline_cache=cache_file)
    writer.execute_query(QUERY, raw=True)
    for handler in exit_handlers:  # simulates the end of the process
        handler()

    unscripted_db = FakeDatabase()  # strict: raises for any query, so the result must come from the file
    reader = ResultCache(unscripted_db, offline_cache=cache_file)
    loaded = reader.execute_query(QUERY, raw=True)

    assert unscripted_db.executed_queries == []
    return loaded


# -- offline cache round trip --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        datetime(2026, 12, 2, 8, 30, 15, 250),
        datetime(2026, 12, 2, 8, 30, tzinfo=UTC),
        date(2026, 12, 2),
        time(8, 30, 15),
        timedelta(days=1, seconds=5, microseconds=250),
        Decimal("12.3400"),
    ],
    ids=["datetime", "datetime-with-timezone", "date", "time", "timedelta", "decimal"],
)
def test_offline_cache_restores_tagged_values_with_their_exact_type(
    value: Any, tmp_path: Path, exit_handlers: list[Callable[[], None]]
) -> None:
    """JSON has no representation for these values, so the cache tags them when writing the file and must restore the
    original type when reading it. A `datetime` must not come back as a `date` (its base class), and a `Decimal` must
    keep its exact digits."""
    loaded = round_trip([(value,)], tmp_path / "cache.json", exit_handlers)

    restored = loaded[0][0]
    assert type(restored) is type(value)
    assert restored == value
    assert str(restored) == str(value)


def test_offline_cache_keeps_plain_json_values_unchanged(
    tmp_path: Path, exit_handlers: list[Callable[[], None]]
) -> None:
    rows = [(1, 2.5, "text", None, True), (2, -0.5, "", None, False)]

    loaded = round_trip(rows, tmp_path / "cache.json", exit_handlers)

    assert [list(row) for row in loaded] == [list(row) for row in rows]
    assert [[type(cell) for cell in row] for row in loaded] == [[type(cell) for cell in row] for row in rows]


def test_offline_cache_restores_tagged_values_next_to_plain_ones(
    tmp_path: Path, exit_handlers: list[Callable[[], None]]
) -> None:
    rows = [(1, date(2026, 12, 2), Decimal("0.1")), (2, date(2026, 12, 3), Decimal("0.2"))]

    loaded = round_trip(rows, tmp_path / "cache.json", exit_handlers)

    assert [list(row) for row in loaded] == [list(row) for row in rows]
