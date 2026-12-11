"""In-memory and SQLite WAL implementations of `ForecasterScheduleStore`.

User docs:
    Construct `SqliteForecasterScheduleStore(db_path)` for durable append-only
    storage of Pacific-weekend active-forecaster transitions, or
    `InMemoryForecasterScheduleStore()` for fast zero-disk unit tests.

Maintainer docs:
    Depends on `forecast_data`, `forecasting.boundaries.stores`,
    `forecasting.canonical`, and `forecasting.sqlite_schema`. Both stores
    enforce identical append-only monotonicity (`ScheduleRuleError`); SQLite
    wraps `append()` in `BEGIN IMMEDIATE` to prevent concurrent append races.
"""
from __future__ import annotations

import json
import pathlib
from bisect import bisect_right
from typing import Any

from forecast_data import validate_5m_timestamp
from forecasting.boundaries.stores import ActiveForecasterEntry, ForecasterScheduleStore
from forecasting.canonical import ScheduleRuleError, format_pacific_iso
from forecasting.sqlite_schema import open_forecasting_db

_SELECT_COLS = (
    "effective_from_utc, forecaster_id, model_name, model_version, "
    "params_json, artifact_id, recorded_at_utc, reason"
)
_INSERT_SQL = (
    f"INSERT INTO active_forecaster_schedule ({_SELECT_COLS}) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)


def _require_entry(entry: object) -> ActiveForecasterEntry:
    if not isinstance(entry, ActiveForecasterEntry):
        raise TypeError(f"entry must be ActiveForecasterEntry, got {type(entry).__name__}")
    return entry


def _check_monotonic(entry: ActiveForecasterEntry, latest_ts: int | None) -> None:
    if latest_ts is not None and entry.effective_from_utc <= latest_ts:
        raise ScheduleRuleError(
            f"effective_from_utc ({format_pacific_iso(entry.effective_from_utc)}) "
            f"must be strictly after latest schedule entry ({format_pacific_iso(latest_ts)})"
        )


def _row_to_entry(row: tuple[Any, ...]) -> ActiveForecasterEntry:
    raw_params = json.loads(str(row[4]))
    if not isinstance(raw_params, dict):
        raise ValueError(f"Corrupt params_json in active_forecaster_schedule: {row[4]!r}")
    return ActiveForecasterEntry(
        effective_from_utc=int(row[0]),
        forecaster_id=str(row[1]),
        model_name=str(row[2]),
        model_version=str(row[3]),
        params=tuple(raw_params.items()),
        artifact_id=None if row[5] is None else str(row[5]),
        recorded_at_utc=int(row[6]),
        reason=str(row[7]),
    )


class InMemoryForecasterScheduleStore(ForecasterScheduleStore):
    """Zero-disk append-only `ForecasterScheduleStore` backed by an ordered list."""

    def __init__(self) -> None:
        self._entries: list[ActiveForecasterEntry] = []
        self._timestamps: list[int] = []

    def list_entries(self) -> tuple[ActiveForecasterEntry, ...]:
        return tuple(self._entries)

    def latest(self) -> ActiveForecasterEntry | None:
        return self._entries[-1] if self._entries else None

    def active_at(self, origin_utc: int) -> ActiveForecasterEntry | None:
        ts = validate_5m_timestamp(origin_utc)
        idx = bisect_right(self._timestamps, ts) - 1
        return self._entries[idx] if idx >= 0 else None

    def append(self, entry: ActiveForecasterEntry) -> ActiveForecasterEntry:
        validated = _require_entry(entry)
        latest_ts = self._timestamps[-1] if self._timestamps else None
        _check_monotonic(validated, latest_ts)
        self._entries.append(validated)
        self._timestamps.append(validated.effective_from_utc)
        return validated


class SqliteForecasterScheduleStore(ForecasterScheduleStore):
    """Durable SQLite WAL `ForecasterScheduleStore` sharing `forecasting.sqlite`."""

    def __init__(self, db_path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(db_path)
        self._con = open_forecasting_db(self.path)

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> SqliteForecasterScheduleStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def list_entries(self) -> tuple[ActiveForecasterEntry, ...]:
        rows = self._con.execute(
            f"SELECT {_SELECT_COLS} FROM active_forecaster_schedule ORDER BY effective_from_utc ASC"
        ).fetchall()
        return tuple(_row_to_entry(r) for r in rows)

    def latest(self) -> ActiveForecasterEntry | None:
        row = self._con.execute(
            f"SELECT {_SELECT_COLS} FROM active_forecaster_schedule ORDER BY effective_from_utc DESC LIMIT 1"
        ).fetchone()
        return None if row is None else _row_to_entry(row)

    def active_at(self, origin_utc: int) -> ActiveForecasterEntry | None:
        ts = validate_5m_timestamp(origin_utc)
        row = self._con.execute(
            f"SELECT {_SELECT_COLS} FROM active_forecaster_schedule "
            "WHERE effective_from_utc <= ? ORDER BY effective_from_utc DESC LIMIT 1",
            (ts,),
        ).fetchone()
        return None if row is None else _row_to_entry(row)

    def append(self, entry: ActiveForecasterEntry) -> ActiveForecasterEntry:
        validated = _require_entry(entry)
        params_json = json.dumps(validated.params_dict, sort_keys=True, separators=(",", ":"))
        self._con.execute("BEGIN IMMEDIATE")
        try:
            row = self._con.execute("SELECT MAX(effective_from_utc) FROM active_forecaster_schedule").fetchone()
            latest_ts = None if row is None or row[0] is None else int(row[0])
            _check_monotonic(validated, latest_ts)
            self._con.execute(
                _INSERT_SQL,
                (
                    validated.effective_from_utc, validated.forecaster_id,
                    validated.model_name, validated.model_version,
                    params_json, validated.artifact_id,
                    validated.recorded_at_utc, validated.reason,
                ),
            )
            self._con.execute("COMMIT")
        except Exception:
            if self._con.in_transaction:
                self._con.execute("ROLLBACK")
            raise
        return validated
