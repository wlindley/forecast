from __future__ import annotations

import json
import pathlib
from bisect import bisect_right
from typing import Any

from forecast_data import validate_5m_timestamp
from forecasting.boundaries.stores import ActiveForecasterEntry, ForecasterScheduleStore
from forecasting.canonical import CANONICAL_HORIZON_SECONDS, ScheduleRuleError, format_pacific_iso
from forecasting.models import require_aligned_span
from forecasting.sqlite_schema import (
    FORECASTING_SCHEMA_V1,
    ForecastingSchemaError,
    open_forecasting_db,
    read_forecasting_schema_version,
)

_V1_SELECT_COLS = (
    "effective_from_utc, forecaster_id, model_name, model_version, "
    "params_json, artifact_id, recorded_at_utc, reason"
)
_V2_SELECT_COLS = f"horizon_seconds, {_V1_SELECT_COLS}"
_V1_INSERT_SQL = f"INSERT INTO active_forecaster_schedule ({_V1_SELECT_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
_V2_INSERT_SQL = f"INSERT INTO active_forecaster_schedule ({_V2_SELECT_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"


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


def _row_to_entry(row: tuple[Any, ...], *, has_horizon_col: bool) -> ActiveForecasterEntry:
    offset = 1 if has_horizon_col else 0
    horizon = int(row[0]) if has_horizon_col else CANONICAL_HORIZON_SECONDS
    raw_params = json.loads(str(row[offset + 4]))
    if not isinstance(raw_params, dict):
        raise ValueError(f"Corrupt params_json in active_forecaster_schedule: {row[offset + 4]!r}")
    return ActiveForecasterEntry(
        effective_from_utc=int(row[offset]),
        forecaster_id=str(row[offset + 1]),
        model_name=str(row[offset + 2]),
        model_version=str(row[offset + 3]),
        params=tuple(raw_params.items()),
        artifact_id=None if row[offset + 5] is None else str(row[offset + 5]),
        recorded_at_utc=int(row[offset + 6]),
        reason=str(row[offset + 7]),
        horizon_seconds=horizon,
    )


class InMemoryForecasterScheduleStore(ForecasterScheduleStore):

    def __init__(self) -> None:
        self._entries: dict[int, list[ActiveForecasterEntry]] = {}
        self._timestamps: dict[int, list[int]] = {}

    def list_entries(self, *, horizon_seconds: int = CANONICAL_HORIZON_SECONDS) -> tuple[ActiveForecasterEntry, ...]:
        horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
        return tuple(self._entries.get(horizon, ()))

    def latest(self, *, horizon_seconds: int = CANONICAL_HORIZON_SECONDS) -> ActiveForecasterEntry | None:
        horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
        items = self._entries.get(horizon)
        return items[-1] if items else None

    def active_at(
        self, origin_utc: int, *, horizon_seconds: int = CANONICAL_HORIZON_SECONDS
    ) -> ActiveForecasterEntry | None:
        ts = validate_5m_timestamp(origin_utc)
        horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
        timestamps = self._timestamps.get(horizon)
        if not timestamps:
            return None
        idx = bisect_right(timestamps, ts) - 1
        return self._entries[horizon][idx] if idx >= 0 else None

    def append(self, entry: ActiveForecasterEntry) -> ActiveForecasterEntry:
        validated = _require_entry(entry)
        horizon = validated.horizon_seconds
        timestamps = self._timestamps.setdefault(horizon, [])
        latest_ts = timestamps[-1] if timestamps else None
        _check_monotonic(validated, latest_ts)
        self._entries.setdefault(horizon, []).append(validated)
        timestamps.append(validated.effective_from_utc)
        return validated


class SqliteForecasterScheduleStore(ForecasterScheduleStore):

    def __init__(self, db_path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(db_path)
        self._con = open_forecasting_db(self.path)
        self._schema_version = read_forecasting_schema_version(self._con)

    @property
    def schema_version(self) -> int:
        return self._schema_version

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> SqliteForecasterScheduleStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def list_entries(self, *, horizon_seconds: int = CANONICAL_HORIZON_SECONDS) -> tuple[ActiveForecasterEntry, ...]:
        horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
        if self._schema_version == FORECASTING_SCHEMA_V1:
            if horizon != CANONICAL_HORIZON_SECONDS:
                return ()
            rows = self._con.execute(
                f"SELECT {_V1_SELECT_COLS} FROM active_forecaster_schedule ORDER BY effective_from_utc ASC"
            ).fetchall()
            return tuple(_row_to_entry(r, has_horizon_col=False) for r in rows)
        rows = self._con.execute(
            f"SELECT {_V2_SELECT_COLS} FROM active_forecaster_schedule "
            "WHERE horizon_seconds = ? ORDER BY effective_from_utc ASC",
            (horizon,),
        ).fetchall()
        return tuple(_row_to_entry(r, has_horizon_col=True) for r in rows)

    def latest(self, *, horizon_seconds: int = CANONICAL_HORIZON_SECONDS) -> ActiveForecasterEntry | None:
        horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
        if self._schema_version == FORECASTING_SCHEMA_V1:
            if horizon != CANONICAL_HORIZON_SECONDS:
                return None
            row = self._con.execute(
                f"SELECT {_V1_SELECT_COLS} FROM active_forecaster_schedule ORDER BY effective_from_utc DESC LIMIT 1"
            ).fetchone()
            return None if row is None else _row_to_entry(row, has_horizon_col=False)
        row = self._con.execute(
            f"SELECT {_V2_SELECT_COLS} FROM active_forecaster_schedule "
            "WHERE horizon_seconds = ? ORDER BY effective_from_utc DESC LIMIT 1",
            (horizon,),
        ).fetchone()
        return None if row is None else _row_to_entry(row, has_horizon_col=True)

    def active_at(
        self, origin_utc: int, *, horizon_seconds: int = CANONICAL_HORIZON_SECONDS
    ) -> ActiveForecasterEntry | None:
        ts = validate_5m_timestamp(origin_utc)
        horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
        if self._schema_version == FORECASTING_SCHEMA_V1:
            if horizon != CANONICAL_HORIZON_SECONDS:
                return None
            row = self._con.execute(
                f"SELECT {_V1_SELECT_COLS} FROM active_forecaster_schedule "
                "WHERE effective_from_utc <= ? ORDER BY effective_from_utc DESC LIMIT 1",
                (ts,),
            ).fetchone()
            return None if row is None else _row_to_entry(row, has_horizon_col=False)
        row = self._con.execute(
            f"SELECT {_V2_SELECT_COLS} FROM active_forecaster_schedule "
            "WHERE horizon_seconds = ? AND effective_from_utc <= ? ORDER BY effective_from_utc DESC LIMIT 1",
            (horizon, ts),
        ).fetchone()
        return None if row is None else _row_to_entry(row, has_horizon_col=True)

    def _insert_entry(self, entry: ActiveForecasterEntry, params_json: str) -> None:
        base_vals = (
            entry.effective_from_utc, entry.forecaster_id, entry.model_name, entry.model_version,
            params_json, entry.artifact_id, entry.recorded_at_utc, entry.reason,
        )
        if self._schema_version == FORECASTING_SCHEMA_V1:
            row = self._con.execute("SELECT MAX(effective_from_utc) FROM active_forecaster_schedule").fetchone()
            _check_monotonic(entry, None if row is None or row[0] is None else int(row[0]))
            self._con.execute(_V1_INSERT_SQL, base_vals)
            return
        row = self._con.execute(
            "SELECT MAX(effective_from_utc) FROM active_forecaster_schedule WHERE horizon_seconds = ?",
            (entry.horizon_seconds,),
        ).fetchone()
        _check_monotonic(entry, None if row is None or row[0] is None else int(row[0]))
        self._con.execute(_V2_INSERT_SQL, (entry.horizon_seconds, *base_vals))

    def append(self, entry: ActiveForecasterEntry) -> ActiveForecasterEntry:
        validated = _require_entry(entry)
        if self._schema_version == FORECASTING_SCHEMA_V1 and validated.horizon_seconds != CANONICAL_HORIZON_SECONDS:
            raise ForecastingSchemaError(
                f"Cannot append schedule entry for horizon {validated.horizon_seconds}s on schema v1; "
                "run `python -m forecasting.cli migrate` first"
            )
        params_json = json.dumps(validated.params_dict, sort_keys=True, separators=(",", ":"))
        self._con.execute("BEGIN IMMEDIATE")
        try:
            self._insert_entry(validated, params_json)
            self._con.execute("COMMIT")
        except Exception:
            if self._con.in_transaction:
                self._con.execute("ROLLBACK")
            raise
        return validated
