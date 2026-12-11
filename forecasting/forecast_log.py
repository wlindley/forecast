"""In-memory and SQLite WAL implementations of `ForecastLogStore`.

User docs:
    Construct `SqliteForecastLogStore(db_path)` for durable write-once storage
    of issued 5-minute forecasts (`INSERT OR IGNORE`), or
    `InMemoryForecastLogStore()` for fast zero-disk unit tests.

Maintainer docs:
    Depends on `forecast_common.validation`, `forecast_data`,
    `forecasting.boundaries.stores`, `forecasting.canonical`,
    `forecasting.models`, and `forecasting.sqlite_schema`. Both implementations
    enforce identical write-once immutability keyed by
    `(series_id, origin_utc, horizon_seconds, target_quantile)`.
"""
from __future__ import annotations

import pathlib
from collections.abc import Sequence
from operator import attrgetter
from typing import Any

from forecast_common.validation import require_non_empty_str
from forecast_data import validate_5m_timestamp
from forecasting.boundaries.stores import ForecastLogStore, IssuedForecastRecord
from forecasting.canonical import CANONICAL_HORIZON_SECONDS, CANONICAL_TARGET_QUANTILE
from forecasting.models import require_aligned_span, require_quantile
from forecasting.sqlite_schema import open_forecasting_db

_ForecastKey = tuple[str, int, int, float]
_SELECT_COLS = (
    "series_id, origin_utc, horizon_seconds, target_quantile, "
    "forecaster_id, model_name, model_version, predicted_kw, issued_at_utc, is_backfill"
)
_INSERT_SQL = (
    "INSERT OR IGNORE INTO issued_forecasts "
    "(series_id, origin_utc, horizon_seconds, target_quantile, target_utc, "
    "forecaster_id, model_name, model_version, predicted_kw, issued_at_utc, is_backfill) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def _validate_records(records: Sequence[IssuedForecastRecord]) -> tuple[IssuedForecastRecord, ...]:
    for rec in records:
        if not isinstance(rec, IssuedForecastRecord):
            raise TypeError(f"Expected IssuedForecastRecord, got {type(rec).__name__}")
    return tuple(records)


def _validate_range_query(
    series_id: str, start_utc: int, end_utc: int, horizon_seconds: int, target_quantile: float
) -> tuple[str, int, int, int, float]:
    sid = require_non_empty_str(series_id, "series_id", trimmed=True)
    start, end = validate_5m_timestamp(start_utc), validate_5m_timestamp(end_utc)
    if start > end:
        raise ValueError(f"start_utc ({start}) must be <= end_utc ({end})")
    return sid, start, end, require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False), require_quantile(target_quantile)


def _record_key(rec: IssuedForecastRecord) -> _ForecastKey:
    return (rec.series_id, rec.origin_utc, rec.horizon_seconds, rec.target_quantile)


def _row_to_record(row: tuple[Any, ...]) -> IssuedForecastRecord:
    return IssuedForecastRecord(
        series_id=str(row[0]), origin_utc=int(row[1]), horizon_seconds=int(row[2]),
        target_quantile=float(row[3]), forecaster_id=str(row[4]), model_name=str(row[5]),
        model_version=str(row[6]), predicted_kw=None if row[7] is None else float(row[7]),
        issued_at_utc=int(row[8]), is_backfill=bool(row[9]),
    )


class InMemoryForecastLogStore(ForecastLogStore):
    """Zero-disk write-once `ForecastLogStore` for unit tests and simulations."""

    def __init__(self) -> None:
        self._records: dict[_ForecastKey, IssuedForecastRecord] = {}

    def record_many(self, records: Sequence[IssuedForecastRecord]) -> int:
        inserted = 0
        for rec in _validate_records(records):
            key = _record_key(rec)
            if key not in self._records:
                self._records[key] = rec
                inserted += 1
        return inserted

    def existing_origins(
        self, series_id: str, start_origin_utc: int, end_origin_utc: int, *,
        horizon_seconds: int = CANONICAL_HORIZON_SECONDS, target_quantile: float = CANONICAL_TARGET_QUANTILE,
    ) -> frozenset[int]:
        sid, start, end, horizon, q = _validate_range_query(
            series_id, start_origin_utc, end_origin_utc, horizon_seconds, target_quantile
        )
        return frozenset(
            r.origin_utc for r in self._records.values()
            if r.series_id == sid and r.horizon_seconds == horizon and r.target_quantile == q
            and start <= r.origin_utc <= end
        )

    def read_by_target_range(
        self, series_id: str, start_target_utc: int, end_target_utc: int, *,
        horizon_seconds: int = CANONICAL_HORIZON_SECONDS, target_quantile: float = CANONICAL_TARGET_QUANTILE,
    ) -> tuple[IssuedForecastRecord, ...]:
        sid, start, end, horizon, q = _validate_range_query(
            series_id, start_target_utc, end_target_utc, horizon_seconds, target_quantile
        )
        matched = [
            r for r in self._records.values()
            if r.series_id == sid and r.horizon_seconds == horizon and r.target_quantile == q
            and start <= r.target_utc <= end
        ]
        matched.sort(key=attrgetter("target_utc"))
        return tuple(matched)

    def latest_origin_utc(self, series_id: str | None = None) -> int | None:
        sid = None if series_id is None else require_non_empty_str(series_id, "series_id", trimmed=True)
        origins = [r.origin_utc for r in self._records.values() if sid is None or r.series_id == sid]
        return max(origins) if origins else None


class SqliteForecastLogStore(ForecastLogStore):
    """Durable SQLite WAL write-once `ForecastLogStore` sharing `forecasting.sqlite`."""

    def __init__(self, db_path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(db_path)
        self._con = open_forecasting_db(self.path)

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> SqliteForecastLogStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def record_many(self, records: Sequence[IssuedForecastRecord]) -> int:
        validated = _validate_records(records)
        if not validated:
            return 0
        rows = [
            (
                r.series_id, r.origin_utc, r.horizon_seconds, r.target_quantile, r.target_utc,
                r.forecaster_id, r.model_name, r.model_version, r.predicted_kw,
                r.issued_at_utc, int(r.is_backfill),
            )
            for r in validated
        ]
        self._con.execute("BEGIN IMMEDIATE")
        try:
            before = self._con.total_changes
            self._con.executemany(_INSERT_SQL, rows)
            inserted = self._con.total_changes - before
            self._con.execute("COMMIT")
            return inserted
        except Exception:
            if self._con.in_transaction:
                self._con.execute("ROLLBACK")
            raise

    def existing_origins(
        self, series_id: str, start_origin_utc: int, end_origin_utc: int, *,
        horizon_seconds: int = CANONICAL_HORIZON_SECONDS, target_quantile: float = CANONICAL_TARGET_QUANTILE,
    ) -> frozenset[int]:
        sid, start, end, horizon, q = _validate_range_query(
            series_id, start_origin_utc, end_origin_utc, horizon_seconds, target_quantile
        )
        rows = self._con.execute(
            "SELECT origin_utc FROM issued_forecasts "
            "WHERE series_id = ? AND horizon_seconds = ? AND target_quantile = ? "
            "AND origin_utc >= ? AND origin_utc <= ?",
            (sid, horizon, q, start, end),
        ).fetchall()
        return frozenset(int(r[0]) for r in rows)

    def read_by_target_range(
        self, series_id: str, start_target_utc: int, end_target_utc: int, *,
        horizon_seconds: int = CANONICAL_HORIZON_SECONDS, target_quantile: float = CANONICAL_TARGET_QUANTILE,
    ) -> tuple[IssuedForecastRecord, ...]:
        sid, start, end, horizon, q = _validate_range_query(
            series_id, start_target_utc, end_target_utc, horizon_seconds, target_quantile
        )
        rows = self._con.execute(
            f"SELECT {_SELECT_COLS} FROM issued_forecasts "
            "WHERE series_id = ? AND horizon_seconds = ? AND target_quantile = ? "
            "AND target_utc >= ? AND target_utc <= ? ORDER BY target_utc ASC",
            (sid, horizon, q, start, end),
        ).fetchall()
        return tuple(_row_to_record(r) for r in rows)

    def latest_origin_utc(self, series_id: str | None = None) -> int | None:
        if series_id is None:
            row = self._con.execute("SELECT MAX(origin_utc) FROM issued_forecasts").fetchone()
        else:
            sid = require_non_empty_str(series_id, "series_id", trimmed=True)
            row = self._con.execute(
                "SELECT MAX(origin_utc) FROM issued_forecasts WHERE series_id = ?", (sid,)
            ).fetchone()
        return None if row is None or row[0] is None else int(row[0])
