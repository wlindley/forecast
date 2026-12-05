"""SQLite WAL state database for live buffers, dimensions, checkpoints, and audits.

User docs:
    Construct `StateDb(db_path)` to open or initialize `state.sqlite` in WAL
    mode with idempotent upserts for `live_observations`, `live_covariates`,
    `entities`, `nz_hierarchy`, `checkpoints`, `reconciliation_audit`,
    `ingest_runs`, and `backup_history`.

Maintainer docs:
    Depends only on stdlib (`sqlite3`, `json`, `pathlib`) and
    `forecast_data.models`. Upserts on `live_observations` and
    `live_covariates` enforce `reconciled` winning over `live` so late live
    polls never downgrade reconciled historical data.
"""
from __future__ import annotations

import pathlib
import sqlite3
from collections.abc import Iterable

from forecast_data.models import (
    HeatpumpCovariate, NzCovariate, Observation, Quality, Source,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS live_observations (
    timestamp_utc INTEGER NOT NULL, source TEXT NOT NULL, entity_id TEXT NOT NULL,
    load_kw REAL, is_missing INTEGER NOT NULL, quality TEXT NOT NULL,
    PRIMARY KEY (source, entity_id, timestamp_utc)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_live_obs_source_ts ON live_observations (source, timestamp_utc);

CREATE TABLE IF NOT EXISTS live_covariates (
    timestamp_utc INTEGER NOT NULL, source TEXT NOT NULL, entity_id TEXT NOT NULL,
    generation_kw REAL, price_nzd_per_mwh REAL, is_dead INTEGER, is_disconnected INTEGER,
    immersion_kw REAL, heat_kw REAL, outside_temp_c REAL, room_temp_c REAL, quality TEXT NOT NULL,
    PRIMARY KEY (source, entity_id, timestamp_utc)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_live_cov_source_ts ON live_covariates (source, timestamp_utc);

CREATE TABLE IF NOT EXISTS entities (
    source TEXT NOT NULL, entity_id TEXT NOT NULL, name TEXT NOT NULL,
    metadata_json TEXT NOT NULL, first_seen_utc INTEGER, last_seen_utc INTEGER,
    PRIMARY KEY (source, entity_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS nz_hierarchy (
    poc TEXT NOT NULL, network TEXT NOT NULL, island TEXT NOT NULL, region TEXT NOT NULL,
    reconciliation_type TEXT NOT NULL, start_date TEXT NOT NULL, end_date TEXT,
    embedded_under_poc TEXT, include_in_parent_rollup INTEGER NOT NULL,
    PRIMARY KEY (poc, start_date, network, reconciliation_type)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    source TEXT NOT NULL, scope TEXT NOT NULL, cursor_key TEXT NOT NULL,
    status TEXT NOT NULL, updated_utc INTEGER NOT NULL, detail TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (source, scope, cursor_key)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS reconciliation_audit (
    trading_date TEXT NOT NULL PRIMARY KEY, reconciled_utc INTEGER NOT NULL,
    matched_slots INTEGER NOT NULL, missing_live_slots INTEGER NOT NULL,
    max_abs_diff_kw REAL, mean_abs_diff_kw REAL
);

CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, command TEXT NOT NULL, source TEXT NOT NULL,
    started_utc INTEGER NOT NULL, finished_utc INTEGER, status TEXT NOT NULL,
    rows_written INTEGER NOT NULL DEFAULT 0, detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS backup_history (
    snapshot_id TEXT NOT NULL PRIMARY KEY, created_utc INTEGER NOT NULL, bucket_uri TEXT NOT NULL,
    file_count INTEGER NOT NULL, total_bytes INTEGER NOT NULL, manifest_sha256 TEXT NOT NULL
);
"""

_UPSERT_OBS_SQL = """
INSERT INTO live_observations (timestamp_utc, source, entity_id, load_kw, is_missing, quality)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (source, entity_id, timestamp_utc) DO UPDATE SET
    load_kw = excluded.load_kw, is_missing = excluded.is_missing, quality = excluded.quality
WHERE live_observations.quality != 'reconciled' OR excluded.quality = 'reconciled'
"""

_UPSERT_COV_SQL = """
INSERT INTO live_covariates (
    timestamp_utc, source, entity_id, generation_kw, price_nzd_per_mwh, is_dead, is_disconnected,
    immersion_kw, heat_kw, outside_temp_c, room_temp_c, quality
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (source, entity_id, timestamp_utc) DO UPDATE SET
    generation_kw = excluded.generation_kw, price_nzd_per_mwh = excluded.price_nzd_per_mwh,
    is_dead = excluded.is_dead, is_disconnected = excluded.is_disconnected,
    immersion_kw = excluded.immersion_kw, heat_kw = excluded.heat_kw,
    outside_temp_c = excluded.outside_temp_c, room_temp_c = excluded.room_temp_c,
    quality = excluded.quality
WHERE live_covariates.quality != 'reconciled' OR excluded.quality = 'reconciled'
"""


class StateDb:
    """SQLite WAL state store for live observations, dimensions, and metadata."""

    def __init__(self, db_path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self.path, timeout=30.0)
        # WAL avoids reader/writer lock contention between pollers and the web UI.
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA synchronous=NORMAL")
        self._con.execute("PRAGMA busy_timeout=10000")
        self._con.executescript(_SCHEMA_SQL)
        self._con.commit()

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> StateDb:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _executemany(self, sql: str, params: list[tuple[object, ...]]) -> int:
        if not params:
            return 0
        with self._con:
            self._con.executemany(sql, params)
        return len(params)

    def upsert_observations(self, rows: Iterable[Observation]) -> int:
        return self._executemany(_UPSERT_OBS_SQL, [
            (o.timestamp_utc, o.source.value, o.entity_id, o.load_kw, int(o.is_missing), o.quality.value)
            for o in rows
        ])

    def fetch_live_observations(
        self, source: Source, start_utc: int, end_utc: int, *, quality: Quality | None = None
    ) -> tuple[Observation, ...]:
        sql = (
            "SELECT timestamp_utc, source, entity_id, load_kw, is_missing, quality "
            "FROM live_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ?"
        )
        args: list[object] = [source.value, start_utc, end_utc]
        if quality is not None:
            sql += " AND quality = ?"
            args.append(quality.value)
        rows = self._con.execute(f"{sql} ORDER BY timestamp_utc, entity_id", args).fetchall()
        return tuple(Observation(int(r[0]), Source(r[1]), r[2], r[3], bool(r[4]), Quality(r[5])) for r in rows)

    def upsert_nz_covariates(self, rows: Iterable[NzCovariate]) -> int:
        return self._executemany(_UPSERT_COV_SQL, [
            (
                c.timestamp_utc, Source.NZ_EMI.value, c.entity_id, c.generation_kw, c.price_nzd_per_mwh,
                int(c.is_dead), int(c.is_disconnected), None, None, None, None, c.quality.value,
            )
            for c in rows
        ])

    def upsert_heatpump_covariates(self, rows: Iterable[HeatpumpCovariate]) -> int:
        return self._executemany(_UPSERT_COV_SQL, [
            (
                c.timestamp_utc, Source.HEATPUMP.value, c.entity_id, None, None, None, None,
                c.immersion_kw, c.heat_kw, c.outside_temp_c, c.room_temp_c, c.quality.value,
            )
            for c in rows
        ])
