"""Memory-bounded chunked DuckDB staging and Pacific peak-day scanning for backtests.

User docs:
    Configure DuckDB memory/thread limits and chunk duration via `StagingConfig`,
    open a bounded `DuckDbContextLoader` with `open_bounded_duckdb_loader`, stage
    single spans (`stage_window_from_loader`) or contiguous chunks
    (`iter_staged_chunks`) into leak-free `InMemoryContextLoader` windows
    (`StagedWindow`), and compute top Pacific peak-load calendar dates via
    `compute_top_peak_days_pacific`.

Maintainer docs:
    Depends strictly on stdlib, `forecast_common.validation`, and public
    entrypoints `forecast_data`, `forecasting`, and `backtesting.specs`
    (zero deep imports). Each staged chunk issues exactly one `load_context`
    call against `source_loader` to prevent N+1 DuckDB queries while bounding
    peak RAM on small hosts (`agents-vm`).
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from forecast_common.validation import require_pos_int
from forecast_data import (
    INTERVAL_SECONDS,
    DuckDbParquetStore,
    SourceSpec,
    default_source_specs,
    validate_5m_timestamp,
)
from forecasting import (
    ContextLoader,
    DuckDbContextLoader,
    HistoryPoint,
    HistorySpec,
    InMemoryContextLoader,
    InMemorySeriesData,
    SeriesRef,
    require_aligned_span,
)

from backtesting.specs import PACIFIC_TZ_NAME

_MIN_DUCKDB_MEMORY_LIMIT_MB = 64
_PACIFIC_TZ = ZoneInfo(PACIFIC_TZ_NAME)


@dataclass(frozen=True)
class StagingConfig:
    """Memory, thread, and chunk-size limits for bounded backtest data staging."""

    chunk_seconds: int = 14 * 86400
    duckdb_threads: int = 1
    duckdb_memory_limit_mb: int = 256

    def __post_init__(self) -> None:
        require_aligned_span(self.chunk_seconds, "chunk_seconds", allow_zero=False)
        require_pos_int(self.duckdb_threads, "duckdb_threads")
        mem_mb = require_pos_int(self.duckdb_memory_limit_mb, "duckdb_memory_limit_mb")
        if mem_mb < _MIN_DUCKDB_MEMORY_LIMIT_MB:
            raise ValueError(
                f"duckdb_memory_limit_mb must be >= {_MIN_DUCKDB_MEMORY_LIMIT_MB}, got {mem_mb}"
            )


@dataclass(frozen=True)
class StagedWindow:
    """Immutable container pairing a half-open evaluation chunk with its staged loader."""

    chunk_start_utc: int
    chunk_end_utc: int
    loader: InMemoryContextLoader

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.chunk_start_utc)
        validate_5m_timestamp(self.chunk_end_utc)
        if self.chunk_start_utc >= self.chunk_end_utc:
            raise ValueError(
                f"chunk_start_utc ({self.chunk_start_utc}) must be < chunk_end_utc ({self.chunk_end_utc})"
            )
        if not isinstance(self.loader, InMemoryContextLoader):
            raise TypeError(f"loader must be InMemoryContextLoader, got {type(self.loader).__name__}")

    @property
    def duration_seconds(self) -> int:
        return self.chunk_end_utc - self.chunk_start_utc


def _require_loader_and_series(loader: object, series: object) -> tuple[ContextLoader, SeriesRef]:
    if not isinstance(loader, ContextLoader):
        raise TypeError(f"source_loader must implement ContextLoader, got {type(loader).__name__}")
    if not isinstance(series, SeriesRef):
        raise TypeError(f"series must be SeriesRef, got {type(series).__name__}")
    return loader, series


def _require_half_open_span(start_utc: int, end_utc: int, start_name: str, end_name: str) -> None:
    validate_5m_timestamp(start_utc)
    validate_5m_timestamp(end_utc)
    if start_utc >= end_utc:
        raise ValueError(f"{start_name} ({start_utc}) must be < {end_name} ({end_utc})")


def _build_staging_history_spec(
    window_start_utc: int, window_end_utc: int, max_lookback_seconds: int,
    covariates: tuple[str, ...], include_children: bool, children_lookback_seconds: int | None,
) -> HistorySpec:
    # Validate requested per-origin lookbacks before expanding across the full window span.
    HistorySpec(max_lookback_seconds, covariates, include_children, children_lookback_seconds)
    load_start = max(0, window_start_utc - max_lookback_seconds)
    # Inclusive [load_start, window_end_utc] covers (window_end - load_start + 300) seconds.
    span_lookback = window_end_utc - load_start + INTERVAL_SECONDS
    staged_child_lb: int | None = None
    if include_children and children_lookback_seconds is not None:
        if children_lookback_seconds == 0:
            staged_child_lb = 0
        else:
            child_start = max(0, window_start_utc - children_lookback_seconds)
            staged_child_lb = window_end_utc - child_start + INTERVAL_SECONDS
    return HistorySpec(span_lookback, covariates, include_children, staged_child_lb)


def stage_window_from_loader(
    source_loader: ContextLoader, series: SeriesRef, *, window_start_utc: int, window_end_utc: int,
    max_lookback_seconds: int, covariates: tuple[str, ...] = (),
    include_children: bool = False, children_lookback_seconds: int | None = None,
) -> InMemoryContextLoader:
    """Stage `[max(0, window_start_utc - max_lookback_seconds), window_end_utc]` in one query."""
    loader, ref = _require_loader_and_series(source_loader, series)
    validate_5m_timestamp(window_start_utc)
    validate_5m_timestamp(window_end_utc)
    if window_start_utc > window_end_utc:
        raise ValueError(f"window_start_utc ({window_start_utc}) must be <= window_end_utc ({window_end_utc})")
    history_spec = _build_staging_history_spec(
        window_start_utc, window_end_utc, max_lookback_seconds,
        covariates, include_children, children_lookback_seconds,
    )
    resolved = loader.resolve_series(ref)
    ctx = loader.load_context(resolved, as_of_utc=window_end_utc, history_spec=history_spec)
    children = tuple(
        InMemorySeriesData(c.series, ctx.timezone, points=c.points, covariates=c.covariates) for c in ctx.children
    )
    target = InMemorySeriesData(
        ctx.series, ctx.timezone, points=ctx.target.points,
        covariates=ctx.target.covariates, children=children, cohort_size=ctx.cohort_size,
    )
    # Preserve default-key resolution so callers can query with either the alias or resolved SeriesRef.
    default_keys = {(ref.source, ref.level): resolved.key} if (ref.key is None and resolved.key is not None) else None
    return InMemoryContextLoader((target,), default_keys=default_keys)


def _yield_staged_chunks(
    source_loader: ContextLoader, series: SeriesRef, eval_start_utc: int, eval_end_utc: int,
    horizon_seconds: int, max_lookback_seconds: int, config: StagingConfig,
    covariates: tuple[str, ...], include_children: bool, children_lookback_seconds: int | None,
) -> Iterator[StagedWindow]:
    c_start = eval_start_utc
    while c_start < eval_end_utc:
        c_end = min(c_start + config.chunk_seconds, eval_end_utc)
        # Right-pad to the last origin's target slot so load_actual(origin + horizon) hits RAM.
        staged_end = c_end - INTERVAL_SECONDS + horizon_seconds
        staged_loader = stage_window_from_loader(
            source_loader, series, window_start_utc=c_start, window_end_utc=staged_end,
            max_lookback_seconds=max_lookback_seconds, covariates=covariates,
            include_children=include_children, children_lookback_seconds=children_lookback_seconds,
        )
        yield StagedWindow(c_start, c_end, staged_loader)
        c_start = c_end


def iter_staged_chunks(
    source_loader: ContextLoader, series: SeriesRef, *, eval_start_utc: int, eval_end_utc: int,
    horizon_seconds: int, max_lookback_seconds: int, config: StagingConfig = StagingConfig(),
    covariates: tuple[str, ...] = (), include_children: bool = False,
    children_lookback_seconds: int | None = None,
) -> Iterator[StagedWindow]:
    """Partition `[eval_start_utc, eval_end_utc)` into bounded right-padded `StagedWindow`s."""
    loader, ref = _require_loader_and_series(source_loader, series)
    if not isinstance(config, StagingConfig):
        raise TypeError(f"config must be StagingConfig, got {type(config).__name__}")
    _require_half_open_span(eval_start_utc, eval_end_utc, "eval_start_utc", "eval_end_utc")
    require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    HistorySpec(max_lookback_seconds, covariates, include_children, children_lookback_seconds)
    return _yield_staged_chunks(
        loader, ref, eval_start_utc, eval_end_utc, horizon_seconds,
        max_lookback_seconds, config, covariates, include_children, children_lookback_seconds,
    )


def open_bounded_duckdb_loader(
    data_dir: Path | str,
    specs: Sequence[SourceSpec] | None = None,
    *,
    config: StagingConfig = StagingConfig(),
) -> DuckDbContextLoader:
    """Open a `DuckDbContextLoader` with explicit memory and thread bounds."""
    if not isinstance(config, StagingConfig):
        raise TypeError(f"config must be StagingConfig, got {type(config).__name__}")
    resolved_specs = default_source_specs() if specs is None else tuple(specs)
    store = DuckDbParquetStore(
        data_dir, memory_limit_mb=config.duckdb_memory_limit_mb, threads=config.duckdb_threads
    )
    return DuckDbContextLoader(store, resolved_specs)


def _update_daily_peaks_pacific(points: tuple[HistoryPoint, ...], daily_peaks: dict[date, float]) -> None:
    for pt in points:
        if pt.load_kw is None:
            continue
        local_day = datetime.fromtimestamp(pt.timestamp_utc, tz=_PACIFIC_TZ).date()
        # Compare against prior seen peak (never 0.0) so negative net-export series rank accurately.
        if local_day not in daily_peaks or pt.load_kw > daily_peaks[local_day]:
            daily_peaks[local_day] = pt.load_kw


def compute_top_peak_days_pacific(
    loader: ContextLoader, series: SeriesRef, *, start_utc: int, end_utc: int,
    top_k: int, config: StagingConfig = StagingConfig(),
) -> frozenset[date]:
    """Scan `[start_utc, end_utc)` in bounded chunks and return top-K Pacific peak-load dates."""
    src_loader, ref = _require_loader_and_series(loader, series)
    if not isinstance(config, StagingConfig):
        raise TypeError(f"config must be StagingConfig, got {type(config).__name__}")
    _require_half_open_span(start_utc, end_utc, "start_utc", "end_utc")
    require_pos_int(top_k, "top_k")
    resolved = src_loader.resolve_series(ref)
    daily_peaks: dict[date, float] = {}
    c_start = start_utc
    while c_start < end_utc:
        c_end = min(c_start + config.chunk_seconds, end_utc)
        ctx = src_loader.load_context(
            resolved, as_of_utc=c_end - INTERVAL_SECONDS, history_spec=HistorySpec(lookback_seconds=c_end - c_start)
        )
        _update_daily_peaks_pacific(ctx.target.points, daily_peaks)
        c_start = c_end
    ranked = sorted(daily_peaks.items(), key=lambda item: (-item[1], item[0]))
    return frozenset(day for day, _ in ranked[:top_k])
