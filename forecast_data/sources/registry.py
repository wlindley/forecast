"""Registry for pluggable `DataSource` specs and factories.

User docs:
    Call `default_registry()` to inspect registered sources, `default_source_specs()`
    for read-only consumers (`AnalyticsService`, web UI), or
    `create_default_sources(http, env)` to instantiate all adapters for
    `IngestService`. To add a new source, implement `DataSource` and add one
    `registry.register(SPEC, factory)` entry here.

Maintainer docs:
    Depends on `forecast_data.boundaries.http`, `forecast_data.models`,
    `forecast_data.sources.base`, and concrete source adapters. Keep this the
    ONLY module (besides source-specific unit tests) that imports concrete
    source adapters.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

from forecast_data.boundaries.http import HttpClient
from forecast_data.models import SourceSpec
from forecast_data.sources.base import DataSource
from forecast_data.sources.heatpump import HEATPUMP_SPEC, HeatpumpClient, HeatpumpSource
from forecast_data.sources.nz_emi import NZ_EMI_SPEC, NzEmiSource
from forecast_data.sources.nz_emi_hist import NzEmiHistoricalClient
from forecast_data.sources.nz_emi_live import NzEmiLiveClient

SourceFactory = Callable[[HttpClient, Mapping[str, str]], DataSource]


class SourceRegistry:
    """Ordered registry mapping validated `source_id` slugs to specs and factories."""

    def __init__(self) -> None:
        self._specs: dict[str, SourceSpec] = {}
        self._factories: dict[str, SourceFactory] = {}

    def register(self, spec: SourceSpec, factory: SourceFactory) -> None:
        if spec.source_id in self._specs:
            raise ValueError(f"Duplicate source registration: {spec.source_id!r}")
        self._specs[spec.source_id] = spec
        self._factories[spec.source_id] = factory

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(self._specs)

    @property
    def specs(self) -> tuple[SourceSpec, ...]:
        return tuple(self._specs.values())

    def get_spec(self, source_id: str) -> SourceSpec:
        if source_id not in self._specs:
            raise ValueError(f"Unsupported source: {source_id!r}")
        return self._specs[source_id]

    def create(
        self, source_id: str, http: HttpClient, env: Mapping[str, str] | None = None
    ) -> DataSource:
        if source_id not in self._factories:
            raise ValueError(f"Unsupported source: {source_id!r}")
        return self._factories[source_id](http, env or {})

    def create_all(
        self, http: HttpClient, env: Mapping[str, str] | None = None
    ) -> dict[str, DataSource]:
        environ = env or {}
        return {sid: factory(http, environ) for sid, factory in self._factories.items()}


def _build_nz_emi(http: HttpClient, env: Mapping[str, str]) -> DataSource:
    api_key = env.get("NZ_EMI_API_KEY", "").strip()
    live = NzEmiLiveClient(http, api_key) if api_key else None
    return NzEmiSource(NzEmiHistoricalClient(http), live)


def _build_heatpump(http: HttpClient, env: Mapping[str, str]) -> DataSource:
    del env
    return HeatpumpSource(HeatpumpClient(http))


def live_enabled_source_ids(
    specs: tuple[SourceSpec, ...], env: Mapping[str, str] | None = None
) -> frozenset[str]:
    """Return source IDs with live polling credentials/capability enabled in `env`."""
    environ = env or {}
    enabled: set[str] = set()
    for spec in specs:
        if not spec.supports_live:
            continue
        if spec.source_id == NZ_EMI_SPEC.source_id and not environ.get("NZ_EMI_API_KEY", "").strip():
            continue
        enabled.add(spec.source_id)
    return frozenset(enabled)


def default_registry() -> SourceRegistry:
    """Build the default registry containing all built-in electrical load sources."""
    registry = SourceRegistry()
    registry.register(NZ_EMI_SPEC, _build_nz_emi)
    registry.register(HEATPUMP_SPEC, _build_heatpump)
    return registry


def default_source_specs() -> tuple[SourceSpec, ...]:
    """Return immutable `SourceSpec` definitions for all built-in sources."""
    return default_registry().specs


def create_default_sources(
    http: HttpClient, env: Mapping[str, str] | None = None
) -> dict[str, DataSource]:
    """Instantiate all built-in `DataSource` adapters from `http` and `env`."""
    return default_registry().create_all(http, env)
