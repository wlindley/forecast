from __future__ import annotations

from collections.abc import Callable, Mapping

from forecast_data.boundaries.http import HttpClient
from forecast_data.models import SourceSpec
from forecast_data.sources.base import DataSource
from forecast_data.sources.ercot import ERCOT_SPEC, ErcotSource
from forecast_data.sources.ercot_client import ErcotClient
from forecast_data.sources.ercot_common import ERCOT_ENV_VARS, ErcotCredentials
from forecast_data.sources.heatpump import HEATPUMP_SPEC, HeatpumpClient, HeatpumpSource
from forecast_data.sources.nz_emi import NZ_EMI_SPEC, NzEmiSource
from forecast_data.sources.nz_emi_hist import NzEmiHistoricalClient
from forecast_data.sources.nz_emi_live import NzEmiLiveClient

SourceFactory = Callable[[HttpClient, Mapping[str, str]], DataSource]


class SourceRegistry:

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


def resolve_ercot_env(env: Mapping[str, str]) -> tuple[ErcotCredentials | None, tuple[str, ...]]:
    values = {name: env.get(name, "").strip() for name in ERCOT_ENV_VARS}
    missing = tuple(name for name in ERCOT_ENV_VARS if not values[name])
    if not missing:
        return (
            ErcotCredentials(values[ERCOT_ENV_VARS[0]], values[ERCOT_ENV_VARS[1]], values[ERCOT_ENV_VARS[2]]),
            (),
        )
    if len(missing) == len(ERCOT_ENV_VARS):
        return None, ()
    return None, missing


def _build_nz_emi(http: HttpClient, env: Mapping[str, str]) -> DataSource:
    api_key = env.get("NZ_EMI_API_KEY", "").strip()
    live = NzEmiLiveClient(http, api_key) if api_key else None
    return NzEmiSource(NzEmiHistoricalClient(http), live)


def _build_heatpump(http: HttpClient, env: Mapping[str, str]) -> DataSource:
    del env
    return HeatpumpSource(HeatpumpClient(http))


def _build_ercot(http: HttpClient, env: Mapping[str, str]) -> DataSource:
    creds, missing = resolve_ercot_env(env)
    client = ErcotClient(http, creds) if creds is not None else None
    return ErcotSource(client, missing_env_vars=missing)


def live_enabled_source_ids(
    specs: tuple[SourceSpec, ...], env: Mapping[str, str] | None = None
) -> frozenset[str]:
    environ = env or {}
    enabled: set[str] = set()
    for spec in specs:
        if not spec.supports_live:
            continue
        if spec.source_id == NZ_EMI_SPEC.source_id and not environ.get("NZ_EMI_API_KEY", "").strip():
            continue
        if spec.source_id == ERCOT_SPEC.source_id and resolve_ercot_env(environ)[0] is None:
            continue
        enabled.add(spec.source_id)
    return frozenset(enabled)


def default_registry() -> SourceRegistry:
    registry = SourceRegistry()
    registry.register(NZ_EMI_SPEC, _build_nz_emi)
    registry.register(HEATPUMP_SPEC, _build_heatpump)
    registry.register(ERCOT_SPEC, _build_ercot)
    return registry


def default_source_specs() -> tuple[SourceSpec, ...]:
    return default_registry().specs


def create_default_sources(
    http: HttpClient, env: Mapping[str, str] | None = None
) -> dict[str, DataSource]:
    return default_registry().create_all(http, env)
