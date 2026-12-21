from __future__ import annotations

import pathlib
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone

import requests

from forecast_data.boundaries.http import HttpClient
from forecast_data.boundaries.object_store import ObjectStore
from forecast_data.models import (
    CatalogBatch, Covariate, CovariateSpec, Entity, HierarchyEntry, HierarchyLevel,
    Observation, Quality, RollupAgg, SourceBatch, SourceSpec, to_epoch_utc,
)
from forecast_data.sources.base import (
    BackfillPlan, BackfillUnit, DataSource, PollBatch, PollContext, ReconcileUnit,
)


@dataclass(frozen=True)
class RecordedHttpGet:
    url: str
    headers: dict[str, str]
    timeout_s: float


@dataclass(frozen=True)
class RecordedHttpPost:
    url: str
    data: dict[str, str] | bytes | None
    headers: dict[str, str]
    timeout_s: float


def make_http_error(status_code: int, url: str = "https://example.invalid") -> requests.HTTPError:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = url
    return requests.HTTPError(f"{status_code} Client Error for url: {url}", response=resp)


class FakeHttpClient(HttpClient):

    def __init__(
        self,
        routes: Mapping[str, bytes | Exception] | None = None,
        *,
        handler: Callable[[str, Mapping[str, str] | None], bytes] | None = None,
        post_routes: Mapping[str, bytes | Exception] | None = None,
        post_handler: Callable[[str, Mapping[str, str] | bytes | None, Mapping[str, str]], bytes] | None = None,
    ) -> None:
        self._routes: dict[str, bytes | Exception] = dict(routes or {})
        self._handler = handler
        self._post_routes: dict[str, bytes | Exception] = dict(post_routes or {})
        self._post_handler = post_handler
        self.calls: list[RecordedHttpGet] = []
        self.post_calls: list[RecordedHttpPost] = []

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes:
        hdrs = dict(headers) if headers else {}
        self.calls.append(RecordedHttpGet(url=url, headers=hdrs, timeout_s=timeout_s))
        if self._handler is not None:
            return self._handler(url, hdrs)
        if url not in self._routes:
            raise make_http_error(404, url)
        result = self._routes[url]
        if isinstance(result, Exception):
            raise result
        return result

    def post(
        self,
        url: str,
        *,
        data: Mapping[str, str] | bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> bytes:
        hdrs = dict(headers) if headers else {}
        body = dict(data) if isinstance(data, Mapping) else data
        self.post_calls.append(RecordedHttpPost(url=url, data=body, headers=hdrs, timeout_s=timeout_s))
        if self._post_handler is not None:
            return self._post_handler(url, body, hdrs)
        if url not in self._post_routes:
            raise make_http_error(404, url)
        result = self._post_routes[url]
        if isinstance(result, Exception):
            raise result
        return result


def _is_remote(path: str | pathlib.Path) -> bool:
    return str(path).startswith("gs://")


def _remote_prefix(uri: str | pathlib.Path) -> str:
    return str(uri).rstrip("/") + "/"


def _missing_object_error(uri: str) -> subprocess.CalledProcessError:
    return subprocess.CalledProcessError(
        1, ["gcloud", "storage", "cp", uri], stderr=f"ERROR: URL {uri} matched no objects.\n"
    )


class FakeObjectStore(ObjectStore):

    def __init__(self, initial: Mapping[str, bytes] | None = None) -> None:
        self.objects: dict[str, bytes] = dict(initial or {})
        self.calls: list[tuple[str, str, str]] = []

    def cp(self, src: str | pathlib.Path, dst: str | pathlib.Path) -> None:
        src_s, dst_s = str(src), str(dst)
        self.calls.append(("cp", src_s, dst_s))
        if _is_remote(src_s) and not _is_remote(dst_s):
            if src_s not in self.objects:
                raise _missing_object_error(src_s)
            dst_path = pathlib.Path(dst_s)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(self.objects[src_s])
        elif not _is_remote(src_s) and _is_remote(dst_s):
            self.objects[dst_s] = pathlib.Path(src_s).read_bytes()
        else:
            raise ValueError(f"FakeObjectStore.cp expects one local and one gs:// path: {src_s!r} -> {dst_s!r}")

    def _rsync_upload(self, src_dir: pathlib.Path, dst_uri: str, delete_unmatched: bool) -> None:
        prefix = _remote_prefix(dst_uri)
        uploaded: set[str] = set()
        if src_dir.is_dir():
            for path in sorted(p for p in src_dir.rglob("*") if p.is_file()):
                key = f"{prefix}{path.relative_to(src_dir).as_posix()}"
                self.objects[key] = path.read_bytes()
                uploaded.add(key)
        if delete_unmatched:
            for key in [k for k in self.objects if k.startswith(prefix) and k not in uploaded]:
                del self.objects[key]

    def _rsync_download(self, src_uri: str, dst_dir: pathlib.Path, delete_unmatched: bool) -> None:
        prefix = _remote_prefix(src_uri)
        dst_dir.mkdir(parents=True, exist_ok=True)
        written: set[pathlib.Path] = set()
        for key, data in sorted(self.objects.items()):
            if key.startswith(prefix):
                target = dst_dir / key[len(prefix):]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                written.add(target.resolve())
        if delete_unmatched:
            for path in [p for p in dst_dir.rglob("*") if p.is_file()]:
                if path.resolve() not in written:
                    path.unlink()

    def rsync(self, src: str | pathlib.Path, dst: str | pathlib.Path, *, delete_unmatched: bool = False) -> None:
        src_s, dst_s = str(src), str(dst)
        self.calls.append(("rsync", src_s, dst_s))
        if _is_remote(dst_s) and not _is_remote(src_s):
            self._rsync_upload(pathlib.Path(src_s), dst_s, delete_unmatched)
        elif _is_remote(src_s) and not _is_remote(dst_s):
            self._rsync_download(src_s, pathlib.Path(dst_s), delete_unmatched)
        else:
            raise ValueError(f"FakeObjectStore.rsync expects one local and one gs:// path: {src_s!r} -> {dst_s!r}")

    def ls(self, remote_prefix: str) -> tuple[str, ...]:
        self.calls.append(("ls", remote_prefix, ""))
        prefix = _remote_prefix(remote_prefix)
        found: set[str] = set()
        for key in self.objects:
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix):]
            found.add(f"{prefix}{rest.split('/', 1)[0]}/" if "/" in rest else key)
        return tuple(sorted(found))


class FakeDataSource(DataSource):

    def __init__(
        self,
        *,
        source_id: str = "grid_sim",
        fail_once_key: str | None = None,
        on_fetch: Callable[[str], None] | None = None,
        catalog_error: Exception | None = None,
    ) -> None:
        self._source_id = source_id
        self._spec = SourceSpec(
            source_id=source_id, display_name="Grid Sim", timezone="UTC", earliest_date=date(2026, 12, 1),
            covariates=(CovariateSpec("wind_kw", "Wind (kW)", RollupAgg.SUM),),
            hierarchy_levels=(HierarchyLevel("total", "Total", default_key="ALL"),),
            supports_live=True, supports_reconcile=True,
        )
        self._fail_once = fail_once_key
        self._on_fetch = on_fetch
        self._catalog_error = catalog_error
        self._lock = threading.Lock()
        self.fetched_units: list[str] = []

    @property
    def spec(self) -> SourceSpec:
        return self._spec

    def fetch_catalog(self) -> CatalogBatch:
        if self._catalog_error is not None:
            raise self._catalog_error
        return CatalogBatch(
            entities=(Entity(self._source_id, "N1", "Node 1"),),
            hierarchy=(HierarchyEntry(self._source_id, "N1", "total", "ALL", date(2026, 1, 1)),),
        )

    def plan_backfill(
        self, start_date: date, end_date: date, *, entity_ids: Sequence[str] | None = None,
        workers: int = 1, known_entities: Sequence[Entity] = (),
    ) -> BackfillPlan:
        del entity_ids, workers, known_entities
        units = tuple(
            BackfillUnit(date.fromordinal(o).isoformat(), date.fromordinal(o))
            for o in range(start_date.toordinal(), end_date.toordinal() + 1)
        )
        return BackfillPlan("backfill_day", units)

    def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch:
        with self._lock:
            self.fetched_units.append(unit.cursor_key)
        if self._on_fetch is not None:
            self._on_fetch(unit.cursor_key)
        if self._fail_once == unit.cursor_key:
            self._fail_once = None
            raise make_http_error(503, f"https://sim/{unit.cursor_key}")
        day: date = unit.payload  # type: ignore[assignment]
        ts = to_epoch_utc(datetime(day.year, day.month, day.day, tzinfo=timezone.utc))
        return SourceBatch(
            observations=(Observation(ts, self._source_id, "N1", 100.0 + day.day, False, Quality.RECONCILED),),
            covariates=(Covariate(ts, self._source_id, "N1", "wind_kw", 25.0, Quality.RECONCILED),),
        )

    def fetch_live(self, ctx: PollContext) -> PollBatch:
        ts = to_epoch_utc(datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc))
        return PollBatch(SourceBatch(
            observations=(Observation(ts, self._source_id, "N1", 90.0, False, Quality.LIVE),),
            covariates=(Covariate(ts, self._source_id, "N1", "wind_kw", 20.0, Quality.LIVE),),
            entities=(Entity(self._source_id, "N1", "Node 1", last_seen_utc=ts),),
        ), new_cursor=str(ts))

    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]:
        del now_utc, days_back
        ts = to_epoch_utc(datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc))
        return (ReconcileUnit("2026-12-03", date(2026, 12, 3), ts, ts + 600, "backfill_day", "2026-12-03"),)

    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None:
        return SourceBatch(observations=(
            Observation(unit.start_utc, self._source_id, "N1", 100.0, False, Quality.RECONCILED),
            Observation(unit.start_utc + 300, self._source_id, "N1", 120.0, False, Quality.RECONCILED),
        ))
