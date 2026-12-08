"""Hand-written boundary fakes for forecast_data tests (no mocking frameworks).

User docs:
    Import `FakeClock`, `FakeHttpClient`, and `FakeObjectStore` in unit tests
    to control UTC time, HTTP responses, and GCS object storage deterministically
    without network or subprocess I/O.

Maintainer docs:
    Keep fakes minimal and faithful to their corresponding ABCs in
    `forecast_data.boundaries`.
"""
from __future__ import annotations

import pathlib
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import requests

from forecast_data.boundaries.clock import Clock
from forecast_data.boundaries.http import HttpClient
from forecast_data.boundaries.object_store import ObjectStore


class FakeClock(Clock):
    """Minimal deterministic `Clock` fake for unit tests."""

    def __init__(self, start_utc: datetime | None = None) -> None:
        if start_utc is None:
            start_utc = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)
        if start_utc.tzinfo is None or start_utc.utcoffset() is None:
            raise ValueError("start_utc must be timezone-aware")
        self._now = start_utc.astimezone(timezone.utc)

    def now_utc(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError(f"advance seconds must be >= 0, got {seconds!r}")
        self._now += timedelta(seconds=seconds)


@dataclass(frozen=True)
class RecordedHttpGet:
    url: str
    headers: dict[str, str]
    timeout_s: float


def make_http_error(status_code: int, url: str = "https://example.invalid") -> requests.HTTPError:
    """Build a realistic `requests.HTTPError` with an attached status code."""
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = url
    return requests.HTTPError(f"{status_code} Client Error for url: {url}", response=resp)


class FakeHttpClient(HttpClient):
    """Minimal deterministic `HttpClient` fake backed by a route map or handler."""

    def __init__(
        self,
        routes: Mapping[str, bytes | Exception] | None = None,
        *,
        handler: Callable[[str, Mapping[str, str] | None], bytes] | None = None,
    ) -> None:
        self._routes: dict[str, bytes | Exception] = dict(routes or {})
        self._handler = handler
        self.calls: list[RecordedHttpGet] = []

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


def _is_remote(path: str | pathlib.Path) -> bool:
    return str(path).startswith("gs://")


def _remote_prefix(uri: str | pathlib.Path) -> str:
    return str(uri).rstrip("/") + "/"


def _missing_object_error(uri: str) -> subprocess.CalledProcessError:
    return subprocess.CalledProcessError(
        1, ["gcloud", "storage", "cp", uri], stderr=f"ERROR: URL {uri} matched no objects.\n"
    )


class FakeObjectStore(ObjectStore):
    """In-memory `ObjectStore` fake faithful to `gcloud storage` `rsync`/`cp`/`ls`."""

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
