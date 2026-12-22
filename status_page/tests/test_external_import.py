from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from forecast_common.testing import FakeClock
from status_page.boundaries import (
    HttpFetcher,
    HttpFetchError,
    UrllibHttpFetcher,
    validate_loopback_url,
)
from status_page.external_import import ExternalImportError, import_external_snapshot
from status_page.history_store import FileSystemHistoryStore
from status_page.models import HistoryPoint, SectionCategory, SectionSnapshot, SectionStatus
from status_page.tests.fakes import FakeHttpFetcher, InMemoryHistoryStore

_T0 = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)
_T1 = datetime(2026, 12, 10, 10, 30, 0, tzinfo=timezone.utc)


def _sample_snapshot_json(section_id: str = "active_model") -> str:
    snap = SectionSnapshot(
        section_id=section_id,
        category=SectionCategory.FORECASTING,
        title="Active Forecaster",
        generated_at=_T0,
        status=SectionStatus.OK,
        summary="Active: persistence@1",
        payload={"schemaVersion": 1, "active": "persistence@1"},
        history=(HistoryPoint("2026-12-10-active_model", _T0, {"coverage30dPct": 99.9}),),
        freshness_max_age_seconds=129600,
    )
    return json.dumps(snap.to_dict())


class LoopbackHttpFetcherTest(unittest.TestCase):
    def test_validate_loopback_url_allows_only_plain_loopback_http(self) -> None:
        for ok in (
            "http://127.0.0.1:8080/api/snapshots/active_model",
            "http://localhost:8080/api/snapshots/active_model",
            "http://[::1]:8080/api/snapshots/active_model",
        ):
            self.assertEqual(validate_loopback_url(ok), ok)
        for bad in (
            "",
            "https://127.0.0.1:8080/api/snapshots/active_model",
            "file:///etc/passwd",
            "http://example.com/api/snapshots/active_model",
            "http://169.254.169.254/latest/meta-data/",
            "http://user:pass@127.0.0.1:8080/api/snapshots/active_model",
            "http://127.0.0.1:8080/bad url",
        ):
            with self.subTest(url=bad):
                with self.assertRaises(ValueError):
                    validate_loopback_url(bad)

    def test_urllib_fetcher_reads_loopback_and_enforces_status_and_size(self) -> None:
        responses: dict[str, tuple[int, bytes]] = {
            "/ok": (200, b'{"ok": true}'),
            "/missing": (404, b'{"error": "missing"}'),
            "/big": (200, b"x" * 128),
        }

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                code, body = responses.get(self.path, (404, b""))
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            fetcher = UrllibHttpFetcher(max_bytes=64)
            self.assertIsInstance(fetcher, HttpFetcher)
            self.assertEqual(fetcher.fetch_text(f"http://127.0.0.1:{port}/ok"), '{"ok": true}')
            with self.assertRaises(HttpFetchError):
                fetcher.fetch_text(f"http://127.0.0.1:{port}/missing")
            with self.assertRaises(HttpFetchError):
                fetcher.fetch_text(f"http://127.0.0.1:{port}/big")
            with self.assertRaises(ValueError):
                fetcher.fetch_text("http://example.com/ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)

    def test_urllib_fetcher_retries_transient_timeout_and_skips_retry_on_http_error(self) -> None:
        counts = {"flaky": 0, "slow": 0, "err": 0}
        release = threading.Event()

        class _RetryHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/flaky":
                    counts["flaky"] += 1
                    if counts["flaky"] == 1:
                        release.wait(timeout=0.5)
                        return
                    body = b'{"ok": true}'
                    self.send_response(200)
                elif self.path == "/slow":
                    counts["slow"] += 1
                    release.wait(timeout=0.5)
                    return
                else:
                    counts["err"] += 1
                    body = b'{"error": "missing"}'
                    self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _RetryHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        sleeps: list[float] = []
        try:
            fetcher = UrllibHttpFetcher(max_attempts=3, retry_delay_seconds=0.25, sleep=sleeps.append)
            self.assertEqual(fetcher.fetch_text(f"http://127.0.0.1:{port}/flaky", timeout_seconds=0.1), '{"ok": true}')
            self.assertEqual(counts["flaky"], 2)
            self.assertEqual(sleeps, [0.25])

            sleeps.clear()
            with self.assertRaises(HttpFetchError):
                fetcher.fetch_text(f"http://127.0.0.1:{port}/err", timeout_seconds=0.5)
            self.assertEqual(counts["err"], 1)
            self.assertEqual(sleeps, [])

            with self.assertRaises(HttpFetchError):
                fetcher.fetch_text(f"http://127.0.0.1:{port}/slow", timeout_seconds=0.08)
            self.assertEqual(counts["slow"], 3)
            self.assertEqual(sleeps, [0.25, 0.5])

            with self.assertRaises(ValueError):
                UrllibHttpFetcher(max_attempts=0)
            with self.assertRaises(ValueError):
                UrllibHttpFetcher(retry_delay_seconds=-1.0)
        finally:
            release.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)


class ExternalImportTest(unittest.TestCase):
    def test_import_from_loopback_url_saves_latest_and_deduplicates_history(self) -> None:
        url = "http://127.0.0.1:8080/api/snapshots/active_model"
        fetcher = FakeHttpFetcher({url: _sample_snapshot_json()})
        store = InMemoryHistoryStore()
        clock = FakeClock(_T1)

        first = import_external_snapshot(
            section_id="active_model", store=store, clock=clock, url=url, fetcher=fetcher
        )
        self.assertEqual((first.section_id, first.status), ("active_model", SectionStatus.OK))
        self.assertEqual((first.history_added, first.history_skipped), (1, 0))
        self.assertEqual(fetcher.calls, [url])
        latest = store.load_latest("active_model")
        assert latest is not None
        self.assertEqual(latest.history, ())
        self.assertEqual(len(store.load_history("active_model")), 1)
        self.assertEqual(store.meta_updated_at, _T1)

        second = import_external_snapshot(
            section_id="active_model", store=store, clock=clock, url=url, fetcher=fetcher
        )
        self.assertEqual((second.history_added, second.history_skipped), (0, 1))
        self.assertEqual(len(store.load_history("active_model")), 1)

    def test_import_from_file_writes_filesystem_store_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_file = root / "latest.json"
            snap_file.write_text(_sample_snapshot_json(), encoding="utf-8")
            store = FileSystemHistoryStore(root / "history")
            res = import_external_snapshot(
                section_id="active_model", store=store, clock=FakeClock(_T1), file_path=snap_file
            )
            self.assertEqual(res.history_added, 1)
            loaded = store.load_latest("active_model")
            assert loaded is not None
            self.assertEqual(loaded.history, ())
            self.assertEqual(len(store.load_history("active_model")), 1)

    def test_import_rejects_bad_url_mismatch_corrupt_json_and_bad_args(self) -> None:
        store = InMemoryHistoryStore()
        clock = FakeClock(_T1)
        with self.assertRaises(ValueError):
            import_external_snapshot(section_id="active_model", store=store, clock=clock)
        with self.assertRaises(ValueError):
            import_external_snapshot(
                section_id="active_model",
                store=store,
                clock=clock,
                url="http://127.0.0.1:8080/api/snapshots/active_model",
                file_path=Path("/tmp/x.json"),
            )
        with self.assertRaises(ValueError):
            import_external_snapshot(
                section_id="active_model",
                store=store,
                clock=clock,
                url="http://evil.example/api/snapshots/active_model",
                fetcher=FakeHttpFetcher({}),
            )
        mismatch_url = "http://127.0.0.1:8080/api/snapshots/other"
        with self.assertRaises(ExternalImportError):
            import_external_snapshot(
                section_id="active_model",
                store=store,
                clock=clock,
                url=mismatch_url,
                fetcher=FakeHttpFetcher({mismatch_url: _sample_snapshot_json("models")}),
            )
        bad_json_url = "http://127.0.0.1:8080/api/snapshots/bad"
        with self.assertRaises(ExternalImportError):
            import_external_snapshot(
                section_id="active_model",
                store=store,
                clock=clock,
                url=bad_json_url,
                fetcher=FakeHttpFetcher({bad_json_url: "{corrupt"}),
            )

    def test_import_enforces_max_age_seconds_staleness_gate(self) -> None:
        url = "http://127.0.0.1:8080/api/snapshots/active_model"
        fetcher = FakeHttpFetcher({url: _sample_snapshot_json()})
        store = InMemoryHistoryStore()
        clock = FakeClock(_T1)

        res = import_external_snapshot(
            section_id="active_model", store=store, clock=clock, url=url, fetcher=fetcher, max_age_seconds=1800
        )
        self.assertEqual(res.section_id, "active_model")

        stale_store = InMemoryHistoryStore()
        with self.assertRaises(ExternalImportError) as ctx:
            import_external_snapshot(
                section_id="active_model", store=stale_store, clock=clock, url=url, fetcher=fetcher, max_age_seconds=1799
            )
        self.assertIn("stale", str(ctx.exception))
        self.assertIsNone(stale_store.load_latest("active_model"))

        for bad_max in (0, -10):
            with self.assertRaises(ValueError):
                import_external_snapshot(
                    section_id="active_model", store=stale_store, clock=clock, url=url, fetcher=fetcher, max_age_seconds=bad_max
                )

    def test_import_validates_and_enforces_max_bytes(self) -> None:
        body = _sample_snapshot_json().encode("utf-8")

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/snapshots/active_model"
            store = InMemoryHistoryStore()
            clock = FakeClock(_T1)
            with self.assertRaises(HttpFetchError):
                import_external_snapshot(
                    section_id="active_model", store=store, clock=clock, url=url, max_bytes=len(body) - 1
                )
            res = import_external_snapshot(
                section_id="active_model", store=store, clock=clock, url=url, max_bytes=len(body)
            )
            self.assertEqual(res.section_id, "active_model")
            for bad in (0, -1):
                with self.assertRaises(ValueError):
                    import_external_snapshot(
                        section_id="active_model", store=store, clock=clock, url=url, max_bytes=bad
                    )
        finally:
            server.shutdown()
            server.server_close()

    def test_import_fetches_and_copies_trace_shards_and_rejects_bad_json(self) -> None:
        trace_name = "active_model_1h--hp-12345678.json"
        snap_obj = json.loads(_sample_snapshot_json())
        snap_obj["payload"] = {"series": [{"seriesId": "heatpump/fleet_total", "tracePath": f"data/traces/{trace_name}"}]}
        snap_url = "http://127.0.0.1:8080/api/snapshots/active_model"
        trace_url = f"http://127.0.0.1:8080/api/snapshots/traces/{trace_name}"
        store = InMemoryHistoryStore()
        fetcher = FakeHttpFetcher({snap_url: json.dumps(snap_obj), trace_url: '{"seriesId":"heatpump/fleet_total"}'})
        import_external_snapshot(section_id="active_model", store=store, clock=FakeClock(_T1), url=snap_url, fetcher=fetcher)
        self.assertEqual(store.load_trace_raw(trace_name), '{"seriesId":"heatpump/fleet_total"}')

        bad_fetcher = FakeHttpFetcher({snap_url: json.dumps(snap_obj), trace_url: '{"val":NaN}'})
        with self.assertRaises(ExternalImportError):
            import_external_snapshot(section_id="active_model", store=InMemoryHistoryStore(), clock=FakeClock(_T1), url=snap_url, fetcher=bad_fetcher)

        with tempfile.TemporaryDirectory() as tmp:
            snap_file = Path(tmp) / "active_model.json"
            traces_dir = Path(tmp) / "custom_traces"
            traces_dir.mkdir()
            snap_file.write_text(json.dumps(snap_obj), encoding="utf-8")
            (traces_dir / trace_name).write_text('{"seriesId":"from-disk"}', encoding="utf-8")
            fs_store = InMemoryHistoryStore()
            import_external_snapshot(
                section_id="active_model", store=fs_store, clock=FakeClock(_T1),
                file_path=snap_file, traces_dir=traces_dir,
            )
            self.assertEqual(fs_store.load_trace_raw(trace_name), '{"seriesId":"from-disk"}')


if __name__ == "__main__":
    unittest.main()
