"""Boundary tests for forecast_deploy.models."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from forecast_deploy.models import (
    ApplySummary,
    DeployOutcome,
    DeployPaths,
    HealthConfig,
    HealthOutcome,
    ReleaseId,
    ReleaseMetadata,
    UnitFile,
)


class ReleaseIdTest(unittest.TestCase):
    def test_accepts_timestamp_sha_and_bootstrap(self) -> None:
        rid = ReleaseId("20261208T031500Z-a1b2c3d4e5f6")
        self.assertEqual(str(rid), "20261208T031500Z-a1b2c3d4e5f6")
        self.assertEqual(str(ReleaseId("bootstrap")), "bootstrap")

    def test_generate_normalizes_timezone_and_sha_prefix(self) -> None:
        dt = datetime(2026, 12, 8, 5, 15, 0, tzinfo=timezone(timedelta(hours=2)))
        rid = ReleaseId.generate(dt, "A1B2C3D4E5F67890abcdef1234567890abcdef12")
        self.assertEqual(rid.value, "20261208T031500Z-a1b2c3d4e5f6")

    def test_rejects_traversal_bad_timestamp_and_bad_sha(self) -> None:
        bad = (
            "", "..", "../evil", "20261208T031500Z-a1b2c3d4e5f6/sub",
            "20261301T000000Z-a1b2c3d4e5f6", "20261208T031500Z-A1B2C3D4E5F6",
            "20261208T031500Z-short", "20261208T031500Z-zzzzzzzzzzzz", "latest",
        )
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ReleaseId(value)
        with self.assertRaises(ValueError):
            ReleaseId.generate(datetime(2026, 12, 8, tzinfo=timezone.utc), "not-a-sha")

    def test_sort_key_orders_newest_first_with_bootstrap_last(self) -> None:
        ids = ["bootstrap", "20261208T010000Z-aaaaaaaaaaaa", "20261208T020000Z-bbbbbbbbbbbb"]
        ordered = sorted(ids, key=ReleaseId.sort_key, reverse=True)
        self.assertEqual(
            ordered,
            ["20261208T020000Z-bbbbbbbbbbbb", "20261208T010000Z-aaaaaaaaaaaa", "bootstrap"],
        )


class DeployPathsAndModelsTest(unittest.TestCase):
    def test_deploy_paths_derives_expected_locations(self) -> None:
        paths = DeployPaths(Path("/opt/forecast-data"))
        self.assertEqual(paths.releases_dir, Path("/opt/forecast-data/releases"))
        self.assertEqual(paths.venvs_dir, Path("/opt/forecast-data/venvs"))
        self.assertEqual(paths.current_link, Path("/opt/forecast-data/current"))
        self.assertEqual(paths.app_compat_link, Path("/opt/forecast-data/app"))
        self.assertEqual(paths.venv_compat_link, Path("/opt/forecast-data/venv"))
        self.assertEqual(paths.lock_file, Path("/opt/forecast-data/.deploy.lock"))
        rid = ReleaseId("20261208T031500Z-a1b2c3d4e5f6")
        self.assertEqual(paths.release_dir(rid), Path("/opt/forecast-data/releases/20261208T031500Z-a1b2c3d4e5f6"))
        self.assertEqual(paths.venv_dir("0123456789abcdef"), Path("/opt/forecast-data/venvs/0123456789abcdef"))

    def test_deploy_paths_rejects_relative_root_and_bad_venv_hash(self) -> None:
        with self.assertRaises(ValueError):
            DeployPaths(Path("relative/path"))
        paths = DeployPaths(Path("/opt/forecast-data"))
        for bad_hash in ("", "../etc", "0123456789ABCDEF", "short"):
            with self.subTest(bad_hash=bad_hash):
                with self.assertRaises(ValueError):
                    paths.venv_dir(bad_hash)

    def test_health_config_rejects_non_positive_or_non_localhost(self) -> None:
        cfg = HealthConfig()
        self.assertEqual(cfg.url, "http://127.0.0.1:8080/api/health?mode=liveness")
        self.assertEqual(cfg.request_timeout_seconds, 15.0)
        for kwargs in (
            {"timeout_seconds": 0},
            {"interval_seconds": -1},
            {"request_timeout_seconds": float("nan")},
            {"url": "http://0.0.0.0:8080/api/health"},
            {"url": "https://example.com/api/health"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    HealthConfig(**kwargs)

    def test_unit_file_and_metadata_roundtrip(self) -> None:
        svc = UnitFile("forecast-data-web.service", "[Unit]\nDescription=web\n")
        tmr = UnitFile("forecast-data-backup.timer", "[Unit]\nDescription=tmr\n")
        self.assertTrue(svc.is_service and not svc.is_timer)
        self.assertTrue(tmr.is_timer and not tmr.is_service)
        with self.assertRaises(ValueError):
            UnitFile("sshd.service", "[Unit]\n")
        with self.assertRaises(ValueError):
            UnitFile("forecast-data-web.service", "   ")

        meta = ReleaseMetadata(
            release_id="20261208T031500Z-a1b2c3d4e5f6",
            sha="a1b2c3d4e5f6" * 3 + "abcd",
            deployed_at_utc="2026-12-08T03:15:00+00:00",
            req_hash="0123456789abcdef",
            units=("forecast-data-web.service",),
        )
        self.assertEqual(ReleaseMetadata.from_dict(meta.to_dict()), meta)
        self.assertTrue(HealthOutcome(True, 1, 200, "ok").healthy)
        self.assertEqual(ApplySummary("bootstrap", None, (), (), (), False).release_id, "bootstrap")
        self.assertTrue(DeployOutcome(True, "bootstrap", None).ok)


if __name__ == "__main__":
    unittest.main()
