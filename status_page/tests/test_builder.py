from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from forecast_common.testing import FakeClock
from status_page.builder import BuildConfig, BuildError, SiteBuilder
from status_page.collectors.base import (
    CollectionContext,
    CollectionResult,
    SectionCollector,
    SectionDescriptor,
)
from status_page.collectors.external import ExternalSnapshotCollector
from status_page.collectors.overview import OverviewCollector
from status_page.history_store import FileSystemHistoryStore
from status_page.models import GitMetadata, HistoryPoint, SectionCategory, SectionSnapshot, SectionStatus
from status_page.registry import CollectorRegistry, create_default_registry
from status_page.tests.fakes import FakeGitReader, InMemoryHistoryStore
from status_page.validator import ValidationError, validate_bundle

_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
_SHORT = "a1b2c3d"
_T0 = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone.utc)
_T1 = datetime(2026, 12, 8, 4, 0, 0, tzinfo=timezone.utc)


class _FailingCollector(SectionCollector):
    def __init__(self, section_id: str = "broken") -> None:
        self._descriptor = SectionDescriptor(
            section_id=section_id,
            category=SectionCategory.QUALITY,
            title="Broken Section",
            description="Always raises for isolation testing.",
            mode="in_ci",
        )

    @property
    def descriptor(self) -> SectionDescriptor:
        return self._descriptor

    def collect(self, context: CollectionContext) -> CollectionResult:
        raise RuntimeError("collector exploded")


class SiteBuilderTest(unittest.TestCase):
    def test_end_to_end_build_persists_history_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_dir = root / "repo"
            contract_dir = repo_dir / "quality" / "contract"
            contract_dir.mkdir(parents=True)
            (contract_dir / "layers.json").write_text('{"schemaVersion": 1, "packages": []}\n', encoding="utf-8")
            (contract_dir / "allowlist.json").write_text('{"schemaVersion": 1, "entries": []}\n', encoding="utf-8")
            history_dir = root / "history"
            out_dir = root / "site-dist"
            clock = FakeClock(_T1)
            git = FakeGitReader(GitMetadata(_SHA, _SHORT, _T0))
            store = FileSystemHistoryStore(history_dir)
            builder = SiteBuilder(create_default_registry(), store, clock, git)

            cfg = BuildConfig(
                repo_dir=repo_dir,
                out_dir=out_dir,
                trigger="push",
                app_version="1.2.3",
            )
            first = builder.build(cfg)

            self.assertEqual(first.manifest_path, out_dir / "data" / "manifest.json")
            self.assertEqual(len(first.snapshots), 8)
            self.assertEqual(first.collector_errors, {})
            self.assertEqual(len(store.load_history("overview")), 1)
            self.assertEqual(len(store.load_history("code_quality")), 1)
            self.assertEqual(len(first.snapshots[0].history), 1)
            self.assertTrue((history_dir / "meta.json").is_file())
            self.assertFalse(list(out_dir.rglob("*.tmp")))

            validated = validate_bundle(out_dir)
            self.assertEqual(validated, first.manifest)

            clock.advance(3600)
            second = builder.build(cfg)
            self.assertEqual(len(store.load_history("overview")), 2)
            self.assertEqual(len(second.snapshots[0].history), 2)
            self.assertNotEqual(
                first.manifest.sections[0].content_hash,
                second.manifest.sections[0].content_hash,
            )

    def test_collector_exception_isolates_unless_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            clock = FakeClock(_T1)
            git = FakeGitReader(GitMetadata(_SHA, _SHORT, _T0))
            store = InMemoryHistoryStore()
            reg = CollectorRegistry((OverviewCollector(), _FailingCollector()))
            builder = SiteBuilder(reg, store, clock, git)

            res = builder.build(BuildConfig(repo_dir=Path(tmp), out_dir=out_dir))
            self.assertIn("broken", res.collector_errors)
            by_id = {snap.section_id: snap for snap in res.snapshots}
            self.assertEqual(by_id["overview"].status, SectionStatus.OK)
            self.assertEqual(by_id["broken"].status, SectionStatus.ERROR)
            self.assertEqual(by_id["broken"].payload["errorType"], "RuntimeError")
            self.assertIsNone(store.load_latest("broken"))
            validate_bundle(out_dir)

            strict_out = Path(tmp) / "strict-out"
            with self.assertRaises(BuildError):
                builder.build(BuildConfig(repo_dir=Path(tmp), out_dir=strict_out, strict=True))
            self.assertFalse((strict_out / "data" / "manifest.json").exists())

    def test_write_history_false_leaves_store_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            store = InMemoryHistoryStore()
            builder = SiteBuilder(
                CollectorRegistry((OverviewCollector(),)),
                store,
                FakeClock(_T1),
                FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)),
            )

            res = builder.build(
                BuildConfig(repo_dir=Path(tmp), out_dir=out_dir, write_history=False)
            )
            self.assertEqual(len(res.snapshots[0].history), 1)
            self.assertEqual(store.load_history("overview"), ())
            self.assertIsNone(store.load_latest("overview"))
            self.assertIsNone(store.meta_updated_at)

            store.append_history("overview", res.snapshots[0].history[0])
            res2 = builder.build(
                BuildConfig(repo_dir=Path(tmp), out_dir=out_dir, write_history=False)
            )
            self.assertEqual(len(res2.snapshots[0].history), 1)

    def test_separate_write_history_store_only_emits_generated_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            read_store = InMemoryHistoryStore()
            write_store = InMemoryHistoryStore()
            prior_overview = HistoryPoint("p0", _T0, {"trigger": "push"})
            read_store.append_history("overview", prior_overview)
            ext_snap = SectionSnapshot(
                section_id="pipeline_health",
                category=SectionCategory.PIPELINE,
                title="Data Pipeline Health",
                generated_at=_T0,
                status=SectionStatus.OK,
                summary="pipeline ok",
                payload={"ok": True},
            )
            read_store.save_latest(ext_snap)
            reg = CollectorRegistry((
                OverviewCollector(),
                ExternalSnapshotCollector(
                    "pipeline_health", SectionCategory.PIPELINE, "Data Pipeline Health", "Pipeline metrics.",
                ),
            ))
            builder = SiteBuilder(
                reg, read_store, FakeClock(_T1), FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)),
                write_history_store=write_store,
            )

            res = builder.build(BuildConfig(repo_dir=Path(tmp), out_dir=out_dir))
            by_id = {snap.section_id: snap for snap in res.snapshots}
            self.assertEqual(len(by_id["overview"].history), 2)
            self.assertEqual(by_id["pipeline_health"].summary, "pipeline ok")
            self.assertEqual(read_store.load_history("overview"), (prior_overview,))
            self.assertIsNone(read_store.meta_updated_at)
            self.assertEqual(len(write_store.load_history("overview")), 1)
            self.assertIsNotNone(write_store.load_latest("overview"))
            self.assertIsNone(write_store.load_latest("pipeline_health"))
            self.assertEqual(write_store.load_history("pipeline_health"), ())
            self.assertEqual(write_store.meta_updated_at, _T1)

    def test_reuse_in_ci_reuses_cached_in_ci_and_refreshes_external(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            store = InMemoryHistoryStore()
            cached_broken = SectionSnapshot(
                section_id="broken", category=SectionCategory.QUALITY, title="Broken Section",
                generated_at=_T0, status=SectionStatus.OK, summary="cached quality",
                payload={"cached": True}, history=(),
            )
            cached_pt = HistoryPoint("p0", _T0, {"ok": 1})
            store.save_latest(cached_broken)
            store.append_history("broken", cached_pt)
            ext_snap = SectionSnapshot(
                section_id="active_model", category=SectionCategory.FORECASTING, title="Active Forecaster",
                generated_at=_T1, status=SectionStatus.OK, summary="fresh active model",
                payload={"fresh": True}, history=(),
            )
            store.save_latest(ext_snap)
            reg = CollectorRegistry((
                _FailingCollector("broken"),
                OverviewCollector(),
                ExternalSnapshotCollector("active_model", SectionCategory.FORECASTING, "Active Forecaster", "Live."),
            ))
            builder = SiteBuilder(reg, store, FakeClock(_T1), FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)))
            cfg = BuildConfig(repo_dir=Path(tmp), out_dir=out_dir, write_history=False, reuse_in_ci=True)
            res = builder.build(cfg)
            by_id = {snap.section_id: snap for snap in res.snapshots}
            self.assertEqual(res.collector_errors, {})
            self.assertEqual(by_id["broken"].summary, "cached quality")
            self.assertEqual(by_id["broken"].history, (cached_pt,))
            self.assertEqual(by_id["overview"].status, SectionStatus.OK)
            self.assertEqual(by_id["active_model"].summary, "fresh active model")
            validate_bundle(out_dir)

    def test_publishes_and_validates_horizon_companion_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            store = InMemoryHistoryStore()
            store.save_latest(SectionSnapshot(
                section_id="active_model", category=SectionCategory.FORECASTING, title="Active Forecaster",
                generated_at=_T1, status=SectionStatus.OK, summary="1h ok", payload={"horizonSeconds": 3600}, history=(),
            ))
            store.save_latest(SectionSnapshot(
                section_id="active_model_1w", category=SectionCategory.FORECASTING, title="Active Forecaster (1w)",
                generated_at=_T1, status=SectionStatus.OK, summary="1w ok",
                payload={"activeForecaster": {"forecasterId": "seasonal@1"}, "blendedWindows": {"30d": {"coveragePct": 99.8, "normalizedPinballPct": 0.4, "exceedanceCount": 2}}},
                history=(),
            ))
            store.save_latest(SectionSnapshot(
                section_id="models", category=SectionCategory.FORECASTING, title="Model Performance",
                generated_at=_T1, status=SectionStatus.OK, summary="models 1h", payload={"leaderboard": []}, history=(),
            ))
            store.save_latest(SectionSnapshot(
                section_id="models_1w", category=SectionCategory.FORECASTING, title="Model Performance (1w)",
                generated_at=_T1, status=SectionStatus.OK, summary="models 1w",
                payload={
                    "leaderboard": [
                        {"modelAlias": "balanced", "seriesId": "heatpump/fleet_total", "normalizedPinballPct": 0.025},
                        {"modelAlias": "balanced", "seriesId": "nz_emi/total/NZ", "normalizedPinballPct": 0.006},
                        {"modelAlias": "nz_only_best", "seriesId": "heatpump/fleet_total", "normalizedPinballPct": 0.032},
                        {"modelAlias": "nz_only_best", "seriesId": "nz_emi/total/NZ", "normalizedPinballPct": 0.005},
                    ],
                    "skippedModels": [{"modelAlias": "flowstate"}],
                    "recentRuns": [{"bestModelAlias": "nz_only_best"}],
                },
                history=(),
            ))
            reg = CollectorRegistry((
                ExternalSnapshotCollector("active_model", SectionCategory.FORECASTING, "Active Forecaster", "Live."),
                ExternalSnapshotCollector("models", SectionCategory.FORECASTING, "Model Performance", "Backtests."),
            ))
            builder = SiteBuilder(reg, store, FakeClock(_T1), FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)))
            res = builder.build(BuildConfig(repo_dir=Path(tmp), out_dir=out_dir, write_history=False))
            self.assertEqual([s.section_id for s in res.manifest.sections], ["active_model", "models"])
            self.assertTrue((out_dir / "data" / "sections" / "active_model_1w.json").is_file())
            self.assertTrue((out_dir / "data" / "sections" / "models_1w.json").is_file())
            am_raw = json.loads((out_dir / "data" / "sections" / "active_model.json").read_text(encoding="utf-8"))
            self.assertEqual(am_raw["payload"]["horizons"][0]["sectionId"], "active_model_1w")
            self.assertEqual(am_raw["payload"]["horizons"][0]["activeForecasterId"], "seasonal@1")
            models_raw = json.loads((out_dir / "data" / "sections" / "models.json").read_text(encoding="utf-8"))
            self.assertEqual(models_raw["payload"]["horizons"][0]["bestModelAlias"], "balanced")
            validate_bundle(out_dir)
            (out_dir / "data" / "sections" / "models_1w.json").unlink()
            with self.assertRaises(ValidationError):
                validate_bundle(out_dir)

    def _seed_active_model_companions(self, store: InMemoryHistoryStore) -> None:
        store.save_latest(SectionSnapshot(
            section_id="active_model", category=SectionCategory.FORECASTING, title="Active Forecaster",
            generated_at=_T1, status=SectionStatus.OK, summary="root", payload={"horizonSeconds": 3600}, history=(),
        ))
        headroom_60 = [{"maxMarginPct": 2.5 if i == 5 else (-10.0 + (i % 4))} for i in range(60)]
        store.save_latest(SectionSnapshot(
            section_id="active_model_1h", category=SectionCategory.FORECASTING, title="Active Forecaster (1h)",
            generated_at=_T1, status=SectionStatus.OK, summary="1h ok",
            payload={"blendedWindows": {"30d": {"evaluatedSlots": 100, "scoredSlots": 120}}, "headroom30d": [{"maxMarginPct": -3.1234}, {"maxMarginPct": 0.5}]},
            history=(),
        ))
        store.save_latest(SectionSnapshot(
            section_id="active_model_1w", category=SectionCategory.FORECASTING, title="Active Forecaster (1w)",
            generated_at=_T1, status=SectionStatus.OK, summary="1w ok",
            payload={"blendedWindows": {"30d": {"evaluatedSlots": 800, "scoredSlots": 864}}, "headroom30d": headroom_60},
            history=(),
        ))
        store.save_latest(SectionSnapshot(
            section_id="active_model_1m", category=SectionCategory.FORECASTING, title="Active Forecaster (1m)",
            generated_at=_T1, status=SectionStatus.OK, summary="1m legacy",
            payload={"blendedWindows": {"30d": {"coveragePct": 99.5}}}, history=(),
        ))

    def test_horizon_companions_include_denominators_and_peak_preserving_headroom_spark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            store = InMemoryHistoryStore()
            self._seed_active_model_companions(store)
            reg = CollectorRegistry((ExternalSnapshotCollector("active_model", SectionCategory.FORECASTING, "Active Forecaster", "Live."),))
            builder = SiteBuilder(reg, store, FakeClock(_T1), FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)))
            builder.build(BuildConfig(repo_dir=Path(tmp), out_dir=out_dir, write_history=False))
            am_raw = json.loads((out_dir / "data" / "sections" / "active_model.json").read_text(encoding="utf-8"))
            by_slug = {h["slug"]: h for h in am_raw["payload"]["horizons"]}
            self.assertEqual((by_slug["1h"]["evaluatedSlots30d"], by_slug["1h"]["scoredSlots30d"]), (100, 120))
            self.assertEqual(by_slug["1h"]["headroomSpark30d"], [-3.123, 0.5])
            self.assertEqual((by_slug["1w"]["evaluatedSlots30d"], by_slug["1w"]["scoredSlots30d"]), (800, 864))
            self.assertEqual(len(by_slug["1w"]["headroomSpark30d"]), 30)
            self.assertEqual(by_slug["1w"]["headroomSpark30d"][2], 2.5)
            self.assertIsNone(by_slug["1m"]["evaluatedSlots30d"])
            self.assertIsNone(by_slug["1m"]["scoredSlots30d"])
            self.assertEqual(by_slug["1m"]["headroomSpark30d"], [])
            validate_bundle(out_dir)


class ValidateBundleTest(unittest.TestCase):
    def _build_valid(self, out_dir: Path) -> None:
        builder = SiteBuilder(
            CollectorRegistry((OverviewCollector(),)),
            InMemoryHistoryStore(),
            FakeClock(_T1),
            FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)),
        )
        builder.build(BuildConfig(repo_dir=out_dir, out_dir=out_dir))

    def test_rejects_missing_manifest_and_missing_section_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with self.assertRaises(ValidationError):
                validate_bundle(out_dir)

            self._build_valid(out_dir)
            (out_dir / "data" / "sections" / "overview.json").unlink()
            with self.assertRaises(ValidationError) as ctx:
                validate_bundle(out_dir)
            self.assertTrue(any("Missing section file" in err for err in ctx.exception.errors))

    def test_rejects_hash_mismatch_and_schema_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self._build_valid(out_dir)
            sec_path = out_dir / "data" / "sections" / "overview.json"
            raw = json.loads(sec_path.read_text(encoding="utf-8"))
            raw["summary"] = "tampered summary"
            sec_path.write_text(json.dumps(raw), encoding="utf-8")

            with self.assertRaises(ValidationError) as ctx:
                validate_bundle(out_dir)
            self.assertTrue(any("Content hash mismatch" in err for err in ctx.exception.errors))

            manifest_path = out_dir / "data" / "manifest.json"
            m_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_raw["schemaVersion"] = 999
            manifest_path.write_text(json.dumps(m_raw), encoding="utf-8")
            with self.assertRaises(ValidationError) as ctx2:
                validate_bundle(out_dir)
            self.assertTrue(any("schemaVersion" in err for err in ctx2.exception.errors))

    def test_rejects_corrupt_json_non_objects_and_metadata_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self._build_valid(out_dir)
            manifest_path = out_dir / "data" / "manifest.json"
            sec_path = out_dir / "data" / "sections" / "overview.json"

            m_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_raw["sections"][0]["summary"] = "drifted summary"
            manifest_path.write_text(json.dumps(m_raw), encoding="utf-8")
            with self.assertRaises(ValidationError) as drift_ctx:
                validate_bundle(out_dir)
            self.assertTrue(any("metadata drift" in err for err in drift_ctx.exception.errors))

            self._build_valid(out_dir)
            s_raw = json.loads(sec_path.read_text(encoding="utf-8"))
            s_raw["schemaVersion"] = 99
            sec_path.write_text(json.dumps(s_raw), encoding="utf-8")
            with self.assertRaises(ValidationError) as sec_ver_ctx:
                validate_bundle(out_dir)
            self.assertTrue(any("schemaVersion" in err for err in sec_ver_ctx.exception.errors))

            sec_path.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValidationError) as bad_sec_ctx:
                validate_bundle(out_dir)
            self.assertTrue(any("Invalid section file" in err for err in bad_sec_ctx.exception.errors))

            manifest_path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValidationError):
                validate_bundle(out_dir)
            manifest_path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValidationError):
                validate_bundle(out_dir)
            manifest_path.write_text("{bad", encoding="utf-8")
            with self.assertRaises(ValidationError):
                validate_bundle(out_dir)

    def test_copies_and_validates_trace_shards_and_rejects_missing_or_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            store = InMemoryHistoryStore()
            fname = "active_model_1h--hp-12345678.json"
            trace_path = f"data/traces/{fname}"
            store.save_trace_raw(fname, '{"seriesId":"heatpump/fleet_total"}')
            store.save_latest(
                SectionSnapshot(
                    "active_model", SectionCategory.FORECASTING, "Active Forecaster", _T1,
                    SectionStatus.OK, "ok",
                    payload={"series": [{"seriesId": "heatpump/fleet_total", "tracePath": trace_path}]},
                )
            )
            reg = CollectorRegistry()
            reg.register(ExternalSnapshotCollector("active_model", SectionCategory.FORECASTING, "Active Forecaster", "desc"))
            builder = SiteBuilder(reg, store, FakeClock(_T1), FakeGitReader(GitMetadata(_SHA, _SHORT, _T0)))
            builder.build(BuildConfig(Path(tmp), out_dir, write_history=False))
            shard_file = out_dir / trace_path
            self.assertTrue(shard_file.is_file())
            validate_bundle(out_dir)

            shard_file.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValidationError) as bad_ctx:
                validate_bundle(out_dir)
            self.assertTrue(any("Invalid trace shard" in err for err in bad_ctx.exception.errors))

            shard_file.unlink()
            with self.assertRaises(ValidationError) as miss_ctx:
                validate_bundle(out_dir)
            self.assertTrue(any("Missing trace shard" in err for err in miss_ctx.exception.errors))


if __name__ == "__main__":
    unittest.main()
