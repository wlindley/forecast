from __future__ import annotations

from datetime import date, datetime, timezone
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS, DuckDbParquetStore
from forecast_data.models import Entity, HierarchyEntry, Observation, Quality
from forecast_data.state import StateDb
from forecasting import ComputeTier, ForecasterRegistry

from backtesting.cli import main
from backtesting.tests.fixtures import T0, QuantileMarginForecaster, RecordingObjectStore, build_test_registry


def _seed_parquet_dir(data_dir: Path, *, days: int = 5) -> None:
    store = DuckDbParquetStore(data_dir)
    steps = days * 288
    with StateDb(store.state_db_path) as db:
        db.replace_entity_hierarchy("nz_emi", [HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1))])
        db.upsert_entities([
            Entity("heatpump", "HP1", "Site 1", (), T0 - 86400, T0 + steps * INTERVAL_SECONDS),
            Entity("nz_emi", "OTA2201", "Otahuhu", (), T0 - 86400, T0 + steps * INTERVAL_SECONDS),
        ])
    obs: list[Observation] = []
    for i in range(steps):
        ts = T0 + i * INTERVAL_SECONDS
        wave = 10.0 * math.sin(2.0 * math.pi * (i % 288) / 288.0)
        obs.append(Observation(ts, "heatpump", "HP1", round(50.0 + wave, 4), False, Quality.RECONCILED))
        obs.append(Observation(ts, "nz_emi", "OTA2201", round(200.0 + 2.0 * wave, 4), False, Quality.RECONCILED))
    store.write_observations(obs)


def _invoke(
    argv: list[str], *, reg: ForecasterRegistry, clock: FakeClock, obj_store: RecordingObjectStore | None = None
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(argv, env={}, clock=clock, forecaster_registry=reg, object_store=obj_store, stream=out, err_stream=err)
    return code, out.getvalue(), err.getvalue()


class ShardedCliPipelineTest(unittest.TestCase):
    def test_prepare_run_and_partial_merge_preserves_stale_previous_model(self) -> None:
        reg = build_test_registry()
        heavy_fc = QuantileMarginForecaster(5.0, name="heavy_model", compute_tier=ComputeTier.HEAVY)
        reg.register(heavy_fc.spec, lambda _p: heavy_fc)
        clock = FakeClock(datetime(2025, 12, 6, 0, 0, tzinfo=timezone.utc))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            _seed_parquet_dir(data_dir, days=5)
            bundle_dir = root / "bundle"
            code, out, err = _invoke(
                [
                    "prepare-shards", "--data-dir", str(data_dir), "--bundle-dir", str(bundle_dir),
                    "--run-id", "gha-10", "--mode", "verify", "--models", "persistence,heavy_model",
                    "--series", "heatpump/fleet_total", "--start-date", "2025-12-02", "--end-date", "2025-12-05",
                    "--initial-train-days", "1", "--stride-seconds", "3600", "--json",
                ],
                reg=reg, clock=clock,
            )
            self.assertEqual(code, 0, err)
            prep = json.loads(out)
            self.assertTrue(prep["has_shards"])
            self.assertEqual([e["shard_id"] for e in prep["matrix"]["include"]], ["fast-baselines", "heavy_model"])

            shards_dir = root / "shards"
            for sid in ("fast-baselines", "heavy_model"):
                rc, _, rerr = _invoke(
                    ["run-shard", "--bundle-dir", str(bundle_dir), "--shard-id", sid, "--out-dir", str(shards_dir / sid), "--json"],
                    reg=reg, clock=clock,
                )
                self.assertEqual(rc, 0, rerr)
                self.assertTrue((shards_dir / sid / "traces.json").is_file())

            full_snap = root / "full-snap.json"
            mc, mout, merr = _invoke(
                [
                    "merge-shards", "--bundle-dir", str(bundle_dir), "--shards-dir", str(shards_dir),
                    "--out-dir", str(root / "merged-full"), "--snapshot-out", str(full_snap),
                    "--summary-md", str(root / "full.md"), "--json",
                ],
                reg=reg, clock=clock,
            )
            self.assertEqual(mc, 0, merr)
            self.assertTrue(json.loads(mout)["has_results"])
            self.assertTrue((root / "merged-full" / "traces.json").is_file())
            self.assertFalse((root / "merged-full" / "predictions.csv").exists())
            snap1 = json.loads(full_snap.read_text(encoding="utf-8"))
            self.assertEqual({r["modelAlias"] for r in snap1["payload"]["leaderboard"]}, {"persistence", "heavy_model"})
            self.assertEqual({t["modelAlias"] for t in snap1["payload"]["traces"]}, {"persistence", "heavy_model"})
            for tr in snap1["payload"]["traces"]:
                self.assertTrue(tr["tracePath"].startswith("data/traces/models_1h--"))
                self.assertTrue((root / "traces" / tr["tracePath"].split("/")[-1]).is_file())
            self.assertEqual(snap1["payload"]["latestRun"]["failedModels"], [])

            partial_shards = root / "partial-shards"
            (partial_shards / "backtest-shard-11-fast-baselines").mkdir(parents=True)
            for fname in ("run_result.json", "predictions.csv"):
                (partial_shards / "backtest-shard-11-fast-baselines" / fname).write_text(
                    (shards_dir / "fast-baselines" / fname).read_text(encoding="utf-8"), encoding="utf-8"
                )
            partial_snap = root / "partial-snap.json"
            partial_md = root / "partial.md"
            pc, pout, perr = _invoke(
                [
                    "merge-shards", "--bundle-dir", str(bundle_dir), "--shards-dir", str(partial_shards),
                    "--out-dir", str(root / "merged-partial"), "--snapshot-out", str(partial_snap),
                    "--previous-snapshot", str(full_snap), "--summary-md", str(partial_md),
                    "--allow-partial", "--json",
                ],
                reg=reg, clock=clock,
            )
            self.assertEqual(pc, 0, perr)
            p_payload = json.loads(pout)
            self.assertTrue(p_payload["passes"][0]["is_partial"])
            self.assertEqual(p_payload["passes"][0]["missing_models"], ["heavy_model"])
            snap2 = json.loads(partial_snap.read_text(encoding="utf-8"))
            self.assertEqual(snap2["payload"]["latestRun"]["failedModels"], ["heavy_model"])
            self.assertEqual({r["modelAlias"] for r in snap2["payload"]["leaderboard"]}, {"persistence", "heavy_model"})
            self.assertIn("Partial run", partial_md.read_text(encoding="utf-8"))


    def test_multi_horizon_prepare_skips_incompatible_heavy_shards_and_merges_all_passes(self) -> None:
        from forecasting import Forecast, ForecastContext, Forecaster, ForecasterSpec, ForecastRequest, HistorySpec

        class _ShortHeavy(Forecaster):
            def __init__(self) -> None:
                self._spec = ForecasterSpec("short_heavy", "1", HistorySpec(3600), compute_tier=ComputeTier.HEAVY)

            @property
            def spec(self) -> ForecasterSpec:
                return self._spec

            def can_predict(self, horizon_seconds: int, *, available_history_seconds: int | None = None) -> tuple[bool, str | None]:
                return (False, "capped at 1h") if horizon_seconds > 3600 else (True, None)

            def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
                pt = context.target.latest_valid
                return None if pt is None or pt.load_kw is None else Forecast(context.series, request.origin_utc, request.horizon_seconds, request.target_quantile, pt.load_kw, "short_heavy", "1")

        reg = build_test_registry()
        reg.register(_ShortHeavy().spec, lambda _p: _ShortHeavy())
        clock = FakeClock(datetime(2025, 12, 6, 0, 0, tzinfo=timezone.utc))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            _seed_parquet_dir(data_dir, days=5)
            bundle_dir = root / "bundle"
            code, out, err = _invoke(
                [
                    "prepare-shards", "--data-dir", str(data_dir), "--bundle-dir", str(bundle_dir),
                    "--run-id", "gha-mh", "--mode", "verify", "--models", "persistence,short_heavy",
                    "--series", "heatpump/fleet_total", "--horizon-seconds", "1h,7200",
                    "--start-date", "2025-12-02", "--end-date", "2025-12-05",
                    "--initial-train-days", "1", "--stride-seconds", "3600", "--json",
                ],
                reg=reg, clock=clock,
            )
            self.assertEqual(code, 0, err)
            shard_ids = [e["shard_id"] for e in json.loads(out)["matrix"]["include"]]
            self.assertEqual(shard_ids, ["h1h-fast-baselines", "h1h-short_heavy", "h2h-fast-baselines"])
            shards_dir = root / "shards"
            for sid in shard_ids:
                rc, _, rerr = _invoke(
                    ["run-shard", "--bundle-dir", str(bundle_dir), "--shard-id", sid, "--out-dir", str(shards_dir / sid)],
                    reg=reg, clock=clock,
                )
                self.assertEqual(rc, 0, rerr)
            snap_out = root / "models-1h.json"
            snap_dir = root / "horizon-snaps"
            mc, mout, merr = _invoke(
                [
                    "merge-shards", "--bundle-dir", str(bundle_dir), "--shards-dir", str(shards_dir),
                    "--out-dir", str(root / "merged"), "--snapshot-out", str(snap_out),
                    "--snapshot-dir", str(snap_dir), "--json",
                ],
                reg=reg, clock=clock,
            )
            self.assertEqual(mc, 0, merr)
            merged = json.loads(mout)
            self.assertEqual([p["pass_name"] for p in merged["passes"]], ["h1h", "h2h"])
            snap = json.loads(snap_out.read_text(encoding="utf-8"))
            self.assertEqual(snap["payload"]["latestRun"]["horizonsSeconds"], [3600])
            snap_1h = json.loads((snap_dir / "models_1h.json").read_text(encoding="utf-8"))
            snap_2h = json.loads((snap_dir / "models_2h.json").read_text(encoding="utf-8"))
            self.assertEqual(snap_1h["sectionId"], "models_1h")
            self.assertEqual(snap_2h["sectionId"], "models_2h")
            self.assertEqual([s["modelAlias"] for s in snap_2h["payload"]["skippedModels"]], ["short_heavy"])
            h2h_res = json.loads((root / "merged" / "h2h" / "run_result.json").read_text(encoding="utf-8"))
            self.assertEqual([s["model_alias"] for s in h2h_res["skipped_models"]], ["short_heavy"])

    def test_schedule_event_runs_verify_and_train_and_verify_per_horizon(self) -> None:
        reg = build_test_registry()
        clock = FakeClock(datetime(2025, 12, 6, 0, 0, tzinfo=timezone.utc))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            _seed_parquet_dir(data_dir, days=5)
            bundle_dir = root / "bundle"
            code, out, err = _invoke(
                [
                    "prepare-shards", "--event-name", "schedule", "--data-dir", str(data_dir),
                    "--bundle-dir", str(bundle_dir), "--run-id", "gha-sched", "--mode", "verify",
                    "--models", "all", "--series", "heatpump/fleet_total", "--horizon-seconds", "1h,7200",
                    "--start-date", "2025-12-02", "--end-date", "2025-12-05",
                    "--initial-train-days", "1", "--stride-seconds", "3600", "--json",
                ],
                reg=reg, clock=clock,
            )
            self.assertEqual(code, 0, err)
            shard_ids = [e["shard_id"] for e in json.loads(out)["matrix"]["include"]]
            self.assertEqual(
                shard_ids,
                [
                    "h1h-verify-fast-baselines", "h1h-train_and_verify-fast-baselines",
                    "h2h-verify-fast-baselines", "h2h-train_and_verify-fast-baselines",
                ],
            )
            shards_dir = root / "shards"
            for sid in shard_ids:
                rc, _, rerr = _invoke(
                    ["run-shard", "--bundle-dir", str(bundle_dir), "--shard-id", sid, "--out-dir", str(shards_dir / sid)],
                    reg=reg, clock=clock,
                )
                self.assertEqual(rc, 0, rerr)
            snap_out = root / "models.json"
            snap_dir = root / "horizon-snaps"
            mc, mout, merr = _invoke(
                [
                    "merge-shards", "--bundle-dir", str(bundle_dir), "--shards-dir", str(shards_dir),
                    "--out-dir", str(root / "merged"), "--snapshot-out", str(snap_out),
                    "--snapshot-dir", str(snap_dir), "--json",
                ],
                reg=reg, clock=clock,
            )
            self.assertEqual(mc, 0, merr)
            self.assertEqual(
                [p["pass_name"] for p in json.loads(mout)["passes"]],
                ["h1h-verify", "h1h-train_and_verify", "h2h-verify", "h2h-train_and_verify"],
            )
            for fname in ("models_1h.json", "models_2h.json"):
                snap = json.loads((snap_dir / fname).read_text(encoding="utf-8"))
                models = {r["modelName"] for r in snap["payload"]["leaderboard"]}
                self.assertIn("persistence", models)
                self.assertIn("quantile_margin", models)


if __name__ == "__main__":
    unittest.main()
