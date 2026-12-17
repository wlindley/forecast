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
            snap1 = json.loads(full_snap.read_text(encoding="utf-8"))
            self.assertEqual({r["modelAlias"] for r in snap1["payload"]["leaderboard"]}, {"persistence", "heavy_model"})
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


if __name__ == "__main__":
    unittest.main()
