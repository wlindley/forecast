"""Boundary and end-to-end CLI tests for `backtesting.cli` and `python3 -m backtesting`."""
from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from forecast_common.testing import FakeClock
from forecasting import (
    ArtifactProvenance,
    LocalForecasterStore,
    PersistenceForecaster,
    SeriesRef,
    default_registry,
)

from backtesting import compute_spec_sha256, load_experiment_spec
from backtesting.cli import main
from backtesting.tests.fixtures import T0, build_test_registry

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SMOKE_PRESET = REPO_ROOT / "backtesting" / "presets" / "canonical_smoke.yaml"
FIXED_NOW = datetime(2025, 12, 10, 12, 0, tzinfo=timezone.utc)


def _invoke(argv: list[str], **kwargs: object) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        argv,
        env=kwargs.pop("env", {}),  # type: ignore[arg-type]
        clock=kwargs.pop("clock", FakeClock(FIXED_NOW)),  # type: ignore[arg-type]
        stream=out,
        err_stream=err,
        **kwargs,  # type: ignore[arg-type]
    )
    return code, out.getvalue(), err.getvalue()


class CliInspectCommandsTest(unittest.TestCase):
    def test_validate_spec_live_canonical_smoke_preset_and_errors(self) -> None:
        spec = load_experiment_spec(SMOKE_PRESET)
        self.assertEqual(spec.name, "canonical_smoke")
        self.assertEqual([s.canonical_id for s in spec.series], ["heatpump/fleet_total", "nz_emi/total/NZ"])
        self.assertEqual(spec.horizons_seconds, (3600,))
        self.assertEqual(spec.target_quantiles, (0.999,))
        expected_sha = compute_spec_sha256(spec)

        code, stdout, stderr = _invoke(["validate-spec", str(SMOKE_PRESET)])
        self.assertEqual(code, 0, stderr)
        self.assertIn("Valid spec canonical_smoke", stdout)
        self.assertIn(f"sha256={expected_sha}", stdout)

        jcode, jout, jerr = _invoke(["validate-spec", str(SMOKE_PRESET), "--json"])
        self.assertEqual(jcode, 0, jerr)
        parsed = json.loads(jout)
        self.assertEqual(parsed, {"name": "canonical_smoke", "mode": "verify", "models": 1, "series": 2, "sha256": expected_sha})

        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp) / "bad.yaml"
            bad.write_text("name: broken\nmode: verify\n", encoding="utf-8")
            ecode, _, eerr = _invoke(["validate-spec", str(bad)])
            self.assertNotEqual(ecode, 0)
            self.assertIn("Error:", eerr)

        mcode, _, merr = _invoke(["validate-spec", str(SMOKE_PRESET.parent / "missing.yaml")])
        self.assertNotEqual(mcode, 0)
        self.assertIn("Error:", merr)

    def test_list_command_text_and_json_with_direct_and_trainable_registries(self) -> None:
        code, stdout, stderr = _invoke(["list"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("Direct forecasters:", stdout)
        self.assertIn("persistence (v1)", stdout)
        self.assertIn("mstl_block_bootstrap", stdout)
        self.assertIn("empirical_copula", stdout)
        self.assertIn("pinball_kw (lower_is_better)", stdout)
        self.assertIn("coverage_pct (higher_is_better)", stdout)

        reg = build_test_registry()
        jcode, jout, jerr = _invoke(["list", "--json"], forecaster_registry=reg)
        self.assertEqual(jcode, 0, jerr)
        payload = json.loads(jout)
        self.assertEqual([m["name"] for m in payload["direct_forecasters"]], ["persistence"])
        self.assertEqual([m["name"] for m in payload["trainable_forecasters"]], ["quantile_margin"])
        self.assertIn("mstl_block_bootstrap", payload["generators"])
        self.assertIn("pinball_kw", [m["name"] for m in payload["metrics"]])

    def test_list_artifacts_empty_populated_env_default_and_missing_dir_error(self) -> None:
        ecode, _, eerr = _invoke(["list-artifacts"])
        self.assertNotEqual(ecode, 0)
        self.assertIn("--artifacts-dir is required", eerr)

        with tempfile.TemporaryDirectory() as tmp:
            art_dir = pathlib.Path(tmp) / "artifacts"
            code0, out0, err0 = _invoke(["list-artifacts", "--artifacts-dir", str(art_dir)])
            self.assertEqual(code0, 0, err0)
            self.assertEqual(out0.strip(), "(no artifacts)")

            store = LocalForecasterStore(art_dir, default_registry())
            prov = ArtifactProvenance(
                "pers-001", SeriesRef("heatpump", "fleet_total"), T0, 3600, 0.999, T0 + 300,
            )
            store.save(PersistenceForecaster(), prov)

            code1, out1, err1 = _invoke(["list-artifacts", "--artifacts-dir", str(art_dir)])
            self.assertEqual(code1, 0, err1)
            self.assertIn("pers-001", out1)
            self.assertIn("heatpump/fleet_total", out1)

            jcode, jout, jerr = _invoke(
                ["list-artifacts", "--json"], env={"FORECAST_BACKTEST_DIR": tmp},
            )
            self.assertEqual(jcode, 0, jerr)
            items = json.loads(jout)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["artifact_id"], "pers-001")

    def test_module_entrypoint_runs_validate_spec_via_subprocess(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "backtesting", "validate-spec", str(SMOKE_PRESET)],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Valid spec canonical_smoke", proc.stdout)


if __name__ == "__main__":
    unittest.main()
