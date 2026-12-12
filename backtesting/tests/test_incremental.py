"""Boundary tests for `backtesting.incremental` (git diff, source resolution, window pinning, selection)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from forecasting import CandidateRecord, CandidateRegistry, CandidateSeriesScore

from backtesting.incremental import (
    collect_changed_files,
    resolve_model_source_path,
    resolve_pinned_window,
)
from backtesting.specs import ModelKind
from backtesting.tests.fixtures import SERIES_HP, SERIES_NZ, T0, build_test_registry

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_SERIES = (SERIES_HP.canonical_id, SERIES_NZ.canonical_id)
W1_START, W1_END = T0, T0 + 10 * 86400
W2_START, W2_END = T0 + 7 * 86400, T0 + 17 * 86400


def _make_record(
    model_name: str,
    model_version: str = "1",
    *,
    artifact_id: str | None = None,
    series_ids: tuple[str, ...] = CANONICAL_SERIES,
    horizon_seconds: int = 3600,
    target_quantile: float = 0.999,
    subset_start_utc: int = W1_START,
    subset_end_utc: int = W1_END,
    evaluated_at_utc: int = W1_END + 60,
    params: tuple[tuple[str, int], ...] = (),
) -> CandidateRecord:
    scores = tuple(CandidateSeriesScore(sid, 288, 288, 0.5, 0.0) for sid in series_ids)
    return CandidateRecord(
        forecaster_id=f"{model_name}@{model_version}",
        model_name=model_name,
        model_version=model_version,
        params=params,
        artifact_id=artifact_id,
        artifact_gcs_uri=f"gs://test-bucket/backtest-artifacts/{artifact_id}" if artifact_id else None,
        horizon_seconds=horizon_seconds,
        target_quantile=target_quantile,
        run_id="run-1",
        run_mode="train_and_verify" if artifact_id else "verify",
        spec_sha256="a" * 64,
        subset_start_utc=subset_start_utc,
        subset_end_utc=subset_end_utc,
        evaluated_at_utc=evaluated_at_utc,
        series_scores=scores,
    )


class GitChangedFilesTest(unittest.TestCase):
    def test_collect_changed_files_from_real_git_repo_and_injected_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for cmd in (
                ["git", "init", "-q"],
                ["git", "config", "user.email", "test@example.com"],
                ["git", "config", "user.name", "Test User"],
            ):
                subprocess.run(cmd, cwd=repo, check=True)
            (repo / "forecasting").mkdir()
            (repo / "forecasting" / "a.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
            (repo / "forecasting" / "a.py").write_text("x = 2\n", encoding="utf-8")
            (repo / "forecasting" / "b.py").write_text("y = 3\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "edit"], cwd=repo, check=True)

            changed = collect_changed_files(repo, "HEAD~1..HEAD")
            self.assertEqual(changed, frozenset({"forecasting/a.py", "forecasting/b.py"}))

        def fake_ok(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(["git"], 0, stdout="./forecasting\\m.py\n\nREADME.md\n", stderr="")

        self.assertEqual(
            collect_changed_files(REPO_ROOT, "HEAD~1..HEAD", run_cmd=fake_ok),
            frozenset({"forecasting/m.py", "README.md"}),
        )

        def fake_fail(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(["git"], 128, stdout="", stderr="unknown revision")

        with self.assertRaises(RuntimeError):
            collect_changed_files(REPO_ROOT, "HEAD~1..HEAD", run_cmd=fake_fail)

        for bad_range in ("", "  ", "--stat", "HEAD~1 HEAD", "HEAD\x00"):
            with self.assertRaises(ValueError):
                collect_changed_files(REPO_ROOT, bad_range, run_cmd=fake_ok)
        with self.assertRaises(TypeError):
            collect_changed_files("/tmp/repo", "HEAD~1..HEAD", run_cmd=fake_ok)  # type: ignore[arg-type]


class SourceResolutionAndWindowPinningTest(unittest.TestCase):
    def test_resolve_model_source_path_for_direct_trainable_and_external_root(self) -> None:
        reg = build_test_registry()
        self.assertEqual(
            resolve_model_source_path(reg, "persistence", ModelKind.DIRECT, REPO_ROOT),
            "forecasting/baselines/persistence.py",
        )
        self.assertEqual(
            resolve_model_source_path(reg, "seasonal_quantile", ModelKind.DIRECT, REPO_ROOT),
            "forecasting/baselines/seasonal_quantile.py",
        )
        self.assertEqual(
            resolve_model_source_path(reg, "quantile_margin", ModelKind.TRAINABLE, REPO_ROOT),
            "backtesting/tests/fixtures.py",
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(resolve_model_source_path(reg, "persistence", ModelKind.DIRECT, Path(tmp)))

    def test_resolve_pinned_window_prefers_freshest_canonical_end_and_validates(self) -> None:
        self.assertIsNone(resolve_pinned_window(None, series_ids=CANONICAL_SERIES))
        self.assertIsNone(resolve_pinned_window(CandidateRegistry(), series_ids=CANONICAL_SERIES))

        non_canon = CandidateRegistry(
            updated_at_utc=W2_END,
            candidates=(
                _make_record("persistence", horizon_seconds=7200, subset_start_utc=W2_START, subset_end_utc=W2_END),
                _make_record("seasonal_quantile", series_ids=(SERIES_HP.canonical_id,), subset_start_utc=W2_START, subset_end_utc=W2_END),
            ),
        )
        self.assertIsNone(resolve_pinned_window(non_canon, series_ids=CANONICAL_SERIES))

        # Backfill evaluated later on an older window (W1) must not pull the pinned window back from W2.
        mixed = CandidateRegistry(
            updated_at_utc=W2_END + 500,
            candidates=(
                _make_record("persistence", subset_start_utc=W1_START, subset_end_utc=W1_END, evaluated_at_utc=W2_END + 400),
                _make_record("seasonal_quantile", subset_start_utc=W2_START, subset_end_utc=W2_END, evaluated_at_utc=W2_END + 60),
            ),
        )
        self.assertEqual(resolve_pinned_window(mixed, series_ids=CANONICAL_SERIES), (W2_START, W2_END))

        with self.assertRaises(TypeError):
            resolve_pinned_window("bad", series_ids=CANONICAL_SERIES)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            resolve_pinned_window(None, series_ids=())
        with self.assertRaises(ValueError):
            resolve_pinned_window(None, series_ids=(SERIES_HP.canonical_id, SERIES_HP.canonical_id))
        with self.assertRaises(ValueError):
            resolve_pinned_window(None, series_ids=CANONICAL_SERIES, target_quantile=1.0)


if __name__ == "__main__":
    unittest.main()
