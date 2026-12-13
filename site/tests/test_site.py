"""CI and local verification gate for the `site/` TypeScript/React/Vite SPA.

User docs:
    Runs automatically as part of `python3 tools/run_tests.py` (and in GitHub
    Actions `unit-tests` with zero workflow edits) or directly via:
        python3 tools/run_tests.py site/tests

Maintainer docs:
    Resolves Node >= 20 (or downloads verified Node 22 LTS into user cache),
    syncs `site/node_modules` from `package-lock.json` via a SHA-256 stamp,
    generates a live `status_page` bundle into a temp directory, and runs
    `tsc --noEmit`, `vitest run` (including the live Python->TS contract test),
    and `vite build` with base-path safety assertions.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SITE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _SITE_DIR.parent
_SCRIPTS_DIR = _SITE_DIR / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from node_toolchain import NodeToolchain, ensure_node_toolchain  # noqa: E402

_LOCK_STAMP = _SITE_DIR / "node_modules" / ".forecast-lock-sha256"


def _lockfile_sha256() -> str:
    return hashlib.sha256((_SITE_DIR / "package-lock.json").read_bytes()).hexdigest()


def _run_checked(cmd: list[str], *, cwd: Path, env: dict[str, str], label: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        output = (proc.stdout + proc.stderr).strip()
        raise AssertionError(f"{label} failed (exit {proc.returncode}):\n{output}")
    return proc


def _ensure_node_modules(tc: NodeToolchain) -> None:
    expected = _lockfile_sha256()
    if _LOCK_STAMP.is_file() and _LOCK_STAMP.read_text(encoding="utf-8").strip() == expected:
        return
    _run_checked(
        [str(tc.npm_bin), "--prefix", str(_SITE_DIR), "ci", "--no-audit", "--no-fund"],
        cwd=_REPO_ROOT,
        env=dict(tc.env),
        label="npm ci",
    )
    _LOCK_STAMP.write_text(expected + "\n", encoding="utf-8")


def _seed_code_review_snapshot(history_dir: Path, env: dict[str, str]) -> None:
    """Emit a real Python `code_review` snapshot into `history_dir` for TS contract testing."""
    script = (
        "from datetime import datetime, timezone; from pathlib import Path; "
        "from code_review import DIMENSION_IDS, DimensionScore, Finding, ModuleProxies, ModuleReview, Polarity, QuotaUsage, load_default_rubric; "
        "from code_review.proxies import D1Proxy, D2Proxy, D3Proxy, D4Proxy; "
        "from code_review.snapshot_builder import build_code_review_snapshot, make_judge_health; "
        "from status_page import FileSystemHistoryStore, GitMetadata; "
        "now = datetime.now(timezone.utc); rubric = load_default_rubric(); "
        "git = GitMetadata('0123456789abcdef0123456789abcdef01234567', '0123456', now); "
        "f = Finding('code_review/rubrics.py', 1, 1, 'x', 'clean', Polarity.STRENGTH); "
        "scores = {d: DimensionScore(4, rubric.dimension(d).label_for(4), (f,)) for d in DIMENSION_IDS}; "
        "proxies = ModuleProxies(D1Proxy(8.0, 4, 0, 0), D2Proxy(120, 0.5, 2.0, 0.4, 0), D3Proxy('code_review/tests/test_rubrics.py', 4, 95.0, 0, 0, 0), D4Proxy(10, 2, 0, 1.0, True)); "
        "rev = ModuleReview('code_review/rubrics.py', 'code_review', git.sha, now, 'claude-opus-5-5-medium', rubric.version, 0.5, 120, scores, proxies); "
        "health = make_judge_health(active_model_id='claude-opus-5-5-medium', rubric=rubric, grounded_citations=4, total_citations=4, flip_rate_30d_pct=5.0, audit_comparisons_30d=20, cache_hits=10, cache_misses=2, quota=QuotaUsage(18.0, 5.0), max_claude_quota_pct=75.0, quota_capped=False, monthly_spend_usd=1.25, monthly_budget_usd=25.0, budget_capped=False); "
        "snap, pt = build_code_review_snapshot(repository='wlindley/forecast', git=git, generated_at=now, rubric=rubric, eligible_count=12, reviews=[rev], history=[], health=health); "
        "store = FileSystemHistoryStore(Path(r'" + str(history_dir) + "')); store.save_latest(snap); store.append_history('code_review', pt)"
    )
    _run_checked([sys.executable, "-c", script], cwd=_REPO_ROOT, env=env, label="seed code_review snapshot")


def _seed_mutation_snapshot(history_dir: Path, env: dict[str, str]) -> None:
    """Emit a real Python `mutation` snapshot into `history_dir` for TS contract testing."""
    script = (
        "from datetime import datetime, timezone; from pathlib import Path; "
        "from mutation_testing import ModuleMutationRecord, MutationToolInfo, SurvivingMutant, build_mutation_snapshot; "
        "from status_page import FileSystemHistoryStore, GitMetadata; "
        "now = datetime.now(timezone.utc); sha = '0123456789abcdef0123456789abcdef01234567'; "
        "git = GitMetadata(sha, sha[:7], now); "
        "rec = ModuleMutationRecord('status_page/git_metrics.py', 'status_page', sha, now, '1'*64, '2'*64, 'cosmic-ray:8.3.9', 9, 1, 0, (SurvivingMutant(42, 'core/ReplaceGtWithGtE', '- a > b | + a >= b'),)); "
        "snap, pt = build_mutation_snapshot(repository='wlindley/forecast', git=git, generated_at=now, tool_info=MutationToolInfo('cosmic-ray', '8.3.9'), records=[rec], eligible_module_count=20, modules_evaluated_now=1, modules_skipped_fresh=0, elapsed_seconds=12.5, time_budget_seconds=1200, time_budget_reached=False, history=[]); "
        "store = FileSystemHistoryStore(Path(r'" + str(history_dir) + "')); store.save_latest(snap); store.append_history('mutation', pt)"
    )
    _run_checked([sys.executable, "-c", script], cwd=_REPO_ROOT, env=env, label="seed mutation snapshot")


def _seed_active_model_snapshot(tmp_dir: Path, history_dir: Path, env: dict[str, str]) -> None:
    """Emit a real `forecasting` active_model snapshot and import via `status_page import-external`."""
    raw_json = tmp_dir / "active_model_raw.json"
    script = (
        "import json; from datetime import datetime, timezone; from pathlib import Path; "
        "from forecast_common.clock import SystemClock; "
        "from forecast_data import INTERVAL_SECONDS, align_5m_floor, to_epoch_utc; "
        "from forecasting import (ActiveForecasterService, CANONICAL_BENCHMARK_TARGETS, ForecasterResolver, "
        "HistoryPoint, InMemoryContextLoader, InMemoryForecastLogStore, InMemoryForecasterScheduleStore, "
        "InMemoryForecasterStore, InMemorySeriesData, build_active_model_snapshot, default_registry); "
        "clock = SystemClock(); now_s = align_5m_floor(to_epoch_utc(clock.now_utc())); "
        "start_s = now_s - 2 * 86400 - 7200; "
        "ts_list = range(start_s, now_s + 1, INTERVAL_SECONDS); "
        "recs = [InMemorySeriesData(t.series, 'UTC', tuple(HistoryPoint(ts, 500.0 + ((i % 24) * 5.0), 100) "
        "for i, ts in enumerate(ts_list))) for t in CANONICAL_BENCHMARK_TARGETS]; "
        "sched, log, loader, reg = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore(), InMemoryContextLoader(recs), default_registry(); "
        "svc = ActiveForecasterService(sched, log, loader, ForecasterResolver(reg, InMemoryForecasterStore(reg)), clock); "
        "svc.backfill(days=2, bootstrap=True); "
        "snap = build_active_model_snapshot(sched, log, loader, clock); "
        "Path(r'" + str(raw_json) + "').write_text(json.dumps(snap), encoding='utf-8')"
    )
    _run_checked([sys.executable, "-c", script], cwd=_REPO_ROOT, env=env, label="seed active_model snapshot")
    _run_checked(
        [
            sys.executable, "-m", "status_page", "import-external",
            "--section", "active_model", "--file", str(raw_json), "--history-dir", str(history_dir),
        ],
        cwd=_REPO_ROOT, env=env, label="import-external active_model",
    )


_MODELS_SEED_SCRIPT = (
    "import math, sys; from pathlib import Path; "
    "from forecast_common.clock import SystemClock; "
    "from forecast_data import INTERVAL_SECONDS, align_5m_floor, to_epoch_utc; "
    "from forecasting import HistoryPoint, InMemoryContextLoader, InMemorySeriesData, SeriesRef, default_registry; "
    "from backtesting.runner import BacktestRunner; "
    "from backtesting.snapshot import build_models_snapshot, write_models_snapshot; "
    "from backtesting.specs import ExperimentSpec, HistorySubset, ModelCandidateSpec, ModelKind, MonteCarloSpec, RunMode, WalkForwardPolicy; "
    "out_dir, raw_json = Path(sys.argv[1]), Path(sys.argv[2]); "
    "clock = SystemClock(); end_s = align_5m_floor(to_epoch_utc(clock.now_utc())); "
    "steps = 288 * 2; start_s = end_s - steps * INTERVAL_SECONDS; series = SeriesRef('heatpump', 'fleet_total'); "
    "pts = tuple(HistoryPoint(start_s + i * INTERVAL_SECONDS, 500.0 + 40.0 * math.sin(2.0 * math.pi * (i % 288) / 288.0), 100) for i in range(steps + 1)); "
    "loader = InMemoryContextLoader([InMemorySeriesData(series, 'UTC', pts)]); "
    "wf = WalkForwardPolicy('expanding', 4 * 3600, 2 * 3600, INTERVAL_SECONDS); "
    "subset = HistorySubset(start_s, start_s + 96 * INTERVAL_SECONDS); "
    "cand = (ModelCandidateSpec('persistence', 'persistence', ModelKind.DIRECT),); "
    "runner = BacktestRunner(loader, forecaster_registry=default_registry(), clock=clock); "
    "v_res = runner.run(ExperimentSpec('ci_verify', RunMode.VERIFY, cand, (series,), subset, wf), run_id='ci-verify-1'); "
    "prev_snap = build_models_snapshot(v_res, clock); "
    "mc = MonteCarloSpec(start_s, end_s, 4 * 3600, 'mstl_block_bootstrap', trials=2, seed_base=7); "
    "mc_res = runner.run(ExperimentSpec('ci_mc', RunMode.MONTE_CARLO, cand, (series,), subset, wf, monte_carlo=mc), run_id='ci-mc-1', out_dir=out_dir); "
    "write_models_snapshot(build_models_snapshot(mc_res, clock, previous_snapshot=prev_snap), raw_json)"
)


def _seed_models_snapshot(tmp_dir: Path, history_dir: Path, env: dict[str, str]) -> None:
    """Emit a real `backtesting.snapshot` models payload and import via `status_page import-external`."""
    raw_json = tmp_dir / "models_raw.json"
    out_dir = tmp_dir / "bt_run"
    _run_checked(
        [sys.executable, "-c", _MODELS_SEED_SCRIPT, str(out_dir), str(raw_json)],
        cwd=_REPO_ROOT, env=env, label="seed models snapshot",
    )
    _run_checked(
        [
            sys.executable, "-m", "status_page", "import-external",
            "--section", "models", "--file", str(raw_json), "--history-dir", str(history_dir),
        ],
        cwd=_REPO_ROOT, env=env, label="import-external models",
    )


_OPS_HARNESS_SEED_SCRIPT = "\n".join((
    "import json, sys",
    "from datetime import timedelta",
    "from pathlib import Path",
    "from forecast_common import TokenUsage",
    "from forecast_common.clock import SystemClock",
    "from status_page import (",
    "    AgentRunRecord, CodeReviewSpendRecord, DeployReleaseSnapshot, FileSystemHistoryStore,",
    "    OpsDataReader, OpsQuotaSnapshot, WorkflowRunRecord, build_ops_harness_snapshot,",
    ")",
    "hist_dir = Path(sys.argv[1])",
    "clock = SystemClock()",
    "now = clock.now_utc()",
    "class _SeedOps(OpsDataReader):",
    "    def read_agent_runs(self):",
    "        return (AgentRunRecord(now - timedelta(hours=2), 'issue', 119, None, True, None, 95.0, TokenUsage(50000, 10000, 5000)),)",
    "    def read_code_review_spend(self):",
    "        return (CodeReviewSpendRecord(now - timedelta(hours=3), 'claude-opus-5-5-medium', TokenUsage(20000, 4000), 0.6),)",
    "    def read_quota(self):",
    "        return OpsQuotaSnapshot(18.5, 4.0, 9.0, 1.5)",
    "    def read_deploy_release(self):",
    "        return DeployReleaseSnapshot('20261212T180000Z-abcdef012345', 'abcdef0123456789', '2026-12-12T18:00:00Z', 11)",
    "    def read_workflow_runs(self, workflow_file, *, limit=20):",
    "        return (WorkflowRunRecord(501, workflow_file, 'completed', 'success', now - timedelta(hours=1), now - timedelta(minutes=58), 120, 'push', 'https://github.com/wlindley/forecast/actions/runs/501'),)",
    "snap = build_ops_harness_snapshot(_SeedOps(), clock)",
    "store = FileSystemHistoryStore(hist_dir)",
    "store.save_latest(snap)",
    "for pt in snap.history:",
    "    store.append_history('ops_harness', pt)",
))


def _seed_ops_harness_snapshot(history_dir: Path, env: dict[str, str]) -> None:
    """Emit a real Python `ops_harness` snapshot into `history_dir` for TS contract testing."""
    _run_checked(
        [sys.executable, "-c", _OPS_HARNESS_SEED_SCRIPT, str(history_dir)],
        cwd=_REPO_ROOT, env=env, label="seed ops_harness snapshot",
    )


_PIPELINE_HEALTH_SEED_SCRIPT = "\n".join((
    "import json, sys",
    "from datetime import date",
    "from pathlib import Path",
    "from forecast_common.clock import SystemClock",
    "from forecast_data import (",
    "    AnalyticsService, BackupRecord, DuckDbParquetStore, INTERVAL_SECONDS, Observation, Quality,",
    "    ReconciliationAudit, StateDb, align_5m_floor, build_pipeline_health_snapshot, default_source_specs, to_epoch_utc,",
    ")",
    "data_dir, raw_json = Path(sys.argv[1]), Path(sys.argv[2])",
    "clock = SystemClock()",
    "now_s = to_epoch_utc(clock.now_utc())",
    "anchor = align_5m_floor(now_s)",
    "store = DuckDbParquetStore(data_dir)",
    "with StateDb(store.state_db_path) as st:",
    "    st.upsert_observations([Observation(anchor - i * INTERVAL_SECONDS, 'heatpump', 'hp1', 12.0, False, Quality.LIVE) for i in range(1, 13)])",
    "    st.record_reconciliation_audit(ReconciliationAudit('nz_emi', date(2026, 12, 11), now_s - 3600, 288, 0, 8.0, 2.5))",
    "    rid = st.start_ingest_run('poll', 'heatpump', now_s - 600)",
    "    st.finish_ingest_run(rid, now_s - 595, 'ok', 12, 'secret detail')",
    "    st.record_backup(BackupRecord('20261212T033000Z', now_s - 3600, 'gs://private-bucket/prod', 8, 2048, 'a' * 64))",
    "analytics = AnalyticsService(store, clock, default_source_specs())",
    "snap = build_pipeline_health_snapshot(analytics, clock, live_enabled_sources=frozenset({'heatpump'}), history_days=7)",
    "raw_json.write_text(json.dumps(snap), encoding='utf-8')",
))


def _seed_pipeline_health_snapshot(tmp_dir: Path, history_dir: Path, env: dict[str, str]) -> None:
    """Emit a real `forecast_data` pipeline_health snapshot and import via `status_page import-external`."""
    raw_json = tmp_dir / "pipeline_health_raw.json"
    data_dir = tmp_dir / "fd_data"
    _run_checked(
        [sys.executable, "-c", _PIPELINE_HEALTH_SEED_SCRIPT, str(data_dir), str(raw_json)],
        cwd=_REPO_ROOT, env=env, label="seed pipeline_health snapshot",
    )
    _run_checked(
        [
            sys.executable, "-m", "status_page", "import-external",
            "--section", "pipeline_health", "--file", str(raw_json), "--history-dir", str(history_dir),
        ],
        cwd=_REPO_ROOT, env=env, label="import-external pipeline_health",
    )


class SiteBuildAndTestSuite(unittest.TestCase):
    _toolchain: NodeToolchain

    @classmethod
    def setUpClass(cls) -> None:
        cls._toolchain = ensure_node_toolchain()
        _ensure_node_modules(cls._toolchain)

    def test_typecheck_vitest_and_python_ts_contract(self) -> None:
        env = dict(self._toolchain.env)
        npm = str(self._toolchain.npm_bin)
        _run_checked([npm, "--prefix", str(_SITE_DIR), "run", "typecheck"], cwd=_REPO_ROOT, env=env, label="tsc")
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            history_dir = Path(tmp) / "history"
            # Seed live Python-emitted snapshots so contract.test.ts validates them end-to-end.
            _seed_code_review_snapshot(history_dir, env)
            _seed_mutation_snapshot(history_dir, env)
            _seed_active_model_snapshot(Path(tmp), history_dir, env)
            _seed_models_snapshot(Path(tmp), history_dir, env)
            _seed_ops_harness_snapshot(history_dir, env)
            _seed_pipeline_health_snapshot(Path(tmp), history_dir, env)
            # Why set recursion guard: prevents status_page build -> run_tests -> site/tests loop.
            build_env = {**env, "STATUS_PAGE_SKIP_CODE_QUALITY_TESTS": "1"}
            _run_checked(
                [
                    sys.executable, "-m", "status_page", "build",
                    "--repo-dir", str(_REPO_ROOT),
                    "--history-dir", str(history_dir),
                    "--out-dir", str(bundle_dir),
                    "--trigger", "ci_contract_test",
                    "--no-write-history",
                ],
                cwd=_REPO_ROOT,
                env=build_env,
                label="status_page build",
            )
            self.assertTrue((bundle_dir / "data" / "manifest.json").is_file())
            env["STATUS_PAGE_CONTRACT_DIR"] = str(bundle_dir)
            vitest = _run_checked([npm, "--prefix", str(_SITE_DIR), "test"], cwd=_REPO_ROOT, env=env, label="vitest")
            self.assertEqual(vitest.returncode, 0)

    def test_vite_production_build_uses_relative_asset_paths(self) -> None:
        env = dict(self._toolchain.env)
        npm = str(self._toolchain.npm_bin)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dist"
            _run_checked(
                [npm, "--prefix", str(_SITE_DIR), "run", "build", "--", "--outDir", str(out_dir)],
                cwd=_REPO_ROOT,
                env=env,
                label="vite build",
            )
            index_html = (out_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("./assets/", index_html)
            self.assertNotIn('"/assets/', index_html)


if __name__ == "__main__":
    unittest.main()
