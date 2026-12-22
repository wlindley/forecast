from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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


_SEED_AND_BUILD_BUNDLE_SCRIPT = "\n".join((
    "import json, math, sys",
    "from datetime import date, datetime, timedelta, timezone",
    "from pathlib import Path",
    "from backtesting.runner import BacktestRunner",
    "from backtesting.snapshot import build_models_snapshot, write_models_snapshot",
    "from backtesting.specs import ExperimentSpec, HistorySubset, ModelCandidateSpec, ModelKind, MonteCarloSpec, RunMode, WalkForwardPolicy",
    "from code_review import DIMENSION_IDS, DimensionScore, Finding, ModuleProxies, ModuleReview, Polarity, QuotaUsage, load_default_rubric",
    "from code_review.proxies import D1Proxy, D2Proxy, D3Proxy, D4Proxy",
    "from code_review.snapshot_builder import build_code_review_snapshot, make_judge_health",
    "from forecast_common import TokenUsage",
    "from forecast_common.clock import SystemClock",
    "from forecast_data import (",
    "    AnalyticsService, BackupRecord, DuckDbParquetStore, INTERVAL_SECONDS, Observation, Quality,",
    "    ReconciliationAudit, StateDb, align_5m_floor, build_pipeline_health_snapshot, default_source_specs, to_epoch_utc,",
    ")",
    "from forecasting import (",
    "    ActiveForecasterService, CANONICAL_BENCHMARK_TARGETS, ForecasterResolver, HistoryPoint,",
    "    InMemoryContextLoader, InMemoryForecastLogStore, InMemoryForecasterScheduleStore, InMemoryForecasterStore,",
    "    InMemorySeriesData, SeriesRef, build_active_model_snapshot, default_registry,",
    ")",
    "from mutation_testing import ModuleMutationRecord, MutationToolInfo, SurvivingMutant, build_mutation_snapshot",
    "from status_page import (",
    "    AgentRunRecord, CodeReviewSpendRecord, DeployReleaseSnapshot, FileSystemHistoryStore, GitMetadata,",
    "    OpsDataReader, OpsQuotaSnapshot, WorkflowRunRecord, build_ops_harness_snapshot,",
    ")",
    "from status_page.cli import main as status_page_main",
    "",
    "def _cli(argv):",
    "    rc = status_page_main(argv)",
    "    if rc != 0:",
    "        raise SystemExit(rc)",
    "",
    "tmp_dir, history_dir, bundle_dir, repo_dir = (Path(p) for p in sys.argv[1:5])",
    "clock = SystemClock()",
    "now = clock.now_utc()",
    "now_s = to_epoch_utc(now)",
    "anchor = align_5m_floor(now_s)",
    "sha = '0123456789abcdef0123456789abcdef01234567'",
    "git = GitMetadata(sha, sha[:7], now)",
    "store = FileSystemHistoryStore(history_dir)",
    "",
    "rubric = load_default_rubric()",
    "finding = Finding('code_review/rubrics.py', 1, 1, 'x', 'clean', Polarity.STRENGTH)",
    "scores = {d: DimensionScore(4, rubric.dimension(d).label_for(4), (finding,)) for d in DIMENSION_IDS}",
    "proxies = ModuleProxies(D1Proxy(8.0, 4, 0, 0), D2Proxy(120, 0.5, 2.0, 0.4, 0), D3Proxy('code_review/tests/test_rubrics.py', 4, 95.0, 0, 0, 0), D4Proxy(10, 2, 0, 1.0, True))",
    "rev = ModuleReview('code_review/rubrics.py', 'code_review', git.sha, now, 'claude-opus-5-5-medium', rubric.version, 0.5, 120, scores, proxies)",
    "health = make_judge_health(active_model_id='claude-opus-5-5-medium', rubric=rubric, grounded_citations=4, total_citations=4, flip_rate_30d_pct=5.0, audit_comparisons_30d=20, cache_hits=10, cache_misses=2, quota=QuotaUsage(18.0, 5.0), max_claude_quota_pct=75.0, quota_capped=False, monthly_spend_usd=1.25)",
    "cr_snap, cr_pt = build_code_review_snapshot(repository='wlindley/forecast', git=git, generated_at=now, rubric=rubric, eligible_count=12, reviews=[rev], history=[], health=health)",
    "store.save_latest(cr_snap); store.append_history('code_review', cr_pt)",
    "",
    "m_rec = ModuleMutationRecord('status_page/git_metrics.py', 'status_page', sha, now, '1'*64, '2'*64, 'cosmic-ray:8.3.9', 9, 1, 0, (SurvivingMutant(42, 'core/ReplaceGtWithGtE', '- a > b | + a >= b'),))",
    "m_snap, m_pt = build_mutation_snapshot(repository='wlindley/forecast', git=git, generated_at=now, tool_info=MutationToolInfo('cosmic-ray', '8.3.9'), records=[m_rec], eligible_module_count=20, modules_evaluated_now=1, modules_skipped_fresh=0, elapsed_seconds=12.5, time_budget_seconds=1200, time_budget_reached=False, history=[])",
    "store.save_latest(m_snap); store.append_history('mutation', m_pt)",
    "",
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
    "ops_snap = build_ops_harness_snapshot(_SeedOps(), clock)",
    "store.save_latest(ops_snap)",
    "for pt in ops_snap.history:",
    "    store.append_history('ops_harness', pt)",
    "",
    "reg = default_registry()",
    "am_start = anchor - 2 * 86400 - 7200",
    "ts_list = range(am_start, anchor + 1, INTERVAL_SECONDS)",
    "recs = [InMemorySeriesData(t.series, 'UTC', tuple(HistoryPoint(ts, 500.0 + ((i % 24) * 5.0), 100) for i, ts in enumerate(ts_list))) for t in CANONICAL_BENCHMARK_TARGETS]",
    "sched, log, am_loader = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore(), InMemoryContextLoader(recs)",
    "svc = ActiveForecasterService(sched, log, am_loader, ForecasterResolver(reg, InMemoryForecasterStore(reg)), clock)",
    "svc.backfill(days=2, bootstrap=True)",
    "active_raw = tmp_dir / 'active_model_raw.json'",
    "active_raw.write_text(json.dumps(build_active_model_snapshot(sched, log, am_loader, clock)), encoding='utf-8')",
    "_cli(['import-external', '--section', 'active_model', '--file', str(active_raw), '--history-dir', str(history_dir)])",
    "",
    "steps = 288 * 2",
    "bt_start = anchor - steps * INTERVAL_SECONDS",
    "series = SeriesRef('heatpump', 'fleet_total')",
    "pts = tuple(HistoryPoint(bt_start + i * INTERVAL_SECONDS, 500.0 + 40.0 * math.sin(2.0 * math.pi * (i % 288) / 288.0), 100) for i in range(steps + 1))",
    "bt_loader = InMemoryContextLoader([InMemorySeriesData(series, 'UTC', pts)])",
    "wf = WalkForwardPolicy('expanding', 4 * 3600, 2 * 3600, INTERVAL_SECONDS)",
    "subset = HistorySubset(bt_start, bt_start + 96 * INTERVAL_SECONDS)",
    "cand = (ModelCandidateSpec('persistence', 'persistence', ModelKind.DIRECT),)",
    "runner = BacktestRunner(bt_loader, forecaster_registry=reg, clock=clock)",
    "v_res = runner.run(ExperimentSpec('ci_verify', RunMode.VERIFY, cand, (series,), subset, wf), run_id='ci-verify-1')",
    "prev_snap = build_models_snapshot(v_res, clock)",
    "mc = MonteCarloSpec(bt_start, anchor, 4 * 3600, 'mstl_block_bootstrap', trials=2, seed_base=7)",
    "mc_res = runner.run(ExperimentSpec('ci_mc', RunMode.MONTE_CARLO, cand, (series,), subset, wf, monte_carlo=mc), run_id='ci-mc-1', out_dir=tmp_dir / 'bt_run')",
    "models_raw = tmp_dir / 'models_raw.json'",
    "write_models_snapshot(build_models_snapshot(mc_res, clock, previous_snapshot=prev_snap), models_raw)",
    "_cli(['import-external', '--section', 'models', '--file', str(models_raw), '--history-dir', str(history_dir)])",
    "",
    "fd_store = DuckDbParquetStore(tmp_dir / 'fd_data')",
    "with StateDb(fd_store.state_db_path) as st:",
    "    st.upsert_observations([Observation(anchor - i * INTERVAL_SECONDS, 'heatpump', 'hp1', 12.0, False, Quality.LIVE) for i in range(1, 13)])",
    "    st.record_reconciliation_audit(ReconciliationAudit('nz_emi', date(2026, 12, 11), now_s - 3600, 288, 0, 8.0, 2.5))",
    "    rid = st.start_ingest_run('poll', 'heatpump', now_s - 600)",
    "    st.finish_ingest_run(rid, now_s - 595, 'ok', 12, 'secret detail')",
    "    st.record_backup(BackupRecord('20261212T033000Z', now_s - 3600, 'gs://private-bucket/prod', 8, 2048, 'a' * 64))",
    "analytics = AnalyticsService(fd_store, clock, default_source_specs())",
    "ph_raw = tmp_dir / 'pipeline_health_raw.json'",
    "ph_raw.write_text(json.dumps(build_pipeline_health_snapshot(analytics, clock, live_enabled_sources=frozenset({'heatpump'}), history_days=7)), encoding='utf-8')",
    "_cli(['import-external', '--section', 'pipeline_health', '--file', str(ph_raw), '--history-dir', str(history_dir)])",
    "",
    "_cli(['build', '--repo-dir', str(repo_dir), '--history-dir', str(history_dir), '--out-dir', str(bundle_dir), '--trigger', 'ci_contract_test', '--no-write-history'])",
))


def _seed_and_build_contract_bundle(tmp_dir: Path, history_dir: Path, bundle_dir: Path, env: dict[str, str]) -> None:
    build_env = {**env, "STATUS_PAGE_SKIP_CODE_QUALITY_TESTS": "1"}
    _run_checked(
        [sys.executable, "-c", _SEED_AND_BUILD_BUNDLE_SCRIPT, str(tmp_dir), str(history_dir), str(bundle_dir), str(_REPO_ROOT)],
        cwd=_REPO_ROOT,
        env=build_env,
        label="seed and build contract bundle",
    )


def _assert_bundle_privacy_and_headroom(bundle_dir: Path) -> None:
    models_path = bundle_dir / "data" / "sections" / "models.json"
    if models_path.is_file():
        raw_models = models_path.read_text(encoding="utf-8")
        if "gs://" in raw_models:
            raise AssertionError("Built models.json must not contain gs:// URIs")
    active_path = bundle_dir / "data" / "sections" / "active_model.json"
    if active_path.is_file():
        import json

        active_payload = json.loads(active_path.read_text(encoding="utf-8")).get("payload", {})
        headroom = active_payload.get("headroom30d")
        if headroom is not None and not isinstance(headroom, list):
            raise AssertionError("active_model.json headroom30d must be a list when present")


class SiteBuildAndTestSuite(unittest.TestCase):
    _toolchain: NodeToolchain

    @classmethod
    def setUpClass(cls) -> None:
        cls._toolchain = ensure_node_toolchain()
        _ensure_node_modules(cls._toolchain)

    def test_typecheck_vitest_and_python_ts_contract(self) -> None:
        env = dict(self._toolchain.env)
        npm = str(self._toolchain.npm_bin)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "bundle"
            history_dir = tmp_path / "history"
            with ThreadPoolExecutor(max_workers=2) as pool:
                tsc_fut = pool.submit(_run_checked, [npm, "--prefix", str(_SITE_DIR), "run", "typecheck"], cwd=_REPO_ROOT, env=env, label="tsc")
                seed_fut = pool.submit(_seed_and_build_contract_bundle, tmp_path, history_dir, bundle_dir, env)
                tsc_fut.result()
                seed_fut.result()
            self.assertTrue((bundle_dir / "data" / "manifest.json").is_file())
            _assert_bundle_privacy_and_headroom(bundle_dir)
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
