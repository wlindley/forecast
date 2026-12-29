from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from forecast_common.testing import assert_bash_syntax_and_shellcheck

WORKFLOW_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKFLOW_SCRIPTS_DIR.parents[1]
GITHUB_WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
LIB_SH = WORKFLOW_SCRIPTS_DIR / "lib.sh"
STATUS_PAGE_SH = WORKFLOW_SCRIPTS_DIR / "status-page.sh"
BACKTEST_SH = WORKFLOW_SCRIPTS_DIR / "backtest.sh"
AGENTS_VM_SNAPSHOTS_SH = WORKFLOW_SCRIPTS_DIR / "agents-vm-snapshots.sh"
TESTS_SH = WORKFLOW_SCRIPTS_DIR / "tests.sh"

_THIN_RUN_RE = re.compile(r"^bash infra/workflows/([a-z0-9_-]+\.sh)(?: [a-z0-9_-]+)?$")


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr or proc.stdout}")
    return proc.stdout


def _source_run(script: Path, cmd: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = {**os.environ, **(env or {})}
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f'source "{script}" && {cmd}'],
        env=merged,
        capture_output=True,
        text=True,
        check=False,
    )


def _init_repo_with_status_branch(root: Path, files: dict[str, str] | None) -> Path:
    bare = root / "remote.git"
    work = root / "work"
    bare.mkdir()
    _git(bare, "init", "--bare")
    _git(root, "clone", str(bare), str(work))
    _git(work, "config", "user.name", "test")
    _git(work, "config", "user.email", "test@example.com")
    (work / "README.md").write_text("# test\n", encoding="utf-8")
    _git(work, "add", "README.md")
    _git(work, "commit", "-m", "init")
    _git(work, "push", "origin", "HEAD:refs/heads/main")
    if files is not None:
        _git(work, "checkout", "--orphan", "status-data")
        _git(work, "rm", "-rf", ".")
        for rel, content in files.items():
            path = work / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        _git(work, "add", "-A")
        _git(work, "commit", "-m", "seed status-data")
        _git(work, "push", "origin", "HEAD:refs/heads/status-data")
        _git(work, "checkout", "main")
        _git(work, "branch", "-D", "status-data")
    return work


class WorkflowScriptLintTest(unittest.TestCase):
    def test_all_workflow_scripts_pass_bash_n_and_shellcheck(self) -> None:
        scripts = sorted(WORKFLOW_SCRIPTS_DIR.glob("*.sh"))
        self.assertGreaterEqual(len(scripts), 10)
        assert_bash_syntax_and_shellcheck(self, scripts, script_dir=WORKFLOW_SCRIPTS_DIR)


class ThinWorkflowContractTest(unittest.TestCase):
    def test_every_workflow_run_step_delegates_to_single_checked_in_script(self) -> None:
        workflows = sorted(GITHUB_WORKFLOWS_DIR.glob("*.yml"))
        self.assertGreater(len(workflows), 0)
        for wf_path in workflows:
            parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict, f"{wf_path.name} must parse to a YAML mapping")
            for job_id, job in (parsed.get("jobs") or {}).items():
                for idx, step in enumerate(job.get("steps") or []):
                    run_cmd = step.get("run")
                    if run_cmd is None:
                        continue
                    stripped = str(run_cmd).strip()
                    self.assertNotIn("\n", stripped, f"{wf_path.name}:{job_id}[{idx}] must not inline multiline shell")
                    match = _THIN_RUN_RE.match(stripped)
                    self.assertIsNotNone(
                        match,
                        f"{wf_path.name}:{job_id}[{idx}] run step must call `bash infra/workflows/<name>.sh [subcmd]`, got {stripped!r}",
                    )
                    assert match is not None
                    script_path = WORKFLOW_SCRIPTS_DIR / match.group(1)
                    self.assertTrue(script_path.is_file(), f"Missing workflow script {script_path}")
                    self.assertTrue(os.access(script_path, os.X_OK), f"Workflow script must be executable: {script_path}")


class WorkflowLibTest(unittest.TestCase):
    def test_add_local_bin_to_path_prepends_home_local_bin(self) -> None:
        res = _source_run(LIB_SH, 'add_local_bin_to_path && printf "%s" "$PATH"', env={"HOME": "/tmp/fakehome"})
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(res.stdout.startswith("/tmp/fakehome/.local/bin:"))

    def test_fetch_status_data_handles_missing_and_existing_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_status_branch(root, files=None)
            dest = root / "out-empty"
            res = _source_run(LIB_SH, f'fetch_status_data "{dest}" "{work}"')
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(dest.is_dir())
            self.assertEqual(list(dest.iterdir()), [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_status_branch(root, files={"snapshots/models/latest.json": '{"ok":true}\n'})
            dest = root / "out-seeded"
            res = _source_run(LIB_SH, f'fetch_status_data "{dest}" "{work}"')
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((dest / "snapshots" / "models" / "latest.json").read_text(encoding="utf-8"), '{"ok":true}\n')

    def test_fetch_status_data_file_extracts_existing_and_omits_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = _init_repo_with_status_branch(root, files={"snapshots/models/latest.json": '{"v":1}\n'})
            hit = root / "hit.json"
            miss = root / "miss.json"
            res_hit = _source_run(LIB_SH, f'fetch_status_data_file "snapshots/models/latest.json" "{hit}" "{work}"')
            self.assertEqual(res_hit.returncode, 0, res_hit.stderr)
            self.assertEqual(hit.read_text(encoding="utf-8"), '{"v":1}\n')
            res_miss = _source_run(LIB_SH, f'fetch_status_data_file "snapshots/missing.json" "{miss}" "{work}"')
            self.assertEqual(res_miss.returncode, 0, res_miss.stderr)
            self.assertFalse(miss.exists())


class WorkflowScriptsBehaviorTest(unittest.TestCase):
    def test_status_page_compute_app_version_ignores_data_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp) / "dist"
            (dist / "data").mkdir(parents=True)
            (dist / "index.html").write_text("<html>v1</html>", encoding="utf-8")
            (dist / "data" / "meta.json").write_text('{"n":1}', encoding="utf-8")
            v1 = _source_run(STATUS_PAGE_SH, f'compute_app_version "{dist}"')
            self.assertEqual(v1.returncode, 0, v1.stderr)
            self.assertEqual(len(v1.stdout.strip()), 16)

            (dist / "data" / "meta.json").write_text('{"n":2}', encoding="utf-8")
            v2 = _source_run(STATUS_PAGE_SH, f'compute_app_version "{dist}"')
            self.assertEqual(v1.stdout.strip(), v2.stdout.strip())

            (dist / "index.html").write_text("<html>v2</html>", encoding="utf-8")
            v3 = _source_run(STATUS_PAGE_SH, f'compute_app_version "{dist}"')
            self.assertNotEqual(v1.stdout.strip(), v3.stdout.strip())

    def test_status_page_workflow_pushes_separate_write_history_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            log_file = root / "calls.log"
            harness = (
                f'cd "{work}" && '
                'pip() { :; }; '
                'npm() { mkdir -p site/dist && printf "<html>ok</html>" > site/dist/index.html; }; '
                f'fetch_status_data() {{ mkdir -p "$1"; echo "fetch:$1" >> "{log_file}"; }}; '
                f'python3() {{ echo "python3:$*" >> "{log_file}"; }}; '
                f'push_status_data() {{ echo "push:$1:$2" >> "{log_file}"; }}; '
                'main'
            )
            res = _source_run(
                STATUS_PAGE_SH,
                harness,
                env={"RUNNER_TEMP": str(root), "TRIGGER_NAME": "push", "GIT_SHA": "abc1234"},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls[0], f"fetch:{root}/status-data")
            self.assertEqual(calls[1], f"fetch:{root}/status-data.active")
            self.assertIn(f"--history-dir {root}/status-data", calls[2])
            self.assertIn(f"--write-history-dir {root}/status-data-write", calls[2])
            self.assertEqual(calls[3], "python3:-m status_page validate --out-dir site/dist")
            self.assertEqual(calls[4], f"push:{root}/status-data-write:Update status-page history (push: abc1234)")
            self.assertTrue((work / "site" / "dist" / ".nojekyll").is_file())

    def test_backtest_resolve_push_diff_range_and_usage(self) -> None:
        zero = "0" * 40
        r_default = _source_run(BACKTEST_SH, "resolve_push_diff_range", env={"BT_PUSH_BEFORE": "", "GITHUB_SHA": "abc"})
        self.assertEqual(r_default.stdout.strip(), "HEAD~1..HEAD")
        r_zero = _source_run(BACKTEST_SH, "resolve_push_diff_range", env={"BT_PUSH_BEFORE": zero, "GITHUB_SHA": "abc"})
        self.assertEqual(r_zero.stdout.strip(), "HEAD~1..HEAD")
        r_range = _source_run(BACKTEST_SH, "resolve_push_diff_range", env={"BT_PUSH_BEFORE": "111", "GITHUB_SHA": "222"})
        self.assertEqual(r_range.stdout.strip(), "111..222")

        bad = subprocess.run(["bash", str(BACKTEST_SH), "unknown"], capture_output=True, text=True, check=False)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("usage: backtest.sh <run|publish|prepare|evaluate|merge-publish>", bad.stderr)

    def test_backtest_prepare_emits_has_shards_false_for_empty_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bt_dir = root / "bt"
            (bt_dir / "venv" / "bin").mkdir(parents=True)
            fake_py = bt_dir / "venv" / "bin" / "python"
            fake_py.write_text(
                '#!/usr/bin/env bash\n'
                'while [[ $# -gt 0 ]]; do\n'
                '  if [[ $1 == "--bundle-dir" ]]; then mkdir -p "$2" && printf \'{"include":[]}\' > "$2/matrix.json"; fi\n'
                '  shift\n'
                'done\n',
                encoding="utf-8",
            )
            fake_py.chmod(0o755)
            gh_out = root / "gh_output.txt"
            gh_sum = root / "gh_summary.md"
            res = _source_run(
                BACKTEST_SH,
                "prepare_venv() { :; }; cmd_prepare",
                env={
                    "FORECAST_BACKTEST_DIR": str(bt_dir),
                    "FORECAST_DATA_DIR": str(root / "data"),
                    "RUNNER_TEMP": str(root / "tmp"),
                    "GITHUB_RUN_ID": "123",
                    "GITHUB_SHA": "abc",
                    "GITHUB_OUTPUT": str(gh_out),
                    "GITHUB_STEP_SUMMARY": str(gh_sum),
                    "BT_EVENT_NAME": "push",
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            out_text = gh_out.read_text(encoding="utf-8")
            self.assertIn("has_shards=false", out_text)
            self.assertIn('matrix={"include":[]}', out_text)

    def test_backtest_prepare_succeeds_for_workflow_dispatch_without_dates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bt_dir = root / "bt"
            (bt_dir / "venv" / "bin").mkdir(parents=True)
            fake_py = bt_dir / "venv" / "bin" / "python"
            fake_py.write_text(
                '#!/usr/bin/env bash\n'
                'while [[ $# -gt 0 ]]; do\n'
                '  if [[ $1 == "--bundle-dir" ]]; then mkdir -p "$2" && printf \'{"include":[{"shard_id":"fast"}]}\' > "$2/matrix.json"; fi\n'
                '  shift\n'
                'done\n',
                encoding="utf-8",
            )
            fake_py.chmod(0o755)
            gh_out = root / "gh_output.txt"
            res = _source_run(
                BACKTEST_SH,
                "prepare_venv() { :; }; cmd_prepare",
                env={
                    "FORECAST_BACKTEST_DIR": str(bt_dir),
                    "FORECAST_DATA_DIR": str(root / "data"),
                    "RUNNER_TEMP": str(root / "tmp"),
                    "GITHUB_RUN_ID": "456",
                    "GITHUB_OUTPUT": str(gh_out),
                    "GITHUB_STEP_SUMMARY": str(root / "gh_summary.md"),
                    "BT_EVENT_NAME": "workflow_dispatch",
                    "BT_MODELS": "all",
                    "BT_START_DATE": "",
                    "BT_END_DATE": "",
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("has_shards=true", gh_out.read_text(encoding="utf-8"))

    def test_backtest_merge_publish_passes_merge_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bt_dir = root / "bt"
            (bt_dir / "venv" / "bin").mkdir(parents=True)
            args_log = root / "merge_args.log"
            fake_py = bt_dir / "venv" / "bin" / "python"
            fake_py.write_text(
                '#!/usr/bin/env bash\n'
                f'printf "%s\\n" "$*" >> "{args_log}"\n',
                encoding="utf-8",
            )
            fake_py.chmod(0o755)
            res = _source_run(
                BACKTEST_SH,
                "prepare_venv() { :; }; fetch_status_data_file() { :; }; cmd_publish() { :; }; cmd_merge_publish",
                env={
                    "FORECAST_BACKTEST_DIR": str(bt_dir),
                    "RUNNER_TEMP": str(root / "tmp"),
                    "GITHUB_RUN_ID": "789",
                    "GITHUB_OUTPUT": str(root / "gh_output.txt"),
                    "GITHUB_STEP_SUMMARY": str(root / "gh_summary.md"),
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--merge-leaderboard", args_log.read_text(encoding="utf-8"))

    def test_backtest_prepare_defaults_schedule_to_all_horizons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bt_dir = root / "bt"
            (bt_dir / "venv" / "bin").mkdir(parents=True)
            args_log = root / "args.log"
            fake_py = bt_dir / "venv" / "bin" / "python"
            fake_py.write_text(
                '#!/usr/bin/env bash\n'
                f'printf "%s\\n" "$*" > "{args_log}"\n'
                'while [[ $# -gt 0 ]]; do\n'
                '  if [[ $1 == "--bundle-dir" ]]; then mkdir -p "$2" && printf \'{"include":[]}\' > "$2/matrix.json"; fi\n'
                '  shift\n'
                'done\n',
                encoding="utf-8",
            )
            fake_py.chmod(0o755)
            res = _source_run(
                BACKTEST_SH,
                "prepare_venv() { :; }; cmd_prepare",
                env={
                    "FORECAST_BACKTEST_DIR": str(bt_dir),
                    "FORECAST_DATA_DIR": str(root / "data"),
                    "RUNNER_TEMP": str(root / "tmp"),
                    "GITHUB_RUN_ID": "789",
                    "GITHUB_OUTPUT": str(root / "gh_out.txt"),
                    "GITHUB_STEP_SUMMARY": str(root / "gh_sum.md"),
                    "BT_EVENT_NAME": "schedule",
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--horizon-seconds all", args_log.read_text(encoding="utf-8"))

    def test_backtest_import_horizon_snapshots_returns_pure_count_when_cli_prints_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_py = root / "fake_py"
            fake_py.write_text('#!/usr/bin/env bash\necho "Imported models_1h (status=ok, history=1 added)"\n', encoding="utf-8")
            fake_py.chmod(0o755)
            hdir = root / "hsnaps"
            hdir.mkdir()
            (hdir / "models_1h.json").write_text('{"ok":true}\n', encoding="utf-8")
            (hdir / "models_1w.json").write_text('{"ok":true}\n', encoding="utf-8")
            res = _source_run(
                BACKTEST_SH,
                f'h_count="$(import_horizon_snapshots "{fake_py}" "{hdir}" "{root / "sdata"}")"; '
                '[[ ${h_count} -gt 0 ]] && printf "count=%s\\n" "${h_count}"',
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), "count=2")
            self.assertIn("Imported models_1h", res.stderr)

    def _run_agents_vm_snapshots(
        self, tmp: Path, *, fail_sections: tuple[str, ...] = (), readiness_ok: bool = True
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        log_file = tmp / "calls.log"
        fails = " ".join(fail_sections)
        ready_rc = "0" if readiness_ok else "1"
        harness = (
            f'fetch_status_data() {{ mkdir -p "$1"; echo "fetch:$1" >> "{log_file}"; }}; '
            f'push_status_data() {{ echo "push:$1:$2" >> "{log_file}"; }}; '
            f'check_db_readiness() {{ echo "ready:{ready_rc}" >> "{log_file}"; return {ready_rc}; }}; '
            'python3() { '
            '  local sec="ops_harness" prev=""; '
            '  for tok in "$@"; do [[ ${prev} == "--section" ]] && sec="${tok}"; prev="${tok}"; done; '
            f'  echo "collect:${{sec}}" >> "{log_file}"; '
            f'  case " {fails} " in *" ${{sec}} "*) return 1 ;; esac; '
            '  echo "Imported ${sec} (status=ok)"; '
            '}; '
            'main'
        )
        res = _source_run(
            AGENTS_VM_SNAPSHOTS_SH,
            harness,
            env={
                "RUNNER_TEMP": str(tmp),
                "GITHUB_REPOSITORY": "wlindley/forecast",
                "PIPELINE_HEALTH_RETRY_DELAY_SECONDS": "0",
            },
        )
        calls = log_file.read_text(encoding="utf-8").splitlines() if log_file.exists() else []
        return res, calls

    def test_agents_vm_snapshots_succeeds_when_collectors_write_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res, calls = self._run_agents_vm_snapshots(Path(tmp))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("Imported active_model (status=ok)", res.stdout)
            self.assertIn("Imported active_model_1w (status=ok)", res.stdout)
            self.assertIn("Imported pipeline_health (status=ok)", res.stdout)
            self.assertIn("Imported data_granularity (status=ok)", res.stdout)
            self.assertIn("Imported ops_harness (status=ok)", res.stdout)
            self.assertNotIn("Failed to collect", res.stderr)
            self.assertEqual(
                calls,
                [
                    f"fetch:{tmp}/status-data",
                    "ready:0",
                    "collect:active_model",
                    "collect:active_model_1h",
                    "collect:active_model_1w",
                    "collect:active_model_1m",
                    "collect:pipeline_health",
                    "collect:data_granularity",
                    "collect:ops_harness",
                    f"push:{tmp}/status-data:Update agents-vm status snapshots",
                ],
            )

    def test_agents_vm_snapshots_pushes_and_fails_on_partial_collection_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res, calls = self._run_agents_vm_snapshots(Path(tmp), fail_sections=("pipeline_health",), readiness_ok=False)
            self.assertEqual(res.returncode, 1)
            self.assertIn("Imported active_model (status=ok)", res.stdout)
            self.assertIn("Imported ops_harness (status=ok)", res.stdout)
            self.assertIn("Failed to collect section(s): db_readiness pipeline_health", res.stderr)
            self.assertEqual(
                calls,
                [
                    f"fetch:{tmp}/status-data",
                    "ready:1",
                    "collect:active_model",
                    "collect:active_model_1h",
                    "collect:active_model_1w",
                    "collect:active_model_1m",
                    "collect:pipeline_health",
                    "collect:pipeline_health",
                    "collect:data_granularity",
                    "collect:ops_harness",
                    f"push:{tmp}/status-data:Update agents-vm status snapshots",
                ],
            )

    def test_agents_vm_snapshots_retries_transient_pipeline_health_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flag = Path(tmp) / "ph_once"
            harness = (
                f'python3() {{ if [[ ! -f "{flag}" ]]; then : > "{flag}"; return 1; fi; echo "Imported pipeline_health (status=ok)"; }}; '
                f'collect_pipeline_health "{tmp}"'
            )
            res = _source_run(
                AGENTS_VM_SNAPSHOTS_SH,
                harness,
                env={"PIPELINE_HEALTH_RETRY_DELAY_SECONDS": "0"},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("Retrying pipeline_health collection (1/2)...", res.stderr)
            self.assertIn("Imported pipeline_health (status=ok)", res.stdout)

    def test_agents_vm_snapshots_uses_extended_readiness_and_pipeline_health_timeouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "calls.log"
            harness = (
                f'curl() {{ echo "curl:$*" >> "{log_file}"; echo ok; }}; '
                f'python3() {{ echo "py:$*" >> "{log_file}"; }}; '
                f'collect_sections "{tmp}"'
            )
            res = _source_run(
                AGENTS_VM_SNAPSHOTS_SH,
                harness,
                env={"GITHUB_REPOSITORY": "wlindley/forecast"},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = log_file.read_text(encoding="utf-8").splitlines()
            self.assertIn("--max-time 60", calls[0])
            self.assertIn("http://127.0.0.1:8080/api/health?mode=ready", calls[0])
            for sec in ("active_model", "active_model_1h", "active_model_1w", "active_model_1m"):
                am_call = next(c for c in calls if f"--section {sec} " in f"{c} ")
                self.assertIn("--timeout 30", am_call)
            ph_call = next(c for c in calls if "--section pipeline_health" in c)
            self.assertIn("--timeout 90", ph_call)
            dg_call = next(c for c in calls if "--section data_granularity" in c)
            self.assertIn("--timeout 240", dg_call)
            self.assertIn("--max-bytes 4194304", dg_call)

    def test_status_page_fast_subcommand_reuses_in_ci_and_skips_push(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            log_file = root / "calls.log"
            harness = (
                f'cd "{work}" && '
                'npm() { mkdir -p site/dist && printf "<html>ok</html>" > site/dist/index.html; }; '
                f'fetch_status_data() {{ mkdir -p "$1"; echo "fetch:$1" >> "{log_file}"; }}; '
                f'python3() {{ echo "python3:$*" >> "{log_file}"; }}; '
                f'push_status_data() {{ echo "push:$1:$2" >> "{log_file}"; }}; '
                'main fast'
            )
            res = _source_run(STATUS_PAGE_SH, harness, env={"RUNNER_TEMP": str(root), "TRIGGER_NAME": "schedule"})
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls[0], f"fetch:{root}/status-data")
            self.assertEqual(calls[1], f"fetch:{root}/status-data.active")
            self.assertIn("--reuse-in-ci", calls[2])
            self.assertIn("--no-write-history", calls[2])
            self.assertEqual(calls[3], "python3:-m status_page validate --out-dir site/dist")
            self.assertEqual(len(calls), 4)
            self.assertTrue((work / "site" / "dist" / ".nojekyll").is_file())

    def test_agents_vm_snapshots_active_model_subcommand_collects_only_active_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "calls.log"
            harness = (
                f'fetch_status_data() {{ mkdir -p "$1"; echo "fetch:$1" >> "{log_file}"; }}; '
                f'push_status_active() {{ echo "push_active:$1:$2" >> "{log_file}"; }}; '
                f'push_status_data() {{ echo "push:$1:$2" >> "{log_file}"; }}; '
                f'python3() {{ echo "python3:$*" >> "{log_file}"; }}; '
                'main active_model'
            )
            res = _source_run(AGENTS_VM_SNAPSHOTS_SH, harness, env={"RUNNER_TEMP": str(tmp)})
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls[0], f"fetch:{tmp}/status-data")
            self.assertIn("--section active_model", calls[1])
            self.assertIn(f"--history-dir {tmp}/status-active", calls[1])
            self.assertIn("--max-age-seconds 3600", calls[1])
            self.assertIn("--section active_model_1h", calls[2])
            self.assertIn("--section active_model_1w", calls[3])
            self.assertIn("--section active_model_1m", calls[4])
            self.assertEqual(calls[5], f"push_active:{tmp}/status-active:Update active_model status snapshot")
            self.assertEqual(calls[6], f"push:{tmp}/status-data:Update active_model status history")
            self.assertEqual(len(calls), 7)

    def test_tests_sh_reuses_valid_cached_venv_and_rebuilds_on_hash_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            req = root / "requirements.txt"
            req.write_text("pytest==1.0\n", encoding="utf-8")
            venv = root / "venv"
            log = root / "install.log"
            install_stub = (
                f'install_requirements() {{ '
                f'echo "install:$1:$2" >> "{log}"; '
                f'mkdir -p "$1/bin"; '
                f'printf "#!/usr/bin/env bash\\nexit 0\\n" > "$1/bin/python"; '
                f'chmod +x "$1/bin/python"; '
                f'}}; '
            )
            r1 = _source_run(TESTS_SH, install_stub + f'ensure_venv "{venv}" "{req}"')
            self.assertEqual(r1.returncode, 0, r1.stderr)
            r2 = _source_run(TESTS_SH, install_stub + f'ensure_venv "{venv}" "{req}"')
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("Reusing cached virtualenv", r2.stdout)
            self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 1)

            req.write_text("pytest==2.0\n", encoding="utf-8")
            r3 = _source_run(TESTS_SH, install_stub + f'ensure_venv "{venv}" "{req}"')
            self.assertEqual(r3.returncode, 0, r3.stderr)
            self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 2)

    def test_tests_sh_main_runs_parallel_consolidated_mypy_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            (work / "requirements.txt").write_text("mypy==1.0\n", encoding="utf-8")
            venv = root / "venv"
            (venv / "bin").mkdir(parents=True)
            log = root / "run.log"
            fake_py = venv / "bin" / "python"
            fake_py.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{log}"\n', encoding="utf-8")
            fake_py.chmod(0o755)
            mypy_cache = root / "mypy-cache"
            res = _source_run(
                TESTS_SH,
                f'cd "{work}" && ensure_venv() {{ :; }} && main',
                env={"TEST_VENV_DIR": str(venv), "MYPY_CACHE_DIR": str(mypy_cache), "TEST_JOBS": "4"},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(mypy_cache.is_dir())
            line = log.read_text(encoding="utf-8").strip()
            self.assertEqual(line, f"tools/run_tests.py --jobs 4 --consolidated-mypy --mypy-cache-dir {mypy_cache}")

    def test_post_merge_manual_steps_sh_invokes_python_module(self) -> None:
        script = WORKFLOW_SCRIPTS_DIR / "post-merge-manual-steps.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            event_file = root / "event.json"
            event_file.write_text('{"pull_request": {"number": 244, "merged": true}}', encoding="utf-8")
            log = root / "calls.log"
            harness = f'python3() {{ echo "${{PYTHONPATH:-}}|$*" >> "{log}"; }}; main'
            res = _source_run(
                script,
                harness,
                env={
                    "GITHUB_EVENT_PATH": str(event_file),
                    "GITHUB_REPOSITORY": "wlindley/forecast",
                    "PYTHONPATH": "",
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(
                log.read_text(encoding="utf-8").strip(),
                f"tools|-m issue_agent.post_merge_manual_step --event-path {event_file} --repo wlindley/forecast --owner wlindley",
            )

    def test_code_review_sh_emits_warning_and_error_annotations(self) -> None:
        script = WORKFLOW_SCRIPTS_DIR / "code-review.sh"
        ok_res = _source_run(script, 'emit_code_review_status \'{"status": "ok", "summary": "8/10 reviewed"}\'')
        self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
        self.assertEqual(ok_res.stdout.strip(), "")

        stale_res = _source_run(script, 'emit_code_review_status \'{"status": "stale", "summary": "4/10 · quota-capped"}\'')
        self.assertEqual(stale_res.returncode, 0, stale_res.stderr)
        self.assertIn("::warning::Qualitative code review is stale: 4/10 · quota-capped", stale_res.stdout)

        err_res = _source_run(script, 'emit_code_review_status \'{"status": "error", "summary": "0/10 · judge failed"}\'')
        self.assertEqual(err_res.returncode, 1)
        self.assertIn("::error::Qualitative code review failed: 0/10 · judge failed", err_res.stdout)

    def test_backtest_sh_prunes_old_runs_and_preserves_current(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            runs.mkdir()
            for idx, name in enumerate(("r1", "r2", "r3", "r4", "r5")):
                d = runs / name
                d.mkdir()
                ts = 1_700_000_000 + idx * 100
                os.utime(d, (ts, ts))
            res = _source_run(BACKTEST_SH, f'prune_old_runs "{runs}" 3 "r1"')
            self.assertEqual(res.returncode, 0, res.stderr)
            remaining = sorted(p.name for p in runs.iterdir())
            self.assertEqual(remaining, ["r1", "r4", "r5"])


if __name__ == "__main__":
    unittest.main()
