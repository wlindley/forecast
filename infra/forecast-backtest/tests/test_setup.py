import os
import re
import subprocess
import unittest
from pathlib import Path

from forecast_common.testing import assert_bash_syntax_and_shellcheck

INFRA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = INFRA_DIR.parents[1]
SYSTEMD_DIR = INFRA_DIR / "systemd"
SETUP_SH = INFRA_DIR / "setup.sh"
DATA_SETUP_SH = REPO_ROOT / "infra" / "forecast-data" / "setup.sh"
SLICE_PATH = SYSTEMD_DIR / "forecast-backtest.slice"
SERVICE_TEMPLATE_PATH = SYSTEMD_DIR / "forecast-backtest-runner.service.template"
NON_ROOT = unittest.skipIf(os.geteuid() == 0, "needs a non-root user")


def run_setup(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SETUP_SH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def parse_systemd_unit(path: Path) -> dict[str, dict[str, list[str]]]:
    sections: dict[str, dict[str, list[str]]] = {}
    current: dict[str, list[str]] | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = sections.setdefault(line[1:-1], {})
            continue
        if current is not None and "=" in line:
            key, value = line.split("=", 1)
            current.setdefault(key.strip(), []).append(value.strip())
    return sections


class StaticChecksTest(unittest.TestCase):
    def test_scripts_parse_and_pass_shellcheck(self) -> None:
        scripts = sorted(INFRA_DIR.glob("*.sh"))
        self.assertIn(SETUP_SH, scripts)
        assert_bash_syntax_and_shellcheck(self, scripts, script_dir=INFRA_DIR)


class SetupArgumentsTest(unittest.TestCase):
    def test_requires_bucket_argument(self) -> None:
        result = run_setup()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage: setup.sh", result.stderr)

    def test_rejects_extra_arguments(self) -> None:
        self.assertEqual(run_setup("gs://bucket-a", "extra").returncode, 2)

    def test_rejects_invalid_bucket_uri(self) -> None:
        result = run_setup("http://not-gcs")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid GCS bucket URI", result.stderr)

    @NON_ROOT
    def test_requires_root_for_valid_bucket(self) -> None:
        result = run_setup("gs://valid-backtest-bucket")
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be run as root", result.stderr)


class SetupIsolationInvariantsTest(unittest.TestCase):
    def _non_comment_code(self, path: Path) -> str:
        return "\n".join(
            line for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        )

    def test_setup_provisions_least_privilege_user_dirs_and_readonly_data_acls(self) -> None:
        code = self._non_comment_code(SETUP_SH)
        collapsed = " ".join(code.replace("\\\n", " ").split())
        self.assertIn("SERVICE_USER=forecast-backtest", code)
        self.assertIn("DATA_RO_GROUP=forecast-data-ro", code)
        self.assertIn('chmod 700 "${home}"', code)
        self.assertIn('-m 750 "${BACKTEST_DIR}" "${BACKTEST_DIR}/runs" "${BACKTEST_DIR}/artifacts"', collapsed)
        self.assertIn('-m 640 /dev/stdin "${CONFIG_DIR}/config.env"', code)
        self.assertIn('setfacl -m "g:${DATA_RO_GROUP}:rx" "${DATA_DIR}"', code)
        self.assertIn('setfacl -d -m "g:${DATA_RO_GROUP}:rX" "${DATA_DIR}"', code)
        self.assertIn('setfacl -b "${DATA_DIR}/.gcloud"', code)
        self.assertIn('chmod 700 "${DATA_DIR}/.gcloud"', code)
        self.assertIn('setfacl -R -m "g:${DATA_RO_GROUP}:rX" "${DATA_DIR}/parquet"', code)
        self.assertIn('setfacl -R -d -m "g:${DATA_RO_GROUP}:rX" "${DATA_DIR}/parquet"', code)
        self.assertIn('setfacl -m "g:${DATA_RO_GROUP}:r" "${db_file}"', code)
        self.assertIn("validate_slice_file", code)
        self.assertIn("render_runner_service", code)
        self.assertIn("sync_runner_path", code)
        self.assertIn("systemctl daemon-reload", code)

    def test_setup_never_grants_sudo_write_data_or_forecast_data_env_access(self) -> None:
        code = self._non_comment_code(SETUP_SH)
        self.assertNotIn("/etc/sudoers", code)
        self.assertNotRegex(code, r"usermod\b.*\b(sudo|forecast-data)\b")
        self.assertNotRegex(code, r"setfacl\b.*DATA_RO_GROUP[^\n]*w")
        self.assertNotIn("/etc/forecast-data", code)
        data_code = self._non_comment_code(DATA_SETUP_SH)
        self.assertIn('chmod 600 "${CONFIG_DIR}/env"', data_code)
        self.assertIn('chown "${SERVICE_USER}:${SERVICE_USER}" "${CONFIG_DIR}/env"', data_code)


class SliceUnitTest(unittest.TestCase):
    def test_slice_declares_every_cgroup_v2_resource_directive(self) -> None:
        unit = parse_systemd_unit(SLICE_PATH)
        self.assertIn("Slice", unit)
        expected = {
            "CPUAccounting": ["true"],
            "CPUWeight": ["10"],
            "CPUQuota": ["150%"],
            "MemoryAccounting": ["true"],
            "MemoryHigh": ["1800M"],
            "MemoryMax": ["2200M"],
            "MemorySwapMax": ["512M"],
            "IOAccounting": ["true"],
            "IOWeight": ["10"],
        }
        for key, value in expected.items():
            with self.subTest(directive=key):
                self.assertEqual(unit["Slice"].get(key), value)


class RunnerServiceTemplateTest(unittest.TestCase):
    def test_runner_service_enforces_slice_scheduling_thread_caps_and_hardening(self) -> None:
        unit = parse_systemd_unit(SERVICE_TEMPLATE_PATH)
        svc = unit["Service"]
        self.assertEqual(svc["Slice"], ["forecast-backtest.slice"])
        self.assertEqual(svc["User"], ["forecast-backtest"])
        self.assertEqual(svc["Group"], ["forecast-backtest"])
        self.assertEqual(svc["SupplementaryGroups"], ["forecast-data-ro"])
        self.assertEqual(svc["Nice"], ["19"])
        self.assertEqual(svc["IOSchedulingClass"], ["idle"])
        self.assertEqual(svc["NoNewPrivileges"], ["true"])
        self.assertEqual(svc["PrivateTmp"], ["true"])
        self.assertEqual(svc["ProtectSystem"], ["strict"])
        self.assertEqual(svc["ReadWritePaths"], ["/var/lib/forecast-backtest /home/forecast-backtest"])
        self.assertEqual(svc["ReadOnlyPaths"], ["/var/lib/forecast-data"])
        self.assertEqual(svc["EnvironmentFile"], ["/etc/forecast-backtest/config.env"])
        self.assertEqual(svc["UMask"], ["0027"])
        envs = set(svc.get("Environment", []))
        for cap in (
            "OMP_NUM_THREADS=2",
            "OPENBLAS_NUM_THREADS=2",
            "MKL_NUM_THREADS=2",
            "NUMEXPR_NUM_THREADS=2",
        ):
            self.assertIn(cap, envs)

    def test_runner_service_never_reads_secrets_or_writes_forecast_data_or_agent_homes(self) -> None:
        unit = parse_systemd_unit(SERVICE_TEMPLATE_PATH)
        svc = unit["Service"]
        rw_paths = " ".join(svc["ReadWritePaths"]).split()
        self.assertNotIn("/var/lib/forecast-data", rw_paths)
        self.assertNotIn("/etc/forecast-data", rw_paths)
        self.assertNotIn("/home/forecast-agent", rw_paths)
        inaccessible = " ".join(svc["InaccessiblePaths"]).split()
        self.assertIn("-/etc/forecast-data", inaccessible)
        self.assertIn("-/home/forecast-agent", inaccessible)
        raw = SERVICE_TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertNotIn("/etc/forecast-data/env", raw)
        sup_groups = " ".join(svc["SupplementaryGroups"]).split()
        self.assertNotIn("forecast-data", sup_groups)
        self.assertNotIn("sudo", sup_groups)


WORKFLOW_YAML = REPO_ROOT / ".github" / "workflows" / "backtest.yml"
WORKFLOW_SH = REPO_ROOT / "infra" / "workflows" / "backtest.sh"


class LiveBacktestWorkflowTest(unittest.TestCase):
    def test_live_workflow_enforces_dispatch_guard_concurrency_and_env_forwarding(self) -> None:
        raw_yaml = WORKFLOW_YAML.read_text(encoding="utf-8")
        non_comment = "\n".join(line for line in raw_yaml.splitlines() if not line.lstrip().startswith("#"))
        self.assertNotRegex(non_comment, r"\bpull_request(_target)?\b")
        for expected in (
            "workflow_dispatch:", "push:", "branches: [main]", '"forecasting/**"',
            "schedule:", 'cron: "17 19 * * 0"', "ref: main", "fetch-depth: 0",
            "runs-on: [self-hosted, forecast-backtest]", "runs-on: ubuntu-latest",
            "group: forecast-backtest", "cancel-in-progress: false", "fail-fast: false",
            "actions/upload-artifact@", "actions/download-artifact@",
            "options: [verify, train_and_verify, monte_carlo]", 'default: "verify"',
            "bash infra/workflows/backtest.sh prepare",
            "bash infra/workflows/backtest.sh evaluate",
            "bash infra/workflows/backtest.sh merge-publish",
            "(github.event_name == 'workflow_dispatch' && github.actor == 'wlindley')",
            "(github.event_name == 'push' && github.ref == 'refs/heads/main')",
            "(github.event_name == 'schedule' && github.ref == 'refs/heads/main')",
        ):
            self.assertIn(expected, non_comment)
        for field in (
            "spec_path", "mode", "models", "series", "start_date",
            "end_date", "horizon_seconds", "mc_trials", "resume_run_id",
        ):
            self.assertRegex(non_comment, rf"(?m)^\s+{re.escape(field)}:")
        for line in non_comment.splitlines():
            if "${{ inputs." in line or "${{ github.event." in line:
                self.assertRegex(line, r"^\s+BT_[A-Z_]+:\s+\$\{\{\s*(inputs|github\.event)\.")

    def test_workflow_script_preserves_backtest_flags_fallbacks_and_lint(self) -> None:
        script = WORKFLOW_SH.read_text(encoding="utf-8")
        for expected in (
            "snapshots/models/latest.json", "push_status_data",
            "--artifacts-dir", "--artifact-bucket", "--lock-path",
            "--snapshot-out", "--previous-snapshot", "--models changed",
            "--changed-since", "--merge-leaderboard", "--summary-md", "--allow-partial",
            "prepare-shards", "run-shard", "merge-shards",
            "status_page import-external",
            '${BT_MODE:-verify}', '${BT_MODELS:-all}',
            '${BT_SERIES:-heatpump/fleet_total,nz_emi/total/NZ}',
            'default_horizon="3600"', 'default_horizon="all"',
            '${BT_HORIZON_SECONDS:-${default_horizon}}', '${BT_MC_TRIALS:-0}',
        ):
            self.assertIn(expected, script)
        assert_bash_syntax_and_shellcheck(self, [WORKFLOW_SH], script_dir=WORKFLOW_SH.parent)


if __name__ == "__main__":
    unittest.main()
