"""Boundary and security-invariant tests for infra/forecast-backtest/setup.sh and systemd units."""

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
README_MD = INFRA_DIR / "README.md"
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
    """Parse a systemd unit preserving repeated keys (e.g. multiple Environment= lines)."""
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
        # Cross-check that forecast-data/setup.sh keeps /etc/forecast-data/env at 600 forecast-data:forecast-data.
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
            "CPUQuota": ["75%"],
            "MemoryAccounting": ["true"],
            "MemoryHigh": ["1024M"],
            "MemoryMax": ["1536M"],
            "MemorySwapMax": ["256M"],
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
            "OMP_NUM_THREADS=1",
            "OPENBLAS_NUM_THREADS=1",
            "MKL_NUM_THREADS=1",
            "NUMEXPR_NUM_THREADS=1",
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


class ReadmeWorkflowSnippetTest(unittest.TestCase):
    def _extract_workflow_yaml(self) -> str:
        readme = README_MD.read_text(encoding="utf-8")
        match = re.search(r"```yaml\n(.*?)\n```", readme, re.DOTALL)
        self.assertIsNotNone(match, "README.md must include a fenced ```yaml workflow snippet")
        assert match is not None
        return match.group(1)

    def test_readme_documents_owner_and_maintainer_guides_without_svc_install(self) -> None:
        readme = README_MD.read_text(encoding="utf-8")
        self.assertIn("## Consumer / Owner Guide", readme)
        self.assertIn("## Maintainer Guide", readme)
        self.assertIn("sudo bash", readme)
        self.assertIn("forecast-backtest/setup.sh", readme)
        self.assertIn("systemctl start forecast-backtest-runner.service", readme)
        self.assertIn("forecast-backtest.slice", readme)

    def test_workflow_snippet_enforces_dispatch_guard_concurrency_inputs_and_outputs(self) -> None:
        raw_yaml = self._extract_workflow_yaml()
        non_comment = "\n".join(line for line in raw_yaml.splitlines() if not line.lstrip().startswith("#"))
        self.assertIn("workflow_dispatch:", non_comment)
        self.assertIn("push:", non_comment)
        self.assertIn("branches: [main]", non_comment)
        self.assertIn('"forecasting/**"', non_comment)
        self.assertIn("schedule:", non_comment)
        self.assertIn('cron: "0 11 * * 0"', non_comment)
        self.assertNotRegex(non_comment, r"\bpull_request(_target)?\b")
        for guard in (
            "(github.event_name == 'workflow_dispatch' && github.actor == 'wlindley')",
            "(github.event_name == 'push' && github.ref == 'refs/heads/main')",
            "(github.event_name == 'schedule' && github.ref == 'refs/heads/main')",
        ):
            self.assertIn(guard, non_comment)
        self.assertIn("ref: main", non_comment)
        self.assertIn("fetch-depth: 0", non_comment)
        self.assertIn("runs-on: [self-hosted, forecast-backtest]", non_comment)
        self.assertIn("group: forecast-backtest", non_comment)
        self.assertIn("cancel-in-progress: false", non_comment)
        for field in (
            "spec_path", "mode", "models", "series", "start_date",
            "end_date", "horizon_seconds", "mc_trials", "resume_run_id",
        ):
            self.assertRegex(non_comment, rf"(?m)^\s+{re.escape(field)}:")
        self.assertIn("actions/upload-artifact@", non_comment)
        self.assertIn("infra/status-page/push_history.sh", non_comment)
        self.assertIn("snapshots/models/latest.json", non_comment)
        self.assertIn("options: [verify, train_and_verify, monte_carlo]", non_comment)
        self.assertIn('default: "verify"', non_comment)
        for flag in (
            "--artifacts-dir", "--artifact-bucket", "--lock-path",
            "--snapshot-out", "--previous-snapshot", "--models changed",
            "--changed-since", "--merge-leaderboard", "--summary-md",
            "status_page import-external",
        ):
            self.assertIn(flag, non_comment)
        for fallback in (
            'mode="${BT_MODE:-verify}"',
            'models="${BT_MODELS:-all}"',
            'series="${BT_SERIES:-heatpump/fleet_total,nz_emi/total/NZ}"',
            'horizon_seconds="${BT_HORIZON_SECONDS:-3600}"',
            'mc_trials="${BT_MC_TRIALS:-0}"',
        ):
            self.assertIn(fallback, non_comment)
        # Inputs and event refs must be passed via env: rather than interpolated directly inside shell run: lines.
        for line in non_comment.splitlines():
            if "${{ inputs." in line or "${{ github.event." in line:
                self.assertRegex(line, r"^\s+BT_[A-Z_]+:\s+\$\{\{\s*(inputs|github\.event)\.")

    def test_workflow_snippet_shell_blocks_pass_bash_syntax_check(self) -> None:
        raw_yaml = self._extract_workflow_yaml() + "\n"
        blocks = re.findall(r"        run: \|\n((?:          .*\n|\n)+)", raw_yaml)
        self.assertGreaterEqual(len(blocks), 5)
        for idx, raw_block in enumerate(blocks):
            script = "\n".join(line[10:] if line.startswith("          ") else line for line in raw_block.splitlines())
            proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
            self.assertEqual(proc.returncode, 0, f"bash -n failed on workflow run block #{idx}:\n{proc.stderr}")

    def test_workflow_snippet_run_step_parses_with_bash_syntax_check(self) -> None:
        raw_yaml = self._extract_workflow_yaml()
        match = re.search(
            r"name: Run backtest and stage model snapshot.*?run: \|\n(.*?)\n      - name:",
            raw_yaml,
            re.DOTALL,
        )
        self.assertIsNotNone(match, "Could not locate Run backtest shell block in README workflow snippet")
        assert match is not None
        script = "\n".join(line[10:] if line.startswith("          ") else line for line in match.group(1).splitlines())
        proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
        self.assertEqual(proc.returncode, 0, f"bash -n failed on workflow run block:\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
