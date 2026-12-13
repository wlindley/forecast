"""Boundary tests for infra/forecast-backtest/lib.sh (pure helpers, no root needed)."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

INFRA_DIR = Path(__file__).resolve().parents[1]
LIB = INFRA_DIR / "lib.sh"
SLICE_FILE = INFRA_DIR / "systemd" / "forecast-backtest.slice"
SERVICE_TEMPLATE = INFRA_DIR / "systemd" / "forecast-backtest-runner.service.template"


def call(function: str, *args: str, stdin_text: str = "") -> subprocess.CompletedProcess[str]:
    """Source lib.sh in a fresh bash process and call one helper function."""
    script = 'source "$0"; "$@"'
    return subprocess.run(
        ["bash", "-c", script, str(LIB), function, *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )


class ValidBucketUriTest(unittest.TestCase):
    def test_accepts_valid_gcs_bucket_and_prefix(self) -> None:
        for uri in ("gs://my-project-forecast-data", "gs://my-bucket/", "gs://my-bucket/prod/v1/"):
            with self.subTest(uri=uri):
                self.assertEqual(call("valid_bucket_uri", uri).returncode, 0)

    def test_rejects_invalid_and_unsafe_uris(self) -> None:
        bad_uris = (
            "", "s3://bucket", "gs://", "gs://ab", "gs://Bad_Bucket",
            "gs://valid-bucket/../escape", "gs://valid-bucket/a//b", "gs://valid-bucket/a b",
            "gs://valid-bucket/./dot", "gs://valid-bucket/a;rm",
        )
        for uri in bad_uris:
            with self.subTest(uri=uri):
                self.assertNotEqual(call("valid_bucket_uri", uri).returncode, 0)

    def test_normalize_and_artifact_bucket_uri(self) -> None:
        self.assertEqual(call("normalize_bucket_uri", "gs://my-bucket///").stdout, "gs://my-bucket\n")
        self.assertEqual(
            call("artifact_bucket_uri", "gs://my-bucket/").stdout,
            "gs://my-bucket/backtest-artifacts\n",
        )
        self.assertEqual(
            call("artifact_bucket_uri", "gs://my-bucket/backtest-artifacts/").stdout,
            "gs://my-bucket/backtest-artifacts\n",
        )
        self.assertEqual(
            call("artifact_bucket_uri", "gs://my-bucket/prod").stdout,
            "gs://my-bucket/prod/backtest-artifacts\n",
        )


class ValidRunnerDirTest(unittest.TestCase):
    def test_accepts_clean_absolute_runner_paths(self) -> None:
        for path in ("/home/forecast-backtest/actions-runner", "/opt/runners/backtest_1"):
            with self.subTest(path=path):
                self.assertEqual(call("valid_runner_dir", path).returncode, 0)

    def test_rejects_relative_traversal_trailing_slash_and_metachars(self) -> None:
        bad_paths = (
            "", "/", "relative/runner", "/home/forecast-backtest/actions-runner/",
            "/home/forecast-backtest/../root", "/home/forecast-backtest/./runner",
            "/home/forecast-backtest//runner", "/home/forecast-backtest/my runner",
            "/home/forecast-backtest/runner;id", "/home/forecast-backtest/$(whoami)",
        )
        for path in bad_paths:
            with self.subTest(path=path):
                self.assertNotEqual(call("valid_runner_dir", path).returncode, 0)


class ValidResourceLimitsTest(unittest.TestCase):
    def test_accepts_canonical_e2_medium_slice_limits(self) -> None:
        res = call("valid_resource_limits", "10", "75%", "1024M", "1536M", "256M", "10")
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_rejects_out_of_bounds_or_inverted_limits(self) -> None:
        bad_cases = (
            ("0", "75%", "1024M", "1536M", "256M", "10"),
            ("10001", "75%", "1024M", "1536M", "256M", "10"),
            ("10", "0%", "1024M", "1536M", "256M", "10"),
            ("10", "101%", "1024M", "1536M", "256M", "10"),
            ("10", "75", "1024M", "1536M", "256M", "10"),
            ("10", "75%", "64M", "1536M", "256M", "10"),
            ("10", "75%", "1536M", "1536M", "256M", "10"),
            ("10", "75%", "1600M", "1536M", "256M", "10"),
            ("10", "75%", "1024M", "2500M", "256M", "10"),
            ("10", "75%", "1024M", "1536M", "2048M", "10"),
            ("10", "75%", "1024M", "1536M", "256M", "0"),
            ("10", "75%", "1024M", "1536M", "256M", "10001"),
        )
        for args in bad_cases:
            with self.subTest(args=args):
                self.assertNotEqual(call("valid_resource_limits", *args).returncode, 0)

    def test_validate_slice_file_passes_repo_slice_and_rejects_missing_accounting(self) -> None:
        ok = call("validate_slice_file", str(SLICE_FILE))
        self.assertEqual(ok.returncode, 0, ok.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.slice"
            bad.write_text(
                SLICE_FILE.read_text(encoding="utf-8").replace("MemoryAccounting=true", "MemoryAccounting=false"),
                encoding="utf-8",
            )
            self.assertNotEqual(call("validate_slice_file", str(bad)).returncode, 0)
            self.assertNotEqual(call("validate_slice_file", str(Path(tmp) / "missing.slice")).returncode, 0)


class RequireRootTest(unittest.TestCase):
    @unittest.skipIf(os.geteuid() == 0, "needs a non-root user")
    def test_fails_with_message_for_non_root(self) -> None:
        result = call("require_root")
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be run as root", result.stderr)


class RenderConfigAndServiceTest(unittest.TestCase):
    def test_render_config_env_outputs_paths_artifact_bucket_caps_and_gcloud_path(self) -> None:
        out = call(
            "render_config_env",
            "gs://my-project-forecast-data/",
            "/var/lib/forecast-data",
            "/var/lib/forecast-backtest",
        ).stdout
        env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        self.assertEqual(env["FORECAST_DATA_DIR"], "/var/lib/forecast-data")
        self.assertEqual(env["FORECAST_BACKTEST_DIR"], "/var/lib/forecast-backtest")
        self.assertEqual(env["FORECAST_ARTIFACT_BUCKET"], "gs://my-project-forecast-data/backtest-artifacts")
        self.assertEqual(env["CLOUDSDK_CONFIG"], "/var/lib/forecast-backtest/.gcloud")
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            self.assertEqual(env[var], "1")
        entries = env["PATH"].split(":")
        self.assertLess(entries.index("/usr/bin"), entries.index("/snap/google-cloud-cli/current/bin"))
        self.assertLess(entries.index("/snap/google-cloud-cli/current/bin"), entries.index("/snap/bin"))
        self.assertLess(entries.index("/snap/google-cloud-sdk/current/bin"), entries.index("/snap/bin"))
        self.assertNotEqual(call("render_config_env", "http://bad-uri").returncode, 0)

    def test_render_runner_service_substitutes_runner_dir_and_rejects_bad_inputs(self) -> None:
        runner_dir = "/home/forecast-backtest/actions-runner"
        rendered = call("render_runner_service", str(SERVICE_TEMPLATE), runner_dir)
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        self.assertIn(f"WorkingDirectory={runner_dir}\n", rendered.stdout)
        self.assertIn(f"ExecStart={runner_dir}/run.sh\n", rendered.stdout)
        self.assertIn(f"ConditionFileNotEmpty={runner_dir}/.runner\n", rendered.stdout)
        self.assertNotIn("@@", rendered.stdout)
        self.assertNotEqual(call("render_runner_service", str(SERVICE_TEMPLATE), "bad/rel").returncode, 0)
        self.assertNotEqual(call("render_runner_service", "/no/such/template", runner_dir).returncode, 0)

    def test_render_runner_path_places_classic_snap_gcloud_ahead_of_snap_bin(self) -> None:
        default_path = call("render_runner_path", "").stdout.strip()
        self.assertEqual(default_path, call("backtest_runtime_path").stdout.strip())

        login_path = "/home/forecast-backtest/.local/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin"
        fixed = call("render_runner_path", login_path).stdout.strip()
        entries = fixed.split(":")
        self.assertEqual(entries[0], "/home/forecast-backtest/.local/bin")
        self.assertLess(entries.index("/usr/bin"), entries.index("/snap/google-cloud-cli/current/bin"))
        self.assertLess(entries.index("/snap/google-cloud-cli/current/bin"), entries.index("/snap/bin"))
        self.assertLess(entries.index("/snap/google-cloud-sdk/current/bin"), entries.index("/snap/bin"))
        # Idempotent on already-fixed PATH and reorders misordered PATH.
        self.assertEqual(call("render_runner_path", fixed).stdout.strip(), fixed)
        misordered = "/usr/bin:/snap/bin:/snap/google-cloud-cli/current/bin"
        reordered = call("render_runner_path", misordered).stdout.strip().split(":")
        self.assertLess(reordered.index("/snap/google-cloud-cli/current/bin"), reordered.index("/snap/bin"))
        # Appends classic-snap dirs when /snap/bin is absent.
        no_snap = call("render_runner_path", "/usr/local/bin:/usr/bin").stdout.strip().split(":")
        self.assertEqual(
            no_snap,
            ["/usr/local/bin", "/usr/bin", "/snap/google-cloud-cli/current/bin", "/snap/google-cloud-sdk/current/bin"],
        )


class RunnerHelpersTest(unittest.TestCase):
    def test_runner_arch_and_parse_runner_release(self) -> None:
        self.assertEqual(call("runner_arch", "x86_64").stdout.strip(), "x64")
        self.assertEqual(call("runner_arch", "aarch64").stdout.strip(), "arm64")
        self.assertEqual(call("runner_arch", "arm64").stdout.strip(), "arm64")
        self.assertNotEqual(call("runner_arch", "riscv64").returncode, 0)

        sha = "b" * 64
        url = "https://github.com/actions/runner/releases/download/v2.338.2/actions-runner-linux-x64-2.338.2.tar.gz"
        payload = json.dumps({"assets": [
            {"name": "actions-runner-linux-x64-2.338.2.tar.gz", "browser_download_url": url, "digest": f"sha256:{sha}"},
        ]})
        ok = call("parse_runner_release", "x64", stdin_text=payload)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(ok.stdout.strip(), f"{url}\t{sha}")
        self.assertNotEqual(call("parse_runner_release", "arm64", stdin_text=payload).returncode, 0)

    def test_next_step_message_reflects_runner_registration_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unreg = call("next_step_message", tmp)
            self.assertEqual(unreg.returncode, 0)
            self.assertIn("Next: register the GitHub runner", unreg.stdout)
            (Path(tmp) / ".runner").write_text("{}\n", encoding="utf-8")
            reg = call("next_step_message", tmp)
            self.assertEqual(reg.returncode, 0)
            self.assertIn("already registered", reg.stdout)


if __name__ == "__main__":
    unittest.main()
