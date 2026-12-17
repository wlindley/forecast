import os
import subprocess
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(os.path.dirname(HERE), "lib.sh")


def call(function, *args):
    script = 'source "$0"; "$@"'
    return subprocess.run(
        ["bash", "-c", script, LIB, function, *args],
        capture_output=True, text=True,
    )


class ValidBucketUriTest(unittest.TestCase):
    def test_accepts_valid_gcs_bucket_and_prefix(self):
        for uri in ("gs://my-project-forecast-data", "gs://my-bucket/", "gs://my-bucket/prod/v1/"):
            with self.subTest(uri=uri):
                self.assertEqual(call("valid_bucket_uri", uri).returncode, 0)

    def test_rejects_invalid_and_unsafe_uris(self):
        bad_uris = (
            "", "s3://bucket", "gs://", "gs://ab", "gs://Bad_Bucket",
            "gs://valid-bucket/../escape", "gs://valid-bucket/a//b", "gs://valid-bucket/a b",
        )
        for uri in bad_uris:
            with self.subTest(uri=uri):
                self.assertNotEqual(call("valid_bucket_uri", uri).returncode, 0)

    def test_normalize_strips_trailing_slashes(self):
        self.assertEqual(call("normalize_bucket_uri", "gs://my-bucket///").stdout, "gs://my-bucket\n")


class RequireRootTest(unittest.TestCase):
    @unittest.skipIf(os.geteuid() == 0, "needs a non-root user")
    def test_fails_with_message_for_non_root(self):
        result = call("require_root")
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be run as root", result.stderr)


class RenderConfigEnvTest(unittest.TestCase):
    def test_renders_expected_environment_and_snap_path(self):
        out = call("render_config_env", "gs://my-bucket/", "/var/lib/forecast-data").stdout
        self.assertIn("FORECAST_DATA_DIR=/var/lib/forecast-data\n", out)
        self.assertIn("FORECAST_BACKUP_BUCKET=gs://my-bucket\n", out)
        self.assertIn("CLOUDSDK_CONFIG=/var/lib/forecast-data/.gcloud\n", out)
        self.assertIn("PYTHONPATH=/opt/forecast-data/current\n", out)
        self.assertIn("PATH=/opt/forecast-data/current/venv/bin:", out)
        self.assertIn("/snap/bin", out)

    def test_path_resolves_classic_snap_gcloud_before_snap_confine_wrapper(self):
        out = call("render_config_env", "gs://my-bucket/", "/var/lib/forecast-data").stdout
        env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        entries = env["PATH"].split(":")
        self.assertIn("/snap/google-cloud-cli/current/bin", entries)
        self.assertIn("/snap/google-cloud-sdk/current/bin", entries)
        self.assertLess(entries.index("/usr/bin"), entries.index("/snap/google-cloud-cli/current/bin"))
        self.assertLess(entries.index("/snap/google-cloud-cli/current/bin"), entries.index("/snap/bin"))
        self.assertLess(entries.index("/snap/google-cloud-sdk/current/bin"), entries.index("/snap/bin"))


class EnsureVenvPthTest(unittest.TestCase):
    def test_writes_world_readable_pth_and_fails_without_site_packages(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            venv = os.path.join(tmp, "venv")
            self.assertNotEqual(call("ensure_venv_pth", venv, "/opt/forecast-data/current").returncode, 0)
            site_dir = os.path.join(venv, "lib", "python3.12", "site-packages")
            os.makedirs(site_dir)
            res = call("ensure_venv_pth", venv, "/opt/forecast-data/current")
            self.assertEqual(res.returncode, 0, res.stderr)
            pth = os.path.join(site_dir, "forecast_current.pth")
            with open(pth, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "/opt/forecast-data/current\n")
            self.assertEqual(os.stat(pth).st_mode & 0o777, 0o644)


if __name__ == "__main__":
    unittest.main()
