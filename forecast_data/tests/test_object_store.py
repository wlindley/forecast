import subprocess
import unittest
from pathlib import Path

from forecast_data.boundaries.object_store import GcsCliObjectStore, ObjectStore


class _RecordingRun:
    """Minimal stand-in for `subprocess.run` that records argv and returns/raises."""

    def __init__(self, stdout: str = "", error: subprocess.CalledProcessError | None = None) -> None:
        self._stdout = stdout
        self._error = error
        self.commands: list[tuple[str, ...]] = []

    def __call__(self, args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(tuple(args))
        if self._error is not None:
            raise self._error
        return subprocess.CompletedProcess(args=args, returncode=0, stdout=self._stdout, stderr="")


class ObjectStoreTest(unittest.TestCase):
    def test_rsync_and_cp_delegate_to_gcloud_storage(self) -> None:
        runner = _RecordingRun()
        store = GcsCliObjectStore(gcloud_bin="/usr/bin/gcloud", run=runner)
        self.assertIsInstance(store, ObjectStore)
        store.rsync(Path("/data/parquet"), "gs://my-bucket/parquet")
        store.rsync("gs://my-bucket/parquet", Path("/tmp/stage"), delete_unmatched=True)
        store.cp(Path("/tmp/manifest.json"), "gs://my-bucket/manifest.json")
        self.assertEqual(
            runner.commands,
            [
                ("/usr/bin/gcloud", "storage", "rsync", "--recursive", "/data/parquet", "gs://my-bucket/parquet"),
                ("/usr/bin/gcloud", "storage", "rsync", "--recursive", "--delete-unmatched-destination-objects",
                 "gs://my-bucket/parquet", "/tmp/stage"),
                ("/usr/bin/gcloud", "storage", "cp", "/tmp/manifest.json", "gs://my-bucket/manifest.json"),
            ],
        )

    def test_ls_parses_output_and_treats_no_match_as_empty(self) -> None:
        runner = _RecordingRun(stdout="gs://b/snap-1/\n\ngs://b/snap-2/\n")
        self.assertEqual(GcsCliObjectStore(run=runner).ls("gs://b/"), ("gs://b/snap-1/", "gs://b/snap-2/"))
        self.assertEqual(runner.commands, [("gcloud", "storage", "ls", "gs://b/")])

        no_match = subprocess.CalledProcessError(1, ["gcloud"], stderr="ERROR: One or more URLs matched no objects.")
        self.assertEqual(GcsCliObjectStore(run=_RecordingRun(error=no_match)).ls("gs://b/missing/"), ())

    def test_subprocess_failures_propagate_as_called_process_error(self) -> None:
        denied = subprocess.CalledProcessError(1, ["gcloud", "storage", "ls"], stderr="AccessDenied")
        store = GcsCliObjectStore(run=_RecordingRun(error=denied))
        with self.assertRaises(subprocess.CalledProcessError) as ctx:
            store.ls("gs://b/")
        self.assertEqual((ctx.exception.returncode, ctx.exception.stderr), (1, "AccessDenied"))
