import unittest
from pathlib import Path
from typing import Sequence

from forecast_data.boundaries.object_store import (
    CommandResult, GcsCliObjectStore, ObjectStore, ObjectStoreError,
)


class _RecordingRunner:
    def __init__(self, result: CommandResult = CommandResult(0)) -> None:
        self._result = result
        self.commands: list[tuple[str, ...]] = []

    def __call__(self, args: Sequence[str]) -> CommandResult:
        self.commands.append(tuple(args))
        return self._result


class ObjectStoreTest(unittest.TestCase):
    def test_sync_up_and_down_build_expected_gcloud_rsync_commands(self):
        runner = _RecordingRunner()
        store = GcsCliObjectStore(runner=runner)
        self.assertIsInstance(store, ObjectStore)
        store.sync_up(Path("/data/parquet"), "gs://my-bucket/parquet")
        store.sync_down("gs://my-bucket/parquet", Path("/tmp/stage"), delete_unmatched=True)
        self.assertEqual(
            runner.commands,
            [
                ("gcloud", "storage", "rsync", "--recursive", "/data/parquet", "gs://my-bucket/parquet"),
                ("gcloud", "storage", "rsync", "--recursive", "--delete-unmatched-destination-objects",
                 "gs://my-bucket/parquet", "/tmp/stage"),
            ],
        )

    def test_upload_download_and_list_objects(self):
        runner = _RecordingRunner(CommandResult(0, stdout="gs://b/snap-1/\n\ngs://b/snap-2/\n"))
        store = GcsCliObjectStore(gcloud_bin="/usr/bin/gcloud", runner=runner)
        store.upload_file(Path("/tmp/manifest.json"), "gs://b/manifest.json")
        store.download_file("gs://b/manifest.json", Path("/tmp/out.json"))
        found = store.list_objects("gs://b/")
        self.assertEqual(found, ("gs://b/snap-1/", "gs://b/snap-2/"))
        self.assertEqual(runner.commands[0], ("/usr/bin/gcloud", "storage", "cp", "/tmp/manifest.json", "gs://b/manifest.json"))
        self.assertEqual(runner.commands[1], ("/usr/bin/gcloud", "storage", "cp", "gs://b/manifest.json", "/tmp/out.json"))
        self.assertEqual(runner.commands[2], ("/usr/bin/gcloud", "storage", "ls", "gs://b/"))

    def test_list_objects_returns_empty_when_no_objects_match(self):
        runner = _RecordingRunner(CommandResult(1, stderr="ERROR: One or more URLs matched no objects."))
        self.assertEqual(GcsCliObjectStore(runner=runner).list_objects("gs://b/missing/"), ())

    def test_rejects_invalid_gcs_uris_and_wraps_cli_failures(self):
        store = GcsCliObjectStore(runner=_RecordingRunner(CommandResult(1, stderr="AccessDenied")))
        for bad_uri in ("", "s3://bucket/x", "gs://", "gs:///no-bucket", "gs://bucket with space/x"):
            with self.subTest(bad_uri=bad_uri), self.assertRaises(ValueError):
                store.upload_file(Path("/tmp/a"), bad_uri)
        with self.assertRaises(ObjectStoreError) as ctx:
            store.upload_file(Path("/tmp/a"), "gs://bucket/a")
        self.assertEqual((ctx.exception.returncode, ctx.exception.stderr), (1, "AccessDenied"))
