"""Boundary tests for `forecast_common.files`."""
from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from forecast_common.files import atomic_write_text, sha256_file, swap_directory_atomic


class FilesTest(unittest.TestCase):
    def test_atomic_write_text_creates_parents_replaces_and_cleans_up_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "data.json"
            self.assertEqual(atomic_write_text(target, '{"v":1}\n', fsync=True), target)
            self.assertEqual(target.read_text(encoding="utf-8"), '{"v":1}\n')

            atomic_write_text(target, '{"v":2}\n')
            self.assertEqual(target.read_text(encoding="utf-8"), '{"v":2}\n')
            self.assertEqual([p.name for p in target.parent.iterdir()], ["data.json"])

            # Writing a non-str fails during write and cleans up its temp file.
            with self.assertRaises(TypeError):
                atomic_write_text(target, 123)  # type: ignore[arg-type]
            self.assertEqual(target.read_text(encoding="utf-8"), '{"v":2}\n')
            self.assertEqual([p.name for p in target.parent.iterdir()], ["data.json"])

    def test_swap_directory_atomic_first_install_replace_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live = root / "live"
            stage1 = root / ".stage-1"
            stage1.mkdir()
            (stage1 / "v.txt").write_text("v1", encoding="utf-8")

            swap_directory_atomic(stage1, live)
            self.assertEqual((live / "v.txt").read_text(encoding="utf-8"), "v1")
            self.assertFalse(stage1.exists())

            stage2 = root / ".stage-2"
            stage2.mkdir()
            (stage2 / "v.txt").write_text("v2", encoding="utf-8")
            swap_directory_atomic(stage2, live, backup_prefix=".bak-")
            self.assertEqual((live / "v.txt").read_text(encoding="utf-8"), "v2")
            self.assertEqual([p.name for p in root.iterdir()], ["live"])

            # Failing replace (missing staging dir) restores original live dir cleanly.
            with self.assertRaises(OSError):
                swap_directory_atomic(root / ".missing-stage", live, backup_prefix=".bak-")
            self.assertEqual((live / "v.txt").read_text(encoding="utf-8"), "v2")
            self.assertEqual([p.name for p in root.iterdir()], ["live"])

    def test_sha256_file_streams_chunks_and_rejects_bad_chunk_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            payload = b"forecast-common-digest-test-" * 100
            target = Path(tmp) / "payload.bin"
            target.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(sha256_file(target, chunk_size=17), expected)
            self.assertEqual(sha256_file(os.fspath(target)), expected)
            for bad in (0, -4, True):
                with self.assertRaises(ValueError):
                    sha256_file(target, chunk_size=bad)


if __name__ == "__main__":
    unittest.main()
