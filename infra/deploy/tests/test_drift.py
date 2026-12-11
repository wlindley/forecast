"""Boundary tests for read-only `forecast_deploy.drift` detection."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from forecast_deploy.drift import detect_helper_drift, format_helper_drift_hint


def _write_files(base: Path, files: dict[str, str]) -> None:
    base.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = base / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _pair(root: Path, installed_files: dict[str, str], checkout_files: dict[str, str]) -> tuple[Path, Path]:
    installed = root / "installed"
    source = root / "checkout"
    _write_files(installed, installed_files)
    _write_files(source / "infra" / "deploy" / "forecast_deploy", checkout_files)
    return installed, source


class DriftDetectionTest(unittest.TestCase):
    def test_identical_trees_ignore_pycache_and_bytecode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            files = {"__init__.py": "", "unit_validator.py": "v = 1\n", "sub/mod.py": "x = 2\n"}
            installed, source = _pair(Path(tmp), files, files)
            _write_files(installed, {"__pycache__/unit_validator.cpython-312.pyc": "bin", "stale.pyc": "bin"})
            _write_files(source / "infra/deploy/forecast_deploy", {"sub/__pycache__/mod.cpython-312.pyo": "bin"})
            self.assertEqual(detect_helper_drift(source, installed_dir=installed), ())
            self.assertIsNone(format_helper_drift_hint(source, installed_dir=installed))

    def test_detects_modified_added_and_removed_files_and_formats_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            installed, source = _pair(
                Path(tmp),
                {"unit_validator.py": "old\n", "old_mod.py": "removed\n", "same.py": "ok\n"},
                {"unit_validator.py": "new\n", "new_mod.py": "added\n", "same.py": "ok\n"},
            )
            self.assertEqual(detect_helper_drift(source, installed_dir=installed), ("new_mod.py", "old_mod.py", "unit_validator.py"))
            hint = format_helper_drift_hint(source, installed_dir=installed)
            assert hint is not None
            for expected in (str(installed), "infra/deploy/forecast_deploy", "new_mod.py, old_mod.py, unit_validator.py", "sudo bash infra/deploy/setup.sh"):
                self.assertIn(expected, hint)

    def test_truncates_file_list_when_more_than_five_files_differ(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            installed, source = _pair(Path(tmp), {f"m{i}.py": "a\n" for i in range(7)}, {f"m{i}.py": "b\n" for i in range(7)})
            hint = format_helper_drift_hint(source, installed_dir=installed)
            assert hint is not None
            self.assertIn("m0.py, m1.py, m2.py, m3.py, m4.py, ... (+2 more)", hint)

    def test_missing_symlinked_root_or_same_dir_returns_no_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            installed = root / "installed"
            _write_files(installed, {"cli.py": "ok\n"})
            empty_checkout = root / "old_checkout"
            empty_checkout.mkdir()
            self.assertEqual(detect_helper_drift(empty_checkout, installed_dir=installed), ())
            self.assertEqual(detect_helper_drift(empty_checkout, installed_dir=root / "nonexistent"), ())

            same_checkout = root / "same_checkout"
            same_pkg = same_checkout / "infra/deploy/forecast_deploy"
            _write_files(same_pkg, {"cli.py": "ok\n"})
            self.assertEqual(detect_helper_drift(same_checkout, installed_dir=same_pkg), ())

            link_checkout = root / "link_checkout"
            (link_checkout / "infra/deploy").mkdir(parents=True)
            (link_checkout / "infra/deploy/forecast_deploy").symlink_to(installed)
            self.assertEqual(detect_helper_drift(link_checkout, installed_dir=installed), ())
            # Default installed_dir resolves to the live forecast_deploy package itself.
            self.assertEqual(detect_helper_drift(Path(__file__).resolve().parents[3]), ())

    def test_symlinks_inside_tree_flag_drift_without_dereferencing_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            installed, source = _pair(root, {"cli.py": "ok\n"}, {"cli.py": "ok\n"})
            checkout_pkg = source / "infra/deploy/forecast_deploy"
            outside_dir = root / "outside"
            _write_files(outside_dir, {"secret.py": "do not read\n"})
            (checkout_pkg / "escape.py").symlink_to(root / "does-not-exist-file")
            (checkout_pkg / "escape_dir").symlink_to(outside_dir)
            self.assertEqual(detect_helper_drift(source, installed_dir=installed), ("escape.py", "escape_dir"))

    def test_unreadable_file_fails_open_as_no_drift(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("root ignores chmod 0o000")
        with tempfile.TemporaryDirectory() as tmp:
            installed, source = _pair(Path(tmp), {"cli.py": "ok\n"}, {"cli.py": "ok\n"})
            locked = source / "infra/deploy/forecast_deploy/cli.py"
            os.chmod(locked, 0o000)
            try:
                self.assertEqual(detect_helper_drift(source, installed_dir=installed), ())
                self.assertIsNone(format_helper_drift_hint(source, installed_dir=installed))
            finally:
                os.chmod(locked, 0o644)


if __name__ == "__main__":
    unittest.main()
