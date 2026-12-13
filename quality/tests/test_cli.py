from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from quality import QualityReport
from quality.cli import main


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _seed_repo(root: Path, *, allowlist: list[dict[str, str]], extra_code: str = "") -> None:
    layers = {
        "schemaVersion": 1,
        "packages": [
            {"name": "pkg", "root": "pkg", "importRoots": ["pkg"], "allowedDependencies": [], "publicEntrypoints": ["pkg"]},
        ],
    }
    _write(root / "quality" / "contract" / "layers.json", json.dumps(layers))
    _write(root / "quality" / "contract" / "allowlist.json", json.dumps({"schemaVersion": 1, "entries": allowlist}))
    _write(
        root / "pkg" / "__init__.py",
        '"""Pkg.\n\nUser docs:\n    ok\n\nMaintainer docs:\n    ok\n"""\n' + extra_code,
    )


class CliAndRunnerTest(unittest.TestCase):
    def test_check_and_report_json_succeed_on_clean_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_repo(root, allowlist=[])
            out, err = io.StringIO(), io.StringIO()
            rc_check = main(["check", "--repo-root", str(root)], stream=out, err_stream=err)
            self.assertEqual(rc_check, 0, err.getvalue())
            self.assertIn("PASS", out.getvalue())

            jout = io.StringIO()
            rc_rep = main(["report", "--json", "--repo-root", str(root)], stream=jout, err_stream=err)
            self.assertEqual(rc_rep, 0)
            parsed = QualityReport.from_dict(json.loads(jout.getvalue()))
            self.assertTrue(parsed.passed)

    def test_check_fails_on_new_violation_and_stale_allowlist_and_bad_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_repo(root, allowlist=[{"key": "deep_import:pkg/x.py:other.y", "reason": "stale"}])
            long_body = "\n".join(f"    x += {i}" for i in range(31))
            _write(root / "pkg" / "long_fn.py", f"def too_long(x: int) -> int:\n{long_body}\n    return x\n")
            out, err = io.StringIO(), io.StringIO()
            rc = main(["check", "--repo-root", str(root)], stream=out, err_stream=err)
            self.assertEqual(rc, 1)
            self.assertIn("NEW [function_too_long]", out.getvalue())
            self.assertIn("STALE allowlist entry", out.getvalue())

            rc_rep = main(["report", "--repo-root", str(root)], stream=io.StringIO(), err_stream=err)
            self.assertEqual(rc_rep, 0)

            rc_err = main(["check", "--repo-root", str(root / "nonexistent")], stream=io.StringIO(), err_stream=err)
            self.assertEqual(rc_err, 2)
            self.assertIn("Error:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
