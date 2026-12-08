"""Boundary tests for `quality.analyzers.fn_depth` SLOC tail and depth pincers.

User docs:
    Run with `python3 -m unittest discover -v -s quality/tests -t .`.

Maintainer docs:
    Exercises the 30/31 SLOC boundary, docstring/comment/decorator exclusion,
    top-10 capping, pass-through detection, and Ousterhout module depth ratio.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from quality.analyzers.fn_depth import analyze_functions_and_depth
from quality.contract import LayerContract, PackageSpec
from quality.discovery import discover_repo


def _write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_fn(name: str, body_lines: int) -> str:
    lines = [f"def {name}(x: int) -> int:", '    """Multiline', '    docstring.', '    """', "    # comment", ""]
    lines.extend(f"    x += {i}" for i in range(body_lines - 1))
    lines.append("    return x")
    return "\n".join(lines) + "\n"


class FnDepthAnalyzerTest(unittest.TestCase):
    def test_sloc_30_vs_31_boundary_and_top10_cap(self) -> None:
        contract = LayerContract((PackageSpec("pkg", "pkg", ("pkg",), (), ("pkg",)),))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "pkg" / "__init__.py", "")
            # 1 def line + 29 body lines = 30 SLOC (allowed); 1 + 30 = 31 SLOC (flagged).
            src = "@staticmethod\n" + _make_fn("ok_30", 29) + "\n"
            for i in range(12):
                src += _make_fn(f"big_{i:02d}", 30 + (i % 3)) + "\n"
            _write(root / "pkg" / "mod.py", src)
            report = analyze_functions_and_depth(discover_repo(root, contract))

        self.assertEqual(report.total_functions, 13)
        self.assertEqual(report.over_limit_count, 12)
        self.assertEqual(len(report.top_offenders), 10)
        self.assertEqual(report.top_offenders[0].sloc, 33)
        self.assertNotIn("ok_30", {v.symbol for v in report.violations})

    def test_pass_through_and_module_depth_ratio_pincers(self) -> None:
        contract = LayerContract((PackageSpec("pkg", "pkg", ("pkg",), (), ("pkg",)),))
        code = (
            "__all__ = ['public_fn', 'Box']\n"
            "def _helper(a: int, b: int) -> int:\n"
            "    return a + b\n"
            "def public_fn(a: int, b: int) -> int:\n"
            "    return _helper(a, b)\n"
            "def _not_passthrough(a: int) -> int:\n"
            "    return _helper(a, 1)\n"
            "class Box:\n"
            "    def __init__(self, x: int) -> None:\n"
            "        self.x = x\n"
            "    @property\n"
            "    def val(self) -> int:\n"
            "        return _helper(self.x, 0)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "pkg" / "__init__.py", "")
            _write(root / "pkg" / "mod.py", code)
            report = analyze_functions_and_depth(discover_repo(root, contract))

        self.assertEqual(report.pass_through_count, 1)
        self.assertEqual(len(report.module_depths), 1)
        metric = report.module_depths[0]
        self.assertEqual(metric.public_symbol_count, 2)
        self.assertGreater(metric.depth_ratio, 0.0)
        self.assertEqual(report.median_depth_ratio, metric.depth_ratio)


if __name__ == "__main__":
    unittest.main()
