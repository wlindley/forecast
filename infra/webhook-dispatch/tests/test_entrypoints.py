from __future__ import annotations

import os
import py_compile
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name: str) -> str:
    with open(os.path.join(ROOT, name)) as f:
        return f.read()


class EntrypointTest(unittest.TestCase):
    def test_main_compiles(self):
        compiled = py_compile.compile(os.path.join(ROOT, "main.py"), doraise=True)
        self.assertTrue(compiled and os.path.isfile(compiled))

    def test_main_exposes_entry_point(self):
        self.assertIn("def webhook_dispatch(", read("main.py"))

    def test_requirements_cover_runtime_imports(self):
        requirements = read("requirements.txt")
        for package in ("functions-framework", "cryptography"):
            with self.subTest(package=package):
                self.assertIn(package, requirements)

    def test_github_dispatch_imports_without_cryptography(self):
        code = ("import sys; sys.modules['cryptography'] = None; "
                "import github_dispatch; assert hasattr(github_dispatch, 'GitHubDispatcher')")
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
