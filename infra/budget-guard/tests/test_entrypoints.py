"""Smoke tests for the deploy-only files, which import GCP libraries CI doesn't install.

main.py and gcp_actions.py are the external boundary (Cloud Functions runtime
and GCP APIs), checked for real by the README self-test after deploy. Here we
only make sure they compile and that requirements.txt pins what they import.
"""

import os
import py_compile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name):
    with open(os.path.join(ROOT, name)) as f:
        return f.read()


class EntrypointTest(unittest.TestCase):
    def test_main_compiles(self):
        py_compile.compile(os.path.join(ROOT, "main.py"), doraise=True)

    def test_gcp_actions_compiles(self):
        py_compile.compile(os.path.join(ROOT, "gcp_actions.py"), doraise=True)

    def test_main_exposes_entry_point_named_in_readme(self):
        self.assertIn("def budget_guard(", read("main.py"))
        self.assertIn("--entry-point=budget_guard", read("README.md"))

    def test_requirements_cover_runtime_imports(self):
        requirements = read("requirements.txt")
        for package in ("functions-framework", "google-cloud-compute", "google-cloud-billing"):
            self.assertIn(package, requirements)


if __name__ == "__main__":
    unittest.main()
