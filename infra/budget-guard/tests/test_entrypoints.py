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
        compiled = py_compile.compile(os.path.join(ROOT, "main.py"), doraise=True)
        self.assertTrue(compiled and os.path.isfile(compiled))

    def test_gcp_actions_compiles(self):
        compiled = py_compile.compile(os.path.join(ROOT, "gcp_actions.py"), doraise=True)
        self.assertTrue(compiled and os.path.isfile(compiled))

    def test_main_exposes_entry_point_named_in_readme(self):
        self.assertIn("def budget_guard(", read("main.py"))
        self.assertIn("--entry-point=budget_guard", read("README.md"))

    def test_requirements_cover_runtime_imports(self):
        requirements = read("requirements.txt")
        for package in ("functions-framework", "google-cloud-compute", "google-cloud-billing"):
            self.assertIn(package, requirements)

    def test_gcp_actions_imports_without_gcp_libraries(self):
        # Lazy imports keep cold starts for ignored/NONE alerts well below the memory cap.
        import gcp_actions

        self.assertTrue(hasattr(gcp_actions, "GcpActions"))

    def test_deploy_memory_is_512mi(self):
        self.assertIn("--memory=512Mi", read("README.md"))


if __name__ == "__main__":
    unittest.main()
