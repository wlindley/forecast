from __future__ import annotations

import unittest

from issue_agent.conflict_test_guard import (
    allowlist_has_additions,
    count_clean_test_adaptation_lines,
    count_conflicted_test_adaptation_lines,
    is_allowlist_path,
    is_red_line_path,
    is_test_only_path,
)


class ConflictPolicyAndPathTest(unittest.TestCase):
    def test_red_line_and_test_only_path_classification(self) -> None:
        for path in (
            ".github/workflows/unit-tests.yml",
            "./.github/workflows/issue-agent.yml",
            "infra/deploy/setup.sh",
            "infra/deploy/tests/test_setup.py",
            "infra/agents-vm/run.sh",
            "infra/budget-guard/main.py",
            "infra/webhook-dispatch/main.py",
            "AGENTS.md",
            "quality/contract/layers.json",
        ):
            with self.subTest(red_line=path):
                self.assertTrue(is_red_line_path(path))
                self.assertFalse(is_test_only_path(path))

        self.assertTrue(is_allowlist_path("quality/contract/allowlist.json"))
        self.assertFalse(is_test_only_path("quality/contract/allowlist.json"))

        for path in (
            "forecasting/tests/test_registry.py",
            "forecasting/tests/fakes.py",
            "site/src/pages/pages.test.tsx",
            "site/src/data/types.test.ts",
        ):
            with self.subTest(test_path=path):
                self.assertTrue(is_test_only_path(path))
                self.assertFalse(is_red_line_path(path))

        for path in ("forecasting/registry.py", "README.md", "site/src/pages/registry.ts"):
            with self.subTest(prod_path=path):
                self.assertFalse(is_test_only_path(path))

    def test_allowlist_additions_guard(self) -> None:
        theirs = '{"schemaVersion": 1, "entries": [{"kind": "fn_sloc", "source": "a.py"}, {"kind": "fn_sloc", "source": "b.py"}]}'
        shrunk = '{"schemaVersion": 1, "entries": [{"kind": "fn_sloc", "source": "a.py"}]}'
        added = '{"schemaVersion": 1, "entries": [{"kind": "fn_sloc", "source": "a.py"}, {"kind": "fn_sloc", "source": "c.py"}]}'
        self.assertFalse(allowlist_has_additions(theirs, shrunk))
        self.assertFalse(allowlist_has_additions(theirs, theirs))
        self.assertTrue(allowlist_has_additions(theirs, added))
        self.assertTrue(allowlist_has_additions(theirs, "{bad"))


class MechanicalTestGuardTest(unittest.TestCase):
    def test_python_clean_and_conflicted_mechanical_adaptations_pass(self) -> None:
        before = (
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_save(self) -> None:\n"
            "        store.save(m, ArtifactProvenance('id', ref, 1, 3600, 0.999, 1))\n"
            "        self.assertEqual(store.load('id').name, 'm')\n"
        )
        after = before.replace("ArtifactProvenance('id', ref,", "ArtifactProvenance('id', (ref,),")
        self.assertEqual(count_clean_test_adaptation_lines("forecasting/tests/test_m.py", before, after), 1)

        base = (
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_a(self) -> None:\n"
            "        store.save(a, ArtifactProvenance('a', ref, 1, 3600, 0.999, 1))\n"
            "        self.assertEqual(1, len(store))\n"
        )
        ours = base + "        store.save(b, ArtifactProvenance('b', ref, 1, 3600, 0.999, 1))\n        self.assertEqual(2, len(store))\n"
        theirs = base.replace("ArtifactProvenance('a', ref,", "ArtifactProvenance('a', (ref,),")
        resolved = theirs + "        store.save(b, ArtifactProvenance('b', (ref,), 1, 3600, 0.999, 1))\n        self.assertEqual(2, len(store))\n"
        self.assertEqual(
            count_conflicted_test_adaptation_lines("forecasting/tests/test_registry.py", base, ours, theirs, resolved),
            1,
        )

    def test_python_guard_rejects_removed_test_added_skip_dropped_assert_tautology_and_oversized(self) -> None:
        base = (
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_one(self) -> None:\n"
            "        self.assertEqual(a, 1)\n"
            "    def test_two(self) -> None:\n"
            "        self.assertEqual(b, 2)\n"
        )
        removed = (
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_one(self) -> None:\n"
            "        self.assertEqual(a, 1)\n"
            "        self.assertEqual(b, 2)\n"
        )
        self.assertIsNone(count_clean_test_adaptation_lines("pkg/tests/test_x.py", base, removed))

        skipped = base.replace("    def test_one", "    @unittest.skip('flaky')\n    def test_one")
        self.assertIsNone(count_clean_test_adaptation_lines("pkg/tests/test_x.py", base, skipped))

        dropped_assert = base.replace("        self.assertEqual(b, 2)\n", "        pass\n")
        self.assertIsNone(count_clean_test_adaptation_lines("pkg/tests/test_x.py", base, dropped_assert))

        tautology = base.replace("        self.assertEqual(b, 2)\n", "        assert True\n")
        self.assertIsNone(count_clean_test_adaptation_lines("pkg/tests/test_x.py", base, tautology))

        tautology_eq = base.replace("        self.assertEqual(b, 2)\n", "        self.assertEqual(1, 1)\n")
        self.assertIsNone(count_clean_test_adaptation_lines("pkg/tests/test_x.py", base, tautology_eq))

        big = base + "".join(f"        x_{i} = {i}\n" for i in range(16))
        self.assertIsNone(count_clean_test_adaptation_lines("pkg/tests/test_x.py", base, big))
        self.assertIsNone(count_clean_test_adaptation_lines("pkg/tests/test_x.py", base, "def broken(:\n"))

    def test_typescript_guard_accepts_fixture_helper_and_rejects_skips_or_removed_cases(self) -> None:
        base = 'describe("pages", () => {\n  it("renders a", () => {\n    expect(a).toBe("ok");\n  });\n});\n'
        ours = (
            'describe("pages", () => {\n  it("renders a", () => {\n    expect(a).toBe("ok");\n  });\n'
            '  it("renders b", () => {\n    const e = { id: "b", status: "ok" };\n    expect(render(e)).toContain("b");\n  });\n});\n'
        )
        theirs = 'import { makeEntry } from "./f";\n' + base
        resolved = (
            'import { makeEntry } from "./f";\n'
            'describe("pages", () => {\n  it("renders a", () => {\n    expect(a).toBe("ok");\n  });\n'
            '  it("renders b", () => {\n    const e = makeEntry({ id: "b" });\n    expect(render(e)).toContain("b");\n  });\n});\n'
        )
        self.assertEqual(
            count_conflicted_test_adaptation_lines("site/src/pages/pages.test.tsx", base, ours, theirs, resolved),
            1,
        )
        skipped = resolved.replace('it("renders b"', 'it.skip("renders b"')
        self.assertIsNone(
            count_conflicted_test_adaptation_lines("site/src/pages/pages.test.tsx", base, ours, theirs, skipped)
        )
        commented_expect = resolved.replace('expect(render(e)).toContain("b");', '// expect(render(e)).toContain("b");')
        self.assertIsNone(
            count_conflicted_test_adaptation_lines("site/src/pages/pages.test.tsx", base, ours, theirs, commented_expect)
        )


if __name__ == "__main__":
    unittest.main()
