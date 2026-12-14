from __future__ import annotations

import unittest

from issue_agent.conflict_rules import (
    is_trivial_bracket_token_merge,
    is_trivial_single_line_merge,
    is_valid_shared_line_insert,
)
from issue_agent.conflict_structured import (
    is_trivial_json_merge,
    is_trivial_markdown_hunk,
    is_trivial_python_import_hunk,
)


class SharedLineInsertRulesTest(unittest.TestCase):
    def test_deduplicates_identical_shared_lines_and_collapses_blanks(self) -> None:
        ours = ("from numpy.typing import NDArray\n", "from a import Alpha\n")
        theirs = ("from numpy.typing import NDArray\n", "from b import Beta\n")
        self.assertTrue(
            is_valid_shared_line_insert(
                ours,
                theirs,
                ("from numpy.typing import NDArray\n", "from a import Alpha\n", "from b import Beta\n"),
            )
        )
        self.assertTrue(
            is_valid_shared_line_insert(
                ours,
                theirs,
                (
                    "from numpy.typing import NDArray\n",
                    "from a import Alpha\n",
                    "from numpy.typing import NDArray\n",
                    "from b import Beta\n",
                ),
            )
        )
        self.assertFalse(
            is_valid_shared_line_insert(
                ours,
                theirs,
                (
                    "from numpy.typing import NDArray\n",
                    "from a import Alpha\n",
                    "from a import Alpha\n",
                    "from b import Beta\n",
                ),
            )
        )
        ts_ours = ("\n", 'export * from "./opsHarnessTypes";\n')
        ts_theirs = ("\n", 'export * from "./pipelineHealthTypes";\n')
        self.assertTrue(
            is_valid_shared_line_insert(
                ts_ours,
                ts_theirs,
                ("\n", 'export * from "./opsHarnessTypes";\n', 'export * from "./pipelineHealthTypes";\n'),
            )
        )

    def test_rejects_scrambling_multiline_functions_and_imperative_reordering(self) -> None:
        ours = ("def f() -> int:\n", "    return 1\n")
        theirs = ("def g() -> int:\n", "    return 2\n")
        self.assertTrue(is_valid_shared_line_insert(ours, theirs, ours + ("\n", "\n") + theirs))
        self.assertTrue(is_valid_shared_line_insert(ours, theirs, theirs + ("\n", "\n") + ours))
        self.assertFalse(
            is_valid_shared_line_insert(
                ours,
                theirs,
                ("def f() -> int:\n", "    return 2\n", "def g() -> int:\n", "    return 1\n"),
            )
        )
        self.assertFalse(
            is_valid_shared_line_insert(
                ours,
                theirs,
                ("def f() -> int:\n", "def g() -> int:\n", "    return 1\n", "    return 2\n"),
            )
        )
        imp_ours = ("x = 2\n", "x = 1\n")
        imp_theirs = ("y = 3\n",)
        self.assertFalse(is_valid_shared_line_insert(imp_ours, imp_theirs, ("x = 1\n", "x = 2\n", "y = 3\n")))

    def test_allows_sorted_single_line_declarations(self) -> None:
        ours = ("import d\n", "import b\n")
        theirs = ("import c\n", "import a\n")
        self.assertTrue(
            is_valid_shared_line_insert(ours, theirs, ("import a\n", "import b\n", "import c\n", "import d\n"))
        )


class BracketInteriorTokenMergeTest(unittest.TestCase):
    def test_multiline_wrapping_and_trailing_comma_normalization(self) -> None:
        base = ('ITEMS = ("a", "b")\n',)
        ours = ('ITEMS = ("a", "b", "c")\n',)
        theirs = ("ITEMS = (\n", '    "a",\n', '    "b",\n', '    "d",\n', ")\n")
        resolved = ("ITEMS = (\n", '    "a",\n', '    "b",\n', '    "c",\n', '    "d",\n', ")\n")
        self.assertTrue(is_trivial_bracket_token_merge(base, ours, theirs, resolved, "app.py"))

        base_one = ('ITEMS = ("a",)\n',)
        ours_one = ('ITEMS = ("a", "c")\n',)
        theirs_one = ('ITEMS = ("a", "b")\n',)
        res_one = ("ITEMS = (\n", '    "a",\n', '    "b",\n', '    "c",\n', ")\n")
        self.assertTrue(is_trivial_bracket_token_merge(base_one, ours_one, theirs_one, res_one, "app.py"))
        self.assertFalse(
            is_trivial_bracket_token_merge(('X = ("a",)\n',), ('X = ("a",)\n',), ('X = ("a",)\n',), ('X = ("a")\n',), "app.py")
        )

    def test_rejects_outside_indentation_change_conflicts_unbalanced_and_triple_quotes(self) -> None:
        self.assertFalse(
            is_trivial_bracket_token_merge(
                ("    foo(1)\n",), ("    foo(1, a=1)\n",), ("    foo(1, b=2)\n",), ("foo(1, a=1, b=2)\n",), "app.py"
            )
        )
        self.assertFalse(
            is_trivial_bracket_token_merge(
                ("foo(timeout=30)\n",), ("foo(timeout=60)\n",), ("foo(timeout=120)\n",), ("foo(timeout=60)\n",), "app.py"
            )
        )
        self.assertFalse(
            is_trivial_bracket_token_merge(
                ("foo(1\n",), ("foo(1, 2\n",), ("foo(1, 3\n",), ("foo(1, 2, 3\n",), "app.py"
            )
        )
        self.assertFalse(
            is_trivial_bracket_token_merge(
                ('S = """(a)"""\n',), ('S = """(a, b)"""\n',), ('S = """(a, c)"""\n',), ('S = """(a, b, c)"""\n',), "app.py"
            )
        )
        self.assertFalse(
            is_trivial_single_line_merge(
                "x = foo(1)  # keep\n",
                "x = foo(1, a=2)  # keep\n",
                "x = foo(1, b=3)  # keep\n",
                "x = foo(1, a=2, b=3)\n",
                "app.py",
            )
        )


class PythonImportAndJsonAndMarkdownRulesTest(unittest.TestCase):
    def test_ast_python_import_merges_single_and_multiline_and_rejects_unsafe(self) -> None:
        base = ("from forecast_data.models import A\n",)
        ours = ("from forecast_data.models import A, B\n",)
        theirs = ("from forecast_data.models import (\n", "    A,\n", "    C,\n", ")\n")
        resolved = ("from forecast_data.models import (\n", "    A,\n", "    B,\n", "    C,\n", ")\n")
        self.assertTrue(is_trivial_python_import_hunk(base, ours, theirs, resolved))
        self.assertFalse(
            is_trivial_python_import_hunk(base, ours, theirs, ("from forecast_data.models import A, B\n",))
        )
        self.assertFalse(
            is_trivial_python_import_hunk(
                ("import pkg as p\n",),
                ("import pkg as p1\n",),
                ("import pkg as p2\n",),
                ("import pkg as p1\n",),
            )
        )
        self.assertFalse(
            is_trivial_python_import_hunk(
                (),
                ("from a import X\n",),
                ("from b import X\n",),
                ("from a import X\n", "from b import X\n"),
            )
        )
        self.assertFalse(
            is_trivial_python_import_hunk(
                (), ("import a\n",), ("import b\n",), ("import a\n", "import b\n", "x = 1\n")
            )
        )

    def test_json_structural_merge_accepts_disjoint_and_rejects_conflicts(self) -> None:
        base = '{"schemaVersion": 1, "entries": [{"id": "a"}, {"id": "b"}, {"id": "c"}], "meta": {"x": 1}}'
        ours = '{"schemaVersion": 1, "entries": [{"id": "a"}, {"id": "c"}], "meta": {"x": 1, "o": true}}'
        theirs = '{"schemaVersion": 1, "entries": [{"id": "a"}, {"id": "b"}], "meta": {"x": 1, "t": 2}}'
        resolved = '{"schemaVersion": 1, "entries": [{"id": "a"}], "meta": {"o": true, "t": 2, "x": 1}}'
        self.assertTrue(is_trivial_json_merge(base, ours, theirs, resolved))
        self.assertFalse(is_trivial_json_merge('{"a": 1}', '{"a": true}', '{"a": 2}', '{"a": true}'))
        self.assertFalse(is_trivial_json_merge('{"a": 1}', '{}', '{"a": 2}', '{}'))
        self.assertFalse(is_trivial_json_merge('{"a": 1}', '{"a": 1}', '{"a": 1}', '{"a": 1, "invented": 2}'))
        self.assertFalse(is_trivial_json_merge("{bad", "{}", "{}", "{}"))

    def test_markdown_word_reflow_preserves_words_and_rejects_code_or_tables(self) -> None:
        base = ("The shepherd merges approved PRs.\n",)
        ours = ("The shepherd safely merges\napproved PRs.\n",)
        theirs = ("The shepherd merges approved PRs\nautomatically.\n",)
        resolved = ("The shepherd safely merges approved PRs automatically.\n",)
        self.assertTrue(is_trivial_markdown_hunk(base, ours, theirs, resolved))
        self.assertFalse(is_trivial_markdown_hunk(base, ours, theirs, ("The shepherd safely merges PRs.\n",)))
        self.assertFalse(
            is_trivial_markdown_hunk(("```python\n", "x = 1\n", "```\n"), ("```python\n", "x = 1\n", "```\n"), ("```python\n", "x = 1\n", "```\n"), ("```python\n", "x = 1\n", "```\n"))
        )
        self.assertFalse(
            is_trivial_markdown_hunk(("| a | b |\n",), ("| a | b |\n",), ("| a | b |\n",), ("| a | b |\n",))
        )


if __name__ == "__main__":
    unittest.main()
