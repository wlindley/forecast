from __future__ import annotations

import ast
import json
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import PurePosixPath

MAX_TEST_ADAPTATION_LINES = 15

_RED_LINE_PREFIXES: tuple[str, ...] = (
    ".github/workflows",
    "infra/deploy",
    "infra/agents-vm",
    "infra/budget-guard",
    "infra/webhook-dispatch",
)
_RED_LINE_EXACT: frozenset[str] = frozenset({
    "AGENTS.md",
    "quality/contract/layers.json",
})
_ALLOWLIST_PATH = "quality/contract/allowlist.json"
_PY_SKIP_NAMES: frozenset[str] = frozenset({
    "skip",
    "skipIf",
    "skipUnless",
    "skipTest",
    "expectedFailure",
})
_TS_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_TS_LINE_COMMENT_RE = re.compile(r"//[^\r\n]*")
_TS_TEST_CASE_RE = re.compile(r"""(?<![\w.])(?:it|test)\s*\(\s*(["'`])((?:\\.|(?!\1).)+)\1""")
_TS_SKIP_RE = re.compile(r"(?<![\w.])(?:(?:it|test|describe)\.(?:skip|skipIf|todo)|x(?:it|test|describe))\s*\(")
_TS_EXPECT_RE = re.compile(r"\bexpect\s*\(")
_TS_TAUTOLOGY_RE = re.compile(r"\bexpect\s*\(\s*(?:true|1)\s*\)\s*\.toBe\s*\(\s*(?:true|1)\s*\)")


@dataclass(frozen=True)
class _TestMetrics:
    test_names: frozenset[str]
    skip_count: int
    assertion_count: int
    tautology_count: int


def normalize_repo_path(path: str) -> str:
    norm = path.replace("\\", "/").lstrip("/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def is_red_line_path(path: str) -> bool:
    norm = normalize_repo_path(path)
    if norm in _RED_LINE_EXACT:
        return True
    return any(norm == prefix or norm.startswith(prefix + "/") for prefix in _RED_LINE_PREFIXES)


def is_allowlist_path(path: str) -> bool:
    return normalize_repo_path(path) == _ALLOWLIST_PATH


def allowlist_has_additions(theirs_text: str, resolved_text: str) -> bool:
    try:
        theirs_obj = json.loads(theirs_text)
        resolved_obj = json.loads(resolved_text)
    except ValueError:
        return True
    if not isinstance(theirs_obj, dict) or not isinstance(resolved_obj, dict):
        return True
    t_entries = theirs_obj.get("entries")
    r_entries = resolved_obj.get("entries")
    if not isinstance(t_entries, list) or not isinstance(r_entries, list):
        return True
    t_counts = Counter(json.dumps(e, sort_keys=True, separators=(",", ":")) for e in t_entries)
    r_counts = Counter(json.dumps(e, sort_keys=True, separators=(",", ":")) for e in r_entries)
    return bool(r_counts - t_counts)


def is_test_only_path(path: str) -> bool:
    norm = normalize_repo_path(path)
    if is_red_line_path(norm) or is_allowlist_path(norm):
        return False
    if norm.endswith(".py") and "tests" in PurePosixPath(norm).parts:
        return True
    return norm.endswith((".test.ts", ".test.tsx"))


def _attr_leaf(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _attr_leaf(node.func)
    return None


def _is_tautology_assert_call(call: ast.Call, name: str) -> bool:
    if name == "assertTrue" and len(call.args) >= 1 and isinstance(call.args[0], ast.Constant):
        return bool(call.args[0].value)
    if name == "assertFalse" and len(call.args) >= 1 and isinstance(call.args[0], ast.Constant):
        return not bool(call.args[0].value)
    if name == "assertEqual" and len(call.args) >= 2:
        a, b = call.args[0], call.args[1]
        if isinstance(a, ast.Constant) and isinstance(b, ast.Constant):
            return type(a.value) is type(b.value) and a.value == b.value
    return False


def _collect_py_test_names(tree: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test_"):
            names.add(stmt.name)
        elif isinstance(stmt, ast.ClassDef):
            for child in stmt.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name.startswith("test_"):
                    names.add(f"{stmt.name}.{child.name}")
    return frozenset(names)


def _analyze_python_test(text: str) -> _TestMetrics | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    skips = 0
    assertions = 0
    tautologies = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            skips += sum(
                1 for dec in node.decorator_list
                if not isinstance(dec, ast.Call) and _attr_leaf(dec) in _PY_SKIP_NAMES
            )
        elif isinstance(node, ast.Assert):
            if isinstance(node.test, ast.Constant) and bool(node.test.value):
                tautologies += 1
            else:
                assertions += 1
        elif isinstance(node, ast.Call):
            leaf = _attr_leaf(node.func)
            if leaf in _PY_SKIP_NAMES:
                skips += 1
            elif leaf is not None and (leaf.startswith("assert") and leaf != "assert"):
                if _is_tautology_assert_call(node, leaf):
                    tautologies += 1
                else:
                    assertions += 1
    return _TestMetrics(_collect_py_test_names(tree), skips, assertions, tautologies)


def _analyze_ts_test(text: str) -> _TestMetrics:
    cleaned = _TS_LINE_COMMENT_RE.sub("", _TS_BLOCK_COMMENT_RE.sub("", text))
    names = frozenset(match.group(2) for match in _TS_TEST_CASE_RE.finditer(cleaned))
    skips = len(_TS_SKIP_RE.findall(cleaned))
    tautologies = len(_TS_TAUTOLOGY_RE.findall(cleaned))
    assertions = max(0, len(_TS_EXPECT_RE.findall(cleaned)) - tautologies)
    return _TestMetrics(names, skips, assertions, tautologies)


def _analyze_test(path: str, text: str) -> _TestMetrics | None:
    norm = normalize_repo_path(path)
    if norm.endswith(".py"):
        return _analyze_python_test(text)
    if norm.endswith((".test.ts", ".test.tsx")):
        return _analyze_ts_test(text)
    return None


def _non_blank_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def _count_2way_changed_lines(before_text: str, after_text: str) -> int:
    b_lines = _non_blank_lines(before_text)
    a_lines = _non_blank_lines(after_text)
    changed = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, b_lines, a_lines, autojunk=False).get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed


def _count_3way_bag_diff_lines(base_text: str, ours_text: str, theirs_text: str, resolved_text: str) -> int:
    cb = Counter(_non_blank_lines(base_text))
    co = Counter(_non_blank_lines(ours_text))
    ct = Counter(_non_blank_lines(theirs_text))
    cr = Counter(_non_blank_lines(resolved_text))
    missing = 0
    extra = 0
    for line in set(cb) | set(co) | set(ct) | set(cr):
        hi = max(0, co[line] + ct[line] - cb[line])
        lo = max(co[line], ct[line]) if (co[line] > cb[line] and ct[line] > cb[line]) else hi
        if cr[line] < lo:
            missing += lo - cr[line]
        elif cr[line] > hi:
            extra += cr[line] - hi
    return max(missing, extra)


def count_clean_test_adaptation_lines(path: str, before_text: str, after_text: str) -> int | None:
    if not is_test_only_path(path):
        return None
    before = _analyze_test(path, before_text)
    after = _analyze_test(path, after_text)
    if before is None or after is None:
        return None
    if not (before.test_names <= after.test_names):
        return None
    if after.skip_count > before.skip_count or after.tautology_count > before.tautology_count:
        return None
    if after.assertion_count < before.assertion_count:
        return None
    changed = _count_2way_changed_lines(before_text, after_text)
    return changed if changed <= MAX_TEST_ADAPTATION_LINES else None


def count_conflicted_test_adaptation_lines(
    path: str,
    base_text: str,
    ours_text: str,
    theirs_text: str,
    resolved_text: str,
) -> int | None:
    if not is_test_only_path(path):
        return None
    base = _analyze_test(path, base_text)
    ours = _analyze_test(path, ours_text)
    theirs = _analyze_test(path, theirs_text)
    resolved = _analyze_test(path, resolved_text)
    if base is None or ours is None or theirs is None or resolved is None:
        return None
    deleted = (base.test_names - ours.test_names) | (base.test_names - theirs.test_names)
    expected_tests = (ours.test_names | theirs.test_names) - deleted
    if not (expected_tests <= resolved.test_names):
        return None
    max_skips = max(0, ours.skip_count + theirs.skip_count - base.skip_count)
    max_taut = max(0, ours.tautology_count + theirs.tautology_count - base.tautology_count)
    min_asserts = max(0, ours.assertion_count + theirs.assertion_count - base.assertion_count)
    if resolved.skip_count > max_skips or resolved.tautology_count > max_taut or resolved.assertion_count < min_asserts:
        return None
    changed = _count_3way_bag_diff_lines(base_text, ours_text, theirs_text, resolved_text)
    return changed if changed <= MAX_TEST_ADAPTATION_LINES else None
