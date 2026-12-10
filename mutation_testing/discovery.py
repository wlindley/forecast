"""Target module discovery, test-suite mapping, and content hashing.

User docs:
    Call `discover_mutation_targets(repo_dir, contract)` to discover eligible
    production Python modules across repo packages, map each module to its
    owning package test suite, and compute deterministic SHA-256 digests for
    both the module and its test suite.

Maintainer docs:
    Depends on `quality` and `status_page` public facades plus
    `mutation_testing.models`. Longest-prefix suite matching handles nested
    packages such as `tools/issue_agent/` (`PYTHONPATH=.:tools`) cleanly.
"""
from __future__ import annotations

import hashlib
import os
from collections.abc import Collection, Sequence
from pathlib import Path

from quality import LayerContract, discover_repo
from status_page import count_production_sloc

from mutation_testing.models import DEFAULT_TARGET_PACKAGES, DiscoveredTarget

_IGNORED_DIRS: frozenset[str] = frozenset({"__pycache__", "node_modules", "venv", "env", "build", "dist"})
_EXCLUDED_BASENAMES: frozenset[str] = frozenset({"__init__.py", "__main__.py"})


def hash_file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_test_suite_sha256(suite_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all `*.py` files in `suite_dir`."""
    root = suite_dir.resolve()
    digest = hashlib.sha256()
    py_files = sorted(
        p for p in root.rglob("*.py")
        if p.is_file() and "__pycache__" not in p.parts
    )
    for file_path in py_files:
        rel = file_path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _discover_suite_dirs(repo_root: Path) -> tuple[str, ...]:
    suites: list[str] = []
    for current, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in _IGNORED_DIRS)
        cur = Path(current)
        if cur.name != "tests":
            continue
        dirnames[:] = []
        if any(name.startswith("test_") and name.endswith(".py") for name in filenames):
            suites.append(cur.relative_to(repo_root).as_posix())
    return tuple(sorted(suites))


def _pythonpath_for_suite(repo_root: Path, suite_dir: str) -> tuple[str, ...]:
    target = (repo_root / suite_dir).resolve()
    if not (target / "__init__.py").is_file():
        return (".",)
    cursor = target.parent
    while cursor != repo_root and (cursor / "__init__.py").is_file():
        cursor = cursor.parent
    rel = cursor.relative_to(repo_root).as_posix()
    return (".", rel) if rel != "." else (".",)


def _match_test_suite(rel_path: str, suite_dirs: Sequence[str]) -> str | None:
    best_suite: str | None = None
    best_len = -1
    for suite_dir in suite_dirs:
        if not suite_dir.endswith("/tests"):
            continue
        owner_prefix = suite_dir[: -len("/tests")]
        if rel_path.startswith(owner_prefix + "/") and len(owner_prefix) > best_len:
            best_suite = suite_dir
            best_len = len(owner_prefix)
    return best_suite


def _resolve_suite_meta(
    root: Path, suite_dir: str, hashes: dict[str, str], paths: dict[str, tuple[str, ...]]
) -> tuple[str, tuple[str, ...]]:
    if suite_dir not in hashes:
        hashes[suite_dir] = hash_test_suite_sha256(root / suite_dir)
        paths[suite_dir] = _pythonpath_for_suite(root, suite_dir)
    return hashes[suite_dir], paths[suite_dir]


def discover_mutation_targets(
    repo_dir: Path,
    contract: LayerContract,
    *,
    target_packages: Collection[str] = DEFAULT_TARGET_PACKAGES,
) -> tuple[DiscoveredTarget, ...]:
    """Discover testable production modules with suite mappings and SHA-256 hashes."""
    root, allowed = repo_dir.resolve(), frozenset(target_packages)
    discovered = discover_repo(root, contract)
    suite_dirs = _discover_suite_dirs(root)
    suite_hashes: dict[str, str] = {}
    suite_paths: dict[str, tuple[str, ...]] = {}
    targets: list[DiscoveredTarget] = []
    for item in discovered.production_files:
        if item.package not in allowed or item.abs_path.name in _EXCLUDED_BASENAMES:
            continue
        sloc = count_production_sloc(item.abs_path)
        suite_dir = _match_test_suite(item.rel_path, suite_dirs) if sloc > 0 else None
        if suite_dir is None:
            continue
        suite_sha, pypath = _resolve_suite_meta(root, suite_dir, suite_hashes, suite_paths)
        targets.append(DiscoveredTarget(
            item.rel_path, item.package, sloc, suite_dir, pypath, hash_file_sha256(item.abs_path), suite_sha,
        ))
    return tuple(sorted(targets, key=lambda t: t.path))
