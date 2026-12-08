"""Repository Python file discovery and canonical module-name resolution.

User docs:
    Call `discover_repo(repo_root, contract)` to enumerate all production and
    test Python files belonging to packages declared in `layers.json`.

Maintainer docs:
    Depends on `quality.contract` (stdlib-only). Walks `__init__.py` ancestor
    chains to derive importable dotted module names for packages and uses
    path-scoped names plus `local_dir` so flat-script directories (e.g.
    `infra/budget-guard` vs `infra/webhook-dispatch`) never collide.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from quality.contract import LayerContract, PackageSpec

IGNORED_DIRS: frozenset[str] = frozenset(
    {"__pycache__", "node_modules", "venv", "env", "build", "dist"}
)


@dataclass(frozen=True)
class DiscoveredFile:
    """One discovered Python source file with resolved package/module identity."""

    abs_path: Path
    rel_path: str
    package: str
    module_name: str
    is_package: bool
    is_test: bool
    local_dir: str


@dataclass(frozen=True)
class DiscoveredRepo:
    """Partitioned production and test Python files discovered for a repo."""

    production_files: tuple[DiscoveredFile, ...]
    test_files: tuple[DiscoveredFile, ...]


def _should_skip_dir(name: str) -> bool:
    return name.startswith(".") or name in IGNORED_DIRS


def resolve_module_name(repo_root: Path, file_path: Path) -> tuple[str, bool]:
    """Derive canonical dotted module name and `is_package` flag for `file_path`."""
    root = repo_root.resolve()
    target = file_path.resolve()
    is_pkg = target.name == "__init__.py"
    parent = target.parent
    if (parent / "__init__.py").is_file():
        chain: list[str] = []
        cursor = parent
        while cursor != root and (cursor / "__init__.py").is_file():
            chain.append(cursor.name)
            cursor = cursor.parent
        chain.reverse()
        if not is_pkg:
            chain.append(target.stem)
        return ".".join(chain), is_pkg
    rel_parts = list(target.relative_to(root).with_suffix("").parts)
    return ".".join(rel_parts), False


def _scan_package(repo_root: Path, pkg: PackageSpec) -> list[DiscoveredFile]:
    pkg_dir = (repo_root / pkg.root).resolve()
    if not pkg_dir.is_dir():
        return []
    found: list[DiscoveredFile] = []
    for current, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if not _should_skip_dir(d))
        cur_path = Path(current)
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            abs_path = cur_path / fname
            rel_path = abs_path.relative_to(repo_root).as_posix()
            mod_name, is_pkg = resolve_module_name(repo_root, abs_path)
            is_test = "tests" in Path(rel_path).parts
            local_dir = Path(rel_path).parent.as_posix()
            found.append(DiscoveredFile(abs_path, rel_path, pkg.name, mod_name, is_pkg, is_test, local_dir))
    return found


def discover_repo(repo_root: Path, contract: LayerContract) -> DiscoveredRepo:
    """Discover all production and test Python files across contracted packages."""
    root = repo_root.resolve()
    prod: list[DiscoveredFile] = []
    tests: list[DiscoveredFile] = []
    seen: set[str] = set()
    for pkg in sorted(contract.packages, key=lambda p: p.root):
        for item in _scan_package(root, pkg):
            if item.rel_path in seen:
                continue
            seen.add(item.rel_path)
            (tests if item.is_test else prod).append(item)
    prod.sort(key=lambda f: f.rel_path)
    tests.sort(key=lambda f: f.rel_path)
    return DiscoveredRepo(tuple(prod), tuple(tests))
