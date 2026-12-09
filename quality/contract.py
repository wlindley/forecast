"""Layer-boundary and ratchet-allowlist contract models and JSON loaders.

User docs:
    Load `quality/contract/layers.json` and `quality/contract/allowlist.json`
    through `load_layer_contract()` and `load_allowlist()`. Invalid contracts
    (cycles, unknown packages, duplicate allowlist keys) fail fast on load.

Maintainer docs:
    Depends only on `quality.schema` (stdlib-only). Package-level acyclicity is
    enforced in `LayerContract.__post_init__` so malformed layer files cannot
    reach the analyzers.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quality.schema import SCHEMA_VERSION, ViolationKind

_VALID_KINDS: frozenset[str] = frozenset(k.value for k in ViolationKind)


def _str_tuple(raw: Any, field: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"{field} must be a list of non-empty strings")
    result = tuple(raw)
    if not allow_empty and not result:
        raise ValueError(f"{field} must not be empty")
    return result


def _visit_package(name: str, packages: Mapping[str, PackageSpec], state: dict[str, int]) -> None:
    state[name] = 1
    for dep in packages[name].allowed_dependencies:
        dep_state = state.get(dep, 0)
        if dep_state == 1:
            raise ValueError(f"Package dependency cycle involving {name!r} -> {dep!r}")
        if dep_state == 0:
            _visit_package(dep, packages, state)
    state[name] = 2


def _check_acyclic(packages: Mapping[str, PackageSpec]) -> None:
    state: dict[str, int] = {}
    for pkg_name in sorted(packages):
        if state.get(pkg_name, 0) == 0:
            _visit_package(pkg_name, packages, state)


@dataclass(frozen=True)
class PackageSpec:
    """Architectural boundary definition for one top-level repository package."""

    name: str
    root: str
    import_roots: tuple[str, ...]
    allowed_dependencies: tuple[str, ...]
    public_entrypoints: tuple[str, ...]
    entrypoints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.root.strip():
            raise ValueError("PackageSpec name and root must be non-empty")
        if not self.import_roots:
            raise ValueError(f"Package {self.name!r} must declare at least one import_root")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PackageSpec:
        return cls(
            name=str(data["name"]),
            root=str(data["root"]).strip("/"),
            import_roots=_str_tuple(data["importRoots"], "importRoots", allow_empty=False),
            allowed_dependencies=_str_tuple(data.get("allowedDependencies", []), "allowedDependencies"),
            public_entrypoints=_str_tuple(data.get("publicEntrypoints", []), "publicEntrypoints"),
            entrypoints=_str_tuple(data.get("entrypoints", []), "entrypoints"),
        )


@dataclass(frozen=True)
class LayerContract:
    """Validated one-way package DAG contract loaded from `layers.json`."""

    packages: tuple[PackageSpec, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        by_name: dict[str, PackageSpec] = {}
        seen_roots: set[str] = set()
        for pkg in self.packages:
            if pkg.name in by_name:
                raise ValueError(f"Duplicate package in layer contract: {pkg.name!r}")
            by_name[pkg.name] = pkg
            for imp_root in pkg.import_roots:
                if imp_root in seen_roots:
                    raise ValueError(f"Duplicate import_root across packages: {imp_root!r}")
                seen_roots.add(imp_root)
        for pkg in self.packages:
            for dep in pkg.allowed_dependencies:
                if dep not in by_name:
                    raise ValueError(f"Package {pkg.name!r} depends on unknown package {dep!r}")
        _check_acyclic(by_name)

    def package_by_name(self, name: str) -> PackageSpec:
        for pkg in self.packages:
            if pkg.name == name:
                return pkg
        raise KeyError(f"Unknown package: {name!r}")

    def package_for_import_root(self, root_name: str) -> PackageSpec | None:
        for pkg in self.packages:
            if root_name in pkg.import_roots:
                return pkg
        return None

    def package_for_path(self, rel_path: str) -> PackageSpec | None:
        matches = [p for p in self.packages if rel_path == p.root or rel_path.startswith(p.root + "/")]
        return max(matches, key=lambda p: len(p.root)) if matches else None

    def is_entrypoint(self, rel_path: str) -> bool:
        pkg = self.package_for_path(rel_path)
        return pkg is not None and rel_path in pkg.entrypoints

    def layer_bands(self) -> dict[str, int]:
        """Compute topological layer band per package (0 = foundation, 1+ = higher)."""
        by_name = {pkg.name: pkg for pkg in self.packages}
        bands: dict[str, int] = {}
        while len(bands) < len(by_name):
            for name, pkg in sorted(by_name.items()):
                if name not in bands and all(dep in bands for dep in pkg.allowed_dependencies):
                    bands[name] = 0 if not pkg.allowed_dependencies else 1 + max(bands[d] for d in pkg.allowed_dependencies)
        return bands


@dataclass(frozen=True)
class AllowlistEntry:
    """One baseline ratchet exception keyed by `<kind>:<path>:<symbol>`."""

    key: str
    reason: str

    def __post_init__(self) -> None:
        parts = self.key.split(":", 2)
        if len(parts) != 3 or parts[0] not in _VALID_KINDS or not parts[1].strip() or not parts[2].strip():
            raise ValueError(f"Invalid allowlist key {self.key!r}; expected '<kind>:<path>:<symbol>'")
        if not self.reason.strip():
            raise ValueError(f"Allowlist entry {self.key!r} must include a non-empty reason")


@dataclass(frozen=True)
class AllowlistContract:
    """Validated ratchet allowlist loaded from `allowlist.json`."""

    entries: tuple[AllowlistEntry, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for entry in self.entries:
            if entry.key in seen:
                raise ValueError(f"Duplicate allowlist key: {entry.key!r}")
            seen.add(entry.key)

    @property
    def keys(self) -> frozenset[str]:
        return frozenset(e.key for e in self.entries)


def load_layer_contract(path: Path) -> LayerContract:
    """Parse and validate `layers.json` from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    pkgs = raw.get("packages")
    if not isinstance(pkgs, list):
        raise ValueError("layers.json 'packages' must be a list")
    return LayerContract(
        packages=tuple(PackageSpec.from_dict(item) for item in pkgs),
        schema_version=int(raw.get("schemaVersion", SCHEMA_VERSION)),
    )


def load_allowlist(path: Path) -> AllowlistContract:
    """Parse and validate `allowlist.json` from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("entries")
    if not isinstance(items, list):
        raise ValueError("allowlist.json 'entries' must be a list")
    entries = tuple(AllowlistEntry(str(i["key"]), str(i["reason"])) for i in items)
    return AllowlistContract(entries=entries, schema_version=int(raw.get("schemaVersion", SCHEMA_VERSION)))
