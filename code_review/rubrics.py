"""Versioned BARS rubric loader with semver and SHA-256 content-hash verification.

User docs:
    Call `load_default_rubric()` to load the pinned in-repo BARS rubric
    (`code_review/rubrics/rubric_v1.json`) or `load_rubric(path)` to validate a
    custom rubric file.

Maintainer docs:
    Depends on `code_review.models`, `forecast_common.validation`, and
    `status_page.canonical_json`. Any wording edit to `rubric_v1.json` changes
    its canonical SHA-256 digest and fails `test_rubrics.py` until
    `rubricVersion` and `PINNED_RUBRIC_SHA256` are bumped intentionally.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from code_review.models import DIMENSION_IDS
from forecast_common.validation import require_non_empty_str
from status_page import canonical_json

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_LEVEL_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5")
_ANCHOR_DESC_KEYS: tuple[str, ...] = ("1", "3", "5")
DEFAULT_RUBRIC_PATH: Path = Path(__file__).resolve().parent / "rubrics" / "rubric_v1.json"
PINNED_RUBRIC_VERSION: str = "1.0.0"
PINNED_RUBRIC_SHA256: str = "05552d03cb22ca9219c6ae6aec15375319d945f28c3a21b946f8c202a6471cb2"


@dataclass(frozen=True)
class DimensionRubric:
    """BARS behavioral anchors and ordinal cell labels for one review dimension."""

    id: str
    short_label: str
    title: str
    authority: str
    anchor_labels: Mapping[str, str]
    anchor_descriptions: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.id not in DIMENSION_IDS:
            raise ValueError(f"Unknown dimension id: {self.id!r}")
        for name in ("short_label", "title", "authority"):
            require_non_empty_str(getattr(self, name), name, trimmed=True)
        labels = {k: require_non_empty_str(self.anchor_labels[k], f"anchor_labels[{k}]", trimmed=True) for k in _LEVEL_KEYS}
        descs = {k: require_non_empty_str(self.anchor_descriptions[k], f"anchor_descriptions[{k}]", trimmed=True) for k in _ANCHOR_DESC_KEYS}
        object.__setattr__(self, "anchor_labels", MappingProxyType(labels))
        object.__setattr__(self, "anchor_descriptions", MappingProxyType(descs))

    def label_for(self, level: int | None) -> str:
        """Return the ordinal anchor label for `level` (or `'Untested'` for `None`)."""
        if level is None:
            return "Untested"
        key = str(level)
        if key not in self.anchor_labels:
            raise ValueError(f"Level must be 1..5 or None, got {level!r}")
        return self.anchor_labels[key]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "shortLabel": self.short_label, "title": self.title, "authority": self.authority,
            "anchorLabels": dict(self.anchor_labels), "anchorDescriptions": dict(self.anchor_descriptions),
        }


@dataclass(frozen=True)
class Rubric:
    """Immutable, version-pinned BARS rubric across all 4 qualitative dimensions."""

    version: str
    sha256: str
    anti_verbosity_rules: tuple[str, ...]
    dimensions: tuple[DimensionRubric, ...]

    def __post_init__(self) -> None:
        if not _SEMVER_RE.match(self.version):
            raise ValueError(f"rubricVersion must be semver (X.Y.Z), got {self.version!r}")
        require_non_empty_str(self.sha256, "sha256", trimmed=True)
        rules = tuple(require_non_empty_str(r, "anti_verbosity_rule", trimmed=True) for r in self.anti_verbosity_rules)
        if not rules:
            raise ValueError("anti_verbosity_rules must be non-empty")
        dims = tuple(self.dimensions)
        if tuple(d.id for d in dims) != DIMENSION_IDS:
            raise ValueError(f"dimensions must match exact order {DIMENSION_IDS}")
        object.__setattr__(self, "anti_verbosity_rules", rules)
        object.__setattr__(self, "dimensions", dims)

    @property
    def short_hash(self) -> str:
        return self.sha256[:12]

    def dimension(self, dim_id: str) -> DimensionRubric:
        for dim in self.dimensions:
            if dim.id == dim_id:
                return dim
        raise KeyError(f"Unknown dimension: {dim_id!r}")


def load_rubric(path: Path) -> Rubric:
    """Load, validate, and hash a JSON BARS rubric file from disk."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Rubric JSON must be an object")
    digest = hashlib.sha256(canonical_json(raw).encode("utf-8")).hexdigest()
    raw_dims = raw.get("dimensions")
    if not isinstance(raw_dims, list):
        raise ValueError("dimensions must be a list")
    dims = tuple(
        DimensionRubric(
            id=d["id"], short_label=d["shortLabel"], title=d["title"], authority=d["authority"],
            anchor_labels=d["anchorLabels"], anchor_descriptions=d["anchorDescriptions"],
        )
        for d in raw_dims
    )
    return Rubric(
        version=raw["rubricVersion"], sha256=digest,
        anti_verbosity_rules=tuple(raw.get("antiVerbosityRules", ())), dimensions=dims,
    )


def load_default_rubric(*, verify_pin: bool = True) -> Rubric:
    """Load the in-repo `rubric_v1.json` and optionally verify its pinned SHA-256."""
    rubric = load_rubric(DEFAULT_RUBRIC_PATH)
    if verify_pin:
        if rubric.version != PINNED_RUBRIC_VERSION or rubric.sha256 != PINNED_RUBRIC_SHA256:
            raise ValueError(
                f"Default rubric mismatch: got {rubric.version}@{rubric.sha256}, "
                f"expected {PINNED_RUBRIC_VERSION}@{PINNED_RUBRIC_SHA256}"
            )
    return rubric
