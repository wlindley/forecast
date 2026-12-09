"""Deterministic stdlib quote-grounding validator for structured judge output.

User docs:
    Call `validate_judge_output(raw_payload, dim_ids, rubric, allowed_sources)`
    to parse and verify every cited snippet against actual file lines before
    persisting any dimension score.

Maintainer docs:
    Depends on `code_review.models` and `code_review.rubrics` (stdlib-only).
    Zero fuzzy matching: only trailing per-line whitespace and uniform common
    leading indentation (`textwrap.dedent`) are normalized when comparing
    verbatim quotes against `[startLine, endLine]`.
"""
from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from code_review.models import MAX_FINDINGS_PER_DIMENSION, DimensionScore, Finding, Polarity
from code_review.rubrics import Rubric


@dataclass(frozen=True)
class ValidationOutcome:
    """Parsed dimension scores (grounded findings only) plus grounding telemetry."""

    scores: Mapping[str, DimensionScore]
    errors: tuple[str, ...]
    grounded_citations: int
    total_citations: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "scores", MappingProxyType(dict(self.scores)))
        object.__setattr__(self, "errors", tuple(self.errors))

    @property
    def has_ungrounded(self) -> bool:
        return bool(self.errors)


def _normalize_snippet(text: str) -> str:
    cleaned = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines())
    return textwrap.dedent(cleaned).strip("\n")


def _ground_finding(raw: Any, dim_id: str, idx: int, allowed_lines: Mapping[str, list[str]]) -> tuple[Finding | None, str | None]:
    if not isinstance(raw, Mapping):
        return None, f"{dim_id}.findings[{idx}]: expected object"
    try:
        finding = Finding.from_dict(raw)
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"{dim_id}.findings[{idx}]: invalid finding fields ({exc})"
    lines = allowed_lines.get(finding.path)
    if lines is None:
        return None, f"{dim_id}.findings[{idx}]: path {finding.path!r} is not in allowed files"
    if finding.end_line > len(lines):
        return None, (
            f"{dim_id}.findings[{idx}]: line range {finding.start_line}-{finding.end_line} "
            f"exceeds {finding.path} length ({len(lines)} lines)"
        )
    actual = "\n".join(lines[finding.start_line - 1 : finding.end_line])
    if _normalize_snippet(finding.quote) != _normalize_snippet(actual):
        return None, (
            f"{dim_id}.findings[{idx}]: quote mismatch at {finding.path}:{finding.start_line}-{finding.end_line}"
        )
    return finding, None


def _parse_dimension(
    raw_dim: Any, dim_id: str, rubric: Rubric, allowed_lines: Mapping[str, list[str]]
) -> tuple[DimensionScore, list[str], int, int]:
    if not isinstance(raw_dim, Mapping):
        raise ValueError(f"{dim_id} must be a JSON object")
    level = raw_dim.get("level")
    if isinstance(level, bool) or not isinstance(level, int) or not (1 <= level <= 5):
        raise ValueError(f"{dim_id}.level must be an integer 1..5, got {level!r}")
    raw_findings = raw_dim.get("findings")
    if not isinstance(raw_findings, list):
        raise ValueError(f"{dim_id}.findings must be a list")
    grounded: list[Finding] = []
    errors: list[str] = []
    capped = raw_findings[:MAX_FINDINGS_PER_DIMENSION]
    if len(raw_findings) > MAX_FINDINGS_PER_DIMENSION:
        errors.append(f"{dim_id}: received {len(raw_findings)} findings; max is {MAX_FINDINGS_PER_DIMENSION}")
    for idx, item in enumerate(capped):
        finding, err = _ground_finding(item, dim_id, idx, allowed_lines)
        if err is not None:
            errors.append(err)
        elif finding is not None:
            grounded.append(finding)
    label = rubric.dimension(dim_id).label_for(level)
    return DimensionScore(level=level, anchor_label=label, findings=tuple(grounded)), errors, len(grounded), len(capped)


def validate_judge_output(
    raw_payload: Mapping[str, Any],
    dim_ids: Sequence[str],
    rubric: Rubric,
    allowed_sources: Mapping[str, str],
) -> ValidationOutcome:
    """Validate structured judge JSON and verify every citation against `allowed_sources`."""
    if not isinstance(raw_payload, Mapping):
        raise ValueError("Judge output must be a JSON object")
    allowed_lines = {path: src.replace("\r\n", "\n").splitlines() for path, src in allowed_sources.items()}
    scores: dict[str, DimensionScore] = {}
    errors: list[str] = []
    grounded_total = 0
    citation_total = 0
    for dim_id in dim_ids:
        if dim_id not in raw_payload:
            raise ValueError(f"Judge output missing required dimension {dim_id!r}")
        score, dim_errors, g_cnt, t_cnt = _parse_dimension(raw_payload[dim_id], dim_id, rubric, allowed_lines)
        scores[dim_id] = score
        errors.extend(dim_errors)
        grounded_total += g_cnt
        citation_total += t_cnt
    return ValidationOutcome(scores=scores, errors=tuple(errors), grounded_citations=grounded_total, total_citations=citation_total)


__all__ = ["Polarity", "ValidationOutcome", "validate_judge_output"]
