"""Call A (structure), Call B (tests), and retry prompt builders + strict JSON schemas.

User docs:
    Call `build_call_a_prompt(unit, rubric)`, `build_call_b_prompt(unit, rubric)`,
    `build_retry_prompt(base_prompt, errors)`, `schema_for_dimensions(dims)`,
    and `compute_prompt_hash(rubric)`.

Maintainer docs:
    Depends on `code_review.context_extractor`, `code_review.models`,
    `code_review.rubrics`, and `status_page.canonical_json`. Never accepts or
    renders deterministic proxies so proxy-vs-LLM comparisons remain independent.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from code_review.context_extractor import ReviewUnitContext
from code_review.models import MAX_FINDINGS_PER_DIMENSION, STRUCTURE_DIMENSIONS, TEST_DIMENSIONS
from code_review.rubrics import DimensionRubric, Rubric
from status_page import canonical_json

_PROMPT_TEMPLATE_VERSION = "v1"


def number_lines(source: str) -> str:
    """Prefix every source line with `L<n>: ` (1-based) for accurate line citations."""
    return "\n".join(f"L{idx}: {line}" for idx, line in enumerate(source.splitlines(), start=1))


def _finding_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["path", "startLine", "endLine", "quote", "claim", "polarity"],
        "properties": {
            "path": {"type": "string", "minLength": 1},
            "startLine": {"type": "integer", "minimum": 1},
            "endLine": {"type": "integer", "minimum": 1},
            "quote": {"type": "string", "minLength": 1},
            "claim": {"type": "string", "minLength": 1},
            "polarity": {"type": "string", "enum": ["strength", "concern"]},
        },
    }


def _dimension_schema() -> dict[str, Any]:
    # Why `findings` before `level`: evidence-before-score reduces anchor-first rationalization.
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["findings", "level"],
        "properties": {
            "findings": {"type": "array", "maxItems": MAX_FINDINGS_PER_DIMENSION, "items": _finding_schema()},
            "level": {"type": "integer", "minimum": 1, "maximum": 5},
        },
    }


def schema_for_dimensions(dim_ids: Sequence[str]) -> dict[str, Any]:
    """Return a strict JSON Schema enforcing evidence-before-score for `dim_ids`."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(dim_ids),
        "properties": {dim_id: _dimension_schema() for dim_id in dim_ids},
    }


def _format_dimension_rubric(dim: DimensionRubric) -> str:
    labels = ", ".join(f"{k}={dim.anchor_labels[k]}" for k in ("1", "2", "3", "4", "5"))
    return (
        f"### {dim.id} — {dim.title} ({dim.authority})\n"
        f"Labels: {labels}\n"
        f"- Level 1 ({dim.anchor_labels['1']}): {dim.anchor_descriptions['1']}\n"
        f"- Level 3 ({dim.anchor_labels['3']}): {dim.anchor_descriptions['3']}\n"
        f"- Level 5 ({dim.anchor_labels['5']}): {dim.anchor_descriptions['5']}\n"
    )


def _format_instructions(rubric: Rubric, dim_ids: Sequence[str]) -> str:
    rules = "\n".join(f"- {r}" for r in rubric.anti_verbosity_rules)
    rubric_text = "\n".join(_format_dimension_rubric(rubric.dimension(d)) for d in dim_ids)
    return (
        "You are an independent senior software-architecture code reviewer.\n"
        "Respond ONLY with valid JSON matching the required schema.\n"
        "For EACH dimension, cite up to 3 verbatim findings FIRST, then choose an integer level 1..5.\n"
        "Every quote must match the EXACT source lines at [startLine, endLine] (OMIT the `L<n>: ` prefix).\n\n"
        f"## Core Rules\n{rules}\n\n"
        f"## BARS Rubric (v{rubric.version})\n{rubric_text}"
    )


def build_call_a_prompt(unit: ReviewUnitContext, rubric: Rubric) -> str:
    """Build Call A prompt (D1, D2, D4) from module source and AST caller excerpts."""
    callers = (
        "\n\n".join(f"#### Caller: {c.path} (L{c.start_line}-L{c.end_line})\n```python\n{c.text}\n```" for c in unit.caller_excerpts)
        if unit.caller_excerpts
        else "(No external production callers found in the repository.)"
    )
    return (
        f"{_format_instructions(rubric, STRUCTURE_DIMENSIONS)}\n"
        f"## Target Module: {unit.file.rel_path}\n"
        f"```python\n{number_lines(unit.module_source)}\n```\n\n"
        f"## External Call Sites (AST-extracted)\n{callers}\n"
    )


def build_call_b_prompt(unit: ReviewUnitContext, rubric: Rubric) -> str:
    """Build Call B prompt (D3) from matched test files and stripped production public API."""
    tests_text = "\n\n".join(
        f"#### Test File: {path}\n```python\n{number_lines(src)}\n```"
        for path, src in sorted(unit.test_sources.items())
    )
    return (
        f"{_format_instructions(rubric, TEST_DIMENSIONS)}\n"
        f"## Target Production Public API Surface: {unit.file.rel_path}\n"
        f"```python\n{unit.public_api_surface or '# (no public symbols)'}\n```\n\n"
        f"## Matched Test File(s)\n{tests_text}\n"
    )


def build_retry_prompt(base_prompt: str, grounding_errors: Sequence[str]) -> str:
    """Append exact deterministic quote-grounding errors for a single corrective retry."""
    bullet_errors = "\n".join(f"- {err}" for err in grounding_errors)
    return (
        f"{base_prompt}\n"
        "## Grounding Validation Failed on Previous Attempt\n"
        "Fix every citation error below using EXACT verbatim lines (without `L<n>: ` prefixes) "
        "from the files provided above, then return the full valid JSON object:\n"
        f"{bullet_errors}\n"
    )


def compute_prompt_hash(rubric: Rubric) -> str:
    """Compute a deterministic 12-char hash over prompt templates and JSON schemas."""
    material = {
        "templateVersion": _PROMPT_TEMPLATE_VERSION,
        "rubricSha256": rubric.sha256,
        "schemaA": schema_for_dimensions(STRUCTURE_DIMENSIONS),
        "schemaB": schema_for_dimensions(TEST_DIMENSIONS),
    }
    return hashlib.sha256(canonical_json(material).encode("utf-8")).hexdigest()[:12]
