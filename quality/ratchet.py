"""Strict ratchet evaluator comparing observed violations against `allowlist.json`.

User docs:
    Call `evaluate_ratchet(violations, allowlist)` to classify every observed
    violation as new or allowlisted and detect any stale allowlist entries
    that must be pruned so technical debt can only decrease.

Maintainer docs:
    Depends on `quality.contract` and `quality.schema` (stdlib-only). Keys are
    line-independent (`Violation.key`), and `RatchetResult.passed` is true iff
    both `new_violations` and `stale_allowlist_entries` are empty.
"""
from __future__ import annotations

from collections.abc import Sequence

from quality.contract import AllowlistContract
from quality.schema import RatchetResult, Violation


def _sort_key(violation: Violation) -> tuple[str, str, str, int]:
    return (violation.kind.value, violation.path, violation.symbol, violation.line)


def evaluate_ratchet(violations: Sequence[Violation], allowlist: AllowlistContract) -> RatchetResult:
    """Partition violations against `allowlist` and detect stale allowlist keys."""
    allowed_keys = allowlist.keys
    new_items = sorted((v for v in violations if v.key not in allowed_keys), key=_sort_key)
    allowlisted = sorted((v for v in violations if v.key in allowed_keys), key=_sort_key)
    observed_keys = {v.key for v in violations}
    stale = tuple(sorted(allowed_keys - observed_keys))
    return RatchetResult(
        new_violations=tuple(new_items),
        allowlisted_violations=tuple(allowlisted),
        stale_allowlist_entries=stale,
    )
