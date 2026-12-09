"""Live account quota boundary reading `agy usage --json`.

User docs:
    Use `AgyQuotaReader().read_quota()` to inspect current Claude and Gemini
    weekly / 5-hour quota utilization percentages before scheduling LLM calls.

Maintainer docs:
    Depends on `code_review.boundaries.judge` (`CommandRunner`) and
    `code_review.telemetry` (`QuotaUsage`). Fails gracefully to `None` when
    `agy usage` is unavailable so optional USD caps still guard the run.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from code_review.boundaries.judge import CommandRunner, SubprocessCommandRunner
from code_review.telemetry import QuotaUsage

_QUOTA_TIMEOUT_S = 15.0


class QuotaReader(ABC):
    """Abstract boundary for querying live account quota utilization."""

    @abstractmethod
    def read_quota(self) -> QuotaUsage | None: ...


def _used_pct(remaining_fraction: Any) -> float | None:
    if isinstance(remaining_fraction, bool) or not isinstance(remaining_fraction, (int, float)):
        return None
    clamped = max(0.0, min(1.0, float(remaining_fraction)))
    return round((1.0 - clamped) * 100.0, 1)


def _extract_group_buckets(groups: Any) -> dict[str, float | None]:
    found: dict[str, float | None] = {
        "claude_weekly": None, "claude_5h": None, "gemini_weekly": None, "gemini_5h": None,
    }
    if not isinstance(groups, list):
        return found
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        g_name = str(group.get("name", "")).lower()
        family = "claude" if "claude" in g_name else ("gemini" if "gemini" in g_name else "")
        buckets = group.get("buckets")
        if not family or not isinstance(buckets, list):
            continue
        for bucket in buckets:
            if not isinstance(bucket, Mapping):
                continue
            window = str(bucket.get("window", "")).lower()
            pct = _used_pct(bucket.get("remaining_fraction"))
            if window == "weekly":
                found[f"{family}_weekly"] = pct
            elif window == "5h":
                found[f"{family}_5h"] = pct
    return found


def parse_agy_usage_json(stdout: str) -> QuotaUsage | None:
    """Parse `agy usage --json` stdout into a `QuotaUsage`, or `None` if malformed."""
    lines = [ln for ln in stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        envelope = json.loads(lines[-1])
    except ValueError:
        return None
    if not isinstance(envelope, Mapping) or envelope.get("status") != "SUCCESS":
        return None
    cmd = envelope.get("command")
    data = cmd.get("data") if isinstance(cmd, Mapping) else None
    groups = data.get("groups") if isinstance(data, Mapping) else None
    buckets = _extract_group_buckets(groups)
    if all(v is None for v in buckets.values()):
        return None
    return QuotaUsage(
        claude_weekly_used_pct=buckets["claude_weekly"],
        claude_five_hour_used_pct=buckets["claude_5h"],
        gemini_weekly_used_pct=buckets["gemini_weekly"],
        gemini_five_hour_used_pct=buckets["gemini_5h"],
    )


class AgyQuotaReader(QuotaReader):
    """Production `QuotaReader` executing `agy usage --json` via `CommandRunner`."""

    def __init__(self, runner: CommandRunner | None = None, *, timeout_s: float = _QUOTA_TIMEOUT_S) -> None:
        self._runner: CommandRunner = runner or SubprocessCommandRunner()
        self._timeout_s = timeout_s

    def read_quota(self) -> QuotaUsage | None:
        with tempfile.TemporaryDirectory(prefix="code-review-quota-") as tmp:
            try:
                done = self._runner.run(["agy", "usage", "--json"], cwd=Path(tmp), timeout_s=self._timeout_s)
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                return None
        if done.returncode != 0:
            return None
        return parse_agy_usage_json(done.stdout)
