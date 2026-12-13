"""External I/O boundary for `ops_harness` local logs, deploy state, quota, and GitHub Actions.

User docs:
    Instantiate `LiveOpsDataReader(agent_log_dir=..., code_review_cache_path=...,
    release_json_path=..., repository=...)` to read sanitized operational telemetry
    on `agents-vm`, or subclass `OpsDataReader` in deterministic unit tests.

Maintainer docs:
    Depends on `forecast_common` and `status_page.boundaries.subprocess_runner`.
    Privacy redaction happens at this boundary: `AgentRunRecord` intentionally
    omits raw `output` and `error` strings from `~/logs/agent-runs/*.json`, and
    every external probe degrades gracefully (`()` or `None`) when absent.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from forecast_common import TokenUsage
from forecast_common.clock import parse_iso_utc, require_utc
from forecast_common.subprocess_util import RunCommand

DEFAULT_AGENT_LOG_DIR = Path.home() / "logs" / "agent-runs"
DEFAULT_RELEASE_JSON_PATH = Path("/opt/forecast-data/current/release.json")
_SUBPROCESS_TIMEOUT_S = 20.0
_VALID_AGENT_KINDS = frozenset({"issue", "pr", "shepherd"})


@dataclass(frozen=True)
class AgentRunRecord:
    """Privacy-allowlisted metadata for one issue-agent or shepherd run."""

    timestamp: datetime
    kind: str
    number: int
    model: str | None
    ok: bool
    action: str | None
    duration_seconds: float
    usage: TokenUsage

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", require_utc(self.timestamp, "timestamp"))
        if self.kind not in _VALID_AGENT_KINDS:
            raise ValueError(f"Unsupported agent run kind: {self.kind!r}")


@dataclass(frozen=True)
class CodeReviewSpendRecord:
    """One timestamped code-review spend ledger entry from `cache.json`."""

    timestamp: datetime
    model_id: str
    usage: TokenUsage
    estimated_usd: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", require_utc(self.timestamp, "timestamp"))


@dataclass(frozen=True)
class OpsQuotaSnapshot:
    """Live account quota utilization percentages from `agy usage --json`."""

    claude_weekly_used_pct: float | None = None
    claude_five_hour_used_pct: float | None = None
    gemini_weekly_used_pct: float | None = None
    gemini_five_hour_used_pct: float | None = None


@dataclass(frozen=True)
class DeployReleaseSnapshot:
    """Currently deployed `forecast-data` release metadata from `release.json`."""

    release_id: str
    sha: str
    deployed_at_utc: str
    unit_count: int


@dataclass(frozen=True)
class WorkflowRunRecord:
    """Allowlisted GitHub Actions workflow run metadata."""

    run_id: int
    workflow_file: str
    status: str
    conclusion: str | None
    created_at: datetime
    updated_at: datetime | None
    duration_seconds: int | None
    event: str
    html_url: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "created_at", require_utc(self.created_at, "created_at"))
        if self.updated_at is not None:
            object.__setattr__(self, "updated_at", require_utc(self.updated_at, "updated_at"))


class OpsDataReader(ABC):
    """Abstract I/O boundary supplying operational signals to `ops_harness`."""

    @abstractmethod
    def read_agent_runs(self) -> tuple[AgentRunRecord, ...]: ...

    @abstractmethod
    def read_code_review_spend(self) -> tuple[CodeReviewSpendRecord, ...]: ...

    @abstractmethod
    def read_quota(self) -> OpsQuotaSnapshot | None: ...

    @abstractmethod
    def read_deploy_release(self) -> DeployReleaseSnapshot | None: ...

    @abstractmethod
    def read_workflow_runs(
        self, workflow_file: str, *, limit: int = 20
    ) -> tuple[WorkflowRunRecord, ...] | None: ...


def _non_neg_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _parse_token_usage(raw_usage: Any) -> TokenUsage:
    if not isinstance(raw_usage, Mapping):
        return TokenUsage()
    inp = _non_neg_int(raw_usage.get("input_tokens"))
    out = _non_neg_int(raw_usage.get("output_tokens"))
    cache = _non_neg_int(raw_usage.get("cache_read_tokens"))
    total = _non_neg_int(raw_usage.get("total_tokens"))
    if inp == 0 and out == 0 and total > 0:
        # Legacy envelopes with only `total_tokens`: map conservatively to input tokens.
        inp = total
    return TokenUsage(input_tokens=inp, output_tokens=out, cache_read_tokens=cache)


def _parse_agent_log_dict(raw: Mapping[str, Any]) -> AgentRunRecord | None:
    kind = str(raw.get("kind", "")).strip()
    if kind not in _VALID_AGENT_KINDS:
        return None
    ts_raw = raw.get("timestamp")
    num = raw.get("number")
    if not isinstance(ts_raw, str) or isinstance(num, bool) or not isinstance(num, int) or num <= 0:
        return None
    try:
        ts = parse_iso_utc(ts_raw, "timestamp")
    except ValueError:
        return None
    model_raw = raw.get("model")
    model = str(model_raw).strip() if isinstance(model_raw, str) and model_raw.strip() else None
    action_raw = raw.get("action")
    action = str(action_raw).strip() if isinstance(action_raw, str) and action_raw.strip() else None
    dur_raw = raw.get("duration_s", 0.0)
    dur = max(0.0, float(dur_raw)) if isinstance(dur_raw, (int, float)) and not isinstance(dur_raw, bool) else 0.0
    return AgentRunRecord(
        timestamp=ts, kind=kind, number=num, model=model, ok=bool(raw.get("ok", False)),
        action=action, duration_seconds=round(dur, 2), usage=_parse_token_usage(raw.get("usage")),
    )


def _used_pct(remaining_fraction: Any) -> float | None:
    if isinstance(remaining_fraction, bool) or not isinstance(remaining_fraction, (int, float)):
        return None
    clamped = max(0.0, min(1.0, float(remaining_fraction)))
    return round((1.0 - clamped) * 100.0, 1)


def parse_ops_quota_json(stdout: str) -> OpsQuotaSnapshot | None:
    """Parse `agy usage --json` stdout into `OpsQuotaSnapshot`, or `None` if unavailable."""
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
    if not isinstance(groups, list):
        return None
    found: dict[str, float | None] = {"claude_weekly": None, "claude_5h": None, "gemini_weekly": None, "gemini_5h": None}
    for group in groups:
        _collect_quota_group(group, found)
    if all(v is None for v in found.values()):
        return None
    return OpsQuotaSnapshot(
        found["claude_weekly"], found["claude_5h"], found["gemini_weekly"], found["gemini_5h"]
    )


def _collect_quota_group(group: Any, found: dict[str, float | None]) -> None:
    if not isinstance(group, Mapping):
        return
    name = str(group.get("name", "")).lower()
    family = "claude" if "claude" in name else ("gemini" if "gemini" in name else "")
    buckets = group.get("buckets")
    if not family or not isinstance(buckets, list):
        return
    for bucket in buckets:
        if not isinstance(bucket, Mapping):
            continue
        window = str(bucket.get("window", "")).lower()
        if window in ("weekly", "5h"):
            found[f"{family}_{window}"] = _used_pct(bucket.get("remaining_fraction"))


def _parse_workflow_run(workflow_file: str, raw: Mapping[str, Any]) -> WorkflowRunRecord | None:
    run_id = raw.get("id")
    created_raw = raw.get("created_at")
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0 or not isinstance(created_raw, str):
        return None
    try:
        created = parse_iso_utc(created_raw, "created_at")
    except ValueError:
        return None
    updated_raw = raw.get("updated_at")
    updated = parse_iso_utc(updated_raw, "updated_at") if isinstance(updated_raw, str) and updated_raw else None
    started_raw = raw.get("run_started_at")
    started = parse_iso_utc(started_raw, "run_started_at") if isinstance(started_raw, str) and started_raw else created
    duration = max(0, int((updated - started).total_seconds())) if updated is not None else None
    conc = raw.get("conclusion")
    return WorkflowRunRecord(
        run_id=run_id, workflow_file=workflow_file,
        status=str(raw.get("status", "unknown")),
        conclusion=str(conc) if isinstance(conc, str) and conc else None,
        created_at=created, updated_at=updated, duration_seconds=duration,
        event=str(raw.get("event", "unknown")), html_url=str(raw.get("html_url", "")),
    )


class LiveOpsDataReader(OpsDataReader):
    """Production `OpsDataReader` reading local VM telemetry and GitHub Actions metadata."""

    def __init__(
        self,
        *,
        agent_log_dir: Path = DEFAULT_AGENT_LOG_DIR,
        code_review_cache_path: Path | None = None,
        release_json_path: Path = DEFAULT_RELEASE_JSON_PATH,
        repository: str = "wlindley/forecast",
        run_cmd: RunCommand = subprocess.run,
    ) -> None:
        self._agent_log_dir = Path(agent_log_dir)
        self._cr_cache_path = None if code_review_cache_path is None else Path(code_review_cache_path)
        self._release_json_path = Path(release_json_path)
        self._repository = repository
        self._run_cmd = run_cmd

    def read_agent_runs(self) -> tuple[AgentRunRecord, ...]:
        if not self._agent_log_dir.is_dir():
            return ()
        records: list[AgentRunRecord] = []
        for path in sorted(self._agent_log_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(raw, Mapping):
                parsed = _parse_agent_log_dict(raw)
                if parsed is not None:
                    records.append(parsed)
        return tuple(sorted(records, key=lambda r: (r.timestamp, r.number)))

    def read_code_review_spend(self) -> tuple[CodeReviewSpendRecord, ...]:
        if self._cr_cache_path is None or not self._cr_cache_path.is_file():
            return ()
        try:
            raw = json.loads(self._cr_cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ()
        items = raw.get("spend") if isinstance(raw, Mapping) else None
        if not isinstance(items, list):
            return ()
        out: list[CodeReviewSpendRecord] = []
        for entry in items:
            parsed = _parse_cr_spend_entry(entry)
            if parsed is not None:
                out.append(parsed)
        return tuple(sorted(out, key=lambda r: r.timestamp))

    def read_quota(self) -> OpsQuotaSnapshot | None:
        with tempfile.TemporaryDirectory(prefix="ops-harness-quota-") as tmp:
            try:
                proc = self._run_cmd(
                    ["agy", "usage", "--json"], cwd=Path(tmp),
                    capture_output=True, text=True, check=False, timeout=_SUBPROCESS_TIMEOUT_S,
                )
            except (OSError, subprocess.TimeoutExpired):
                return None
        return None if proc.returncode != 0 else parse_ops_quota_json(proc.stdout)

    def read_deploy_release(self) -> DeployReleaseSnapshot | None:
        if not self._release_json_path.is_file():
            return None
        try:
            raw = json.loads(self._release_json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, Mapping):
            return None
        rel_id, sha, deployed = raw.get("release_id"), raw.get("sha"), raw.get("deployed_at_utc")
        if not (isinstance(rel_id, str) and rel_id and isinstance(sha, str) and sha and isinstance(deployed, str) and deployed):
            return None
        units = raw.get("units")
        return DeployReleaseSnapshot(rel_id, sha, deployed, len(units) if isinstance(units, list) else 0)

    def read_workflow_runs(
        self, workflow_file: str, *, limit: int = 20
    ) -> tuple[WorkflowRunRecord, ...] | None:
        endpoint = f"repos/{self._repository}/actions/workflows/{workflow_file}/runs?per_page={max(1, limit)}"
        try:
            proc = self._run_cmd(
                ["gh", "api", endpoint],
                capture_output=True, text=True, check=False, timeout=_SUBPROCESS_TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0:
            return None
        try:
            parsed = json.loads(proc.stdout)
        except ValueError:
            return None
        raw_runs = parsed.get("workflow_runs") if isinstance(parsed, Mapping) else None
        if not isinstance(raw_runs, list):
            return None
        runs = [_parse_workflow_run(workflow_file, r) for r in raw_runs if isinstance(r, Mapping)]
        return tuple(r for r in runs if r is not None)


def _parse_cr_spend_entry(entry: Any) -> CodeReviewSpendRecord | None:
    if not isinstance(entry, Mapping):
        return None
    ts_raw, model_id = entry.get("timestamp"), entry.get("modelId")
    usd = entry.get("estimatedUsd")
    if not (isinstance(ts_raw, str) and isinstance(model_id, str) and model_id.strip()):
        return None
    if isinstance(usd, bool) or not isinstance(usd, (int, float)) or float(usd) < 0:
        return None
    try:
        ts = parse_iso_utc(ts_raw, "timestamp")
    except ValueError:
        return None
    usage = TokenUsage(
        input_tokens=_non_neg_int(entry.get("inputTokens")),
        output_tokens=_non_neg_int(entry.get("outputTokens")),
        cache_read_tokens=_non_neg_int(entry.get("cacheReadTokens")),
    )
    return CodeReviewSpendRecord(ts, model_id.strip(), usage, round(float(usd), 6))
