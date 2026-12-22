from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Final

from forecast_common import (
    RATE_TABLE_VERSION,
    TokenUsage,
    estimate_usd,
    model_family,
    rate_table_dict,
)
from forecast_common.clock import Clock, format_iso_utc, require_utc
from status_page.boundaries.ops import (
    AgentRunRecord,
    CodeReviewSpendRecord,
    DeployReleaseSnapshot,
    OpsDataReader,
    OpsQuotaSnapshot,
    WorkflowRunRecord,
)
from status_page.models import HistoryPoint, SectionCategory, SectionSnapshot, SectionStatus

OPS_HARNESS_SCHEMA_VERSION: Final[int] = 1
OPS_HARNESS_SECTION_ID: Final[str] = "ops_harness"
OPS_HARNESS_TITLE: Final[str] = "Ops & Harness"
OPS_HARNESS_FRESHNESS_SECONDS: Final[int] = 36 * 3600
RECENT_RUNS_LIMIT: Final[int] = 30
RECENT_DEPLOYS_LIMIT: Final[int] = 10
TREND_DAYS: Final[int] = 30
WORKLOAD_KEYS: Final[tuple[str, ...]] = ("issue_agent", "shepherd", "code_review")
FAMILY_KEYS: Final[tuple[str, ...]] = ("opus", "sonnet", "haiku", "gemini", "other")
CORE_WORKFLOWS: Final[tuple[tuple[str, str], ...]] = (
    ("issue-agent.yml", "Issue Agent"),
    ("deploy.yml", "Auto Deploy"),
    ("tests.yml", "Unit Tests"),
    ("status-page.yml", "Status Page"),
    ("code-review.yml", "Code Review"),
    ("mutation-testing.yml", "Mutation Testing"),
    ("agy-smoke.yml", "Agy Smoke"),
)
CLAUDE_QUOTA_WARN_PCT: Final[float] = 75.0
_FAILURE_CONCLUSIONS: Final[frozenset[str]] = frozenset({"failure", "timed_out", "action_required"})


@dataclass(frozen=True)
class _SpendEvent:
    timestamp: datetime
    workload: str
    model_family: str
    usage: TokenUsage
    estimated_usd: float


def _window_cutoffs(now: datetime) -> dict[str, datetime]:
    month_start = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
    return {
        "7d": now - timedelta(days=7),
        "30d": now - timedelta(days=30),
        "mtd": month_start,
    }


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


def _model_label(model: str | None) -> str:
    return model if model else "default"


def _is_fallback_run(run: AgentRunRecord, primary_models: frozenset[str | None]) -> bool:
    if run.kind == "shepherd" and run.usage.total_tokens == 0 and run.model is None:
        return False
    return run.model not in primary_models


def _build_model_split(runs: Sequence[AgentRunRecord]) -> list[dict[str, Any]]:
    grouped: dict[str, list[AgentRunRecord]] = {}
    for run in runs:
        grouped.setdefault(_model_label(run.model), []).append(run)
    rows: list[dict[str, Any]] = []
    for label in sorted(grouped, key=lambda k: (-len(grouped[k]), k)):
        items = grouped[label]
        raw_model = None if label == "default" else label
        tokens = sum(r.usage.total_tokens for r in items)
        usd = round(sum(estimate_usd(r.model, r.usage) for r in items), 4)
        rows.append({
            "model": label,
            "modelFamily": model_family(raw_model),
            "runs": len(items),
            "okRuns": sum(1 for r in items if r.ok),
            "totalTokens": tokens,
            "estimatedUsd": usd,
        })
    return rows


def _summarize_agent_window(
    runs: Sequence[AgentRunRecord], primary_models: frozenset[str | None]
) -> dict[str, Any]:
    total = len(runs)
    ok_n = sum(1 for r in runs if r.ok)
    durations = [r.duration_seconds for r in runs]
    llm_runs = [r for r in runs if r.kind != "shepherd" or r.usage.total_tokens > 0 or r.model is not None]
    fb_n = sum(1 for r in llm_runs if _is_fallback_run(r, primary_models))
    return {
        "totalRuns": total,
        "okRuns": ok_n,
        "errorRuns": total - ok_n,
        "successRatePct": round(100.0 * ok_n / total, 1) if total else None,
        "byKind": {
            "issue": sum(1 for r in runs if r.kind == "issue"),
            "pr": sum(1 for r in runs if r.kind == "pr"),
            "shepherd": sum(1 for r in runs if r.kind == "shepherd"),
        },
        "medianDurationSeconds": _percentile(durations, 50.0),
        "p95DurationSeconds": _percentile(durations, 95.0),
        "llmRuns": len(llm_runs),
        "fallbackRuns": fb_n,
        "fallbackRatePct": round(100.0 * fb_n / len(llm_runs), 1) if llm_runs else None,
        "modelSplit": _build_model_split(runs),
    }


def _build_daily_trend(runs: Sequence[AgentRunRecord], now: datetime) -> list[dict[str, Any]]:
    by_day: dict[str, list[AgentRunRecord]] = {}
    for run in runs:
        by_day.setdefault(run.timestamp.date().isoformat(), []).append(run)
    start_day = now.date() - timedelta(days=TREND_DAYS - 1)
    out: list[dict[str, Any]] = []
    for offset in range(TREND_DAYS):
        day_str = (start_day + timedelta(days=offset)).isoformat()
        items = by_day.get(day_str, [])
        ok_n = sum(1 for r in items if r.ok)
        out.append({
            "date": day_str,
            "totalRuns": len(items),
            "okRuns": ok_n,
            "errorRuns": len(items) - ok_n,
            "issueRuns": sum(1 for r in items if r.kind == "issue"),
            "prRuns": sum(1 for r in items if r.kind == "pr"),
            "shepherdRuns": sum(1 for r in items if r.kind == "shepherd"),
            "totalTokens": sum(r.usage.total_tokens for r in items),
            "estimatedUsd": round(sum(estimate_usd(r.model, r.usage) for r in items), 4),
        })
    return out


def _serialize_recent_run(run: AgentRunRecord) -> dict[str, Any]:
    return {
        "timestamp": format_iso_utc(run.timestamp),
        "kind": run.kind,
        "number": run.number,
        "model": _model_label(run.model),
        "modelFamily": model_family(run.model),
        "status": "ok" if run.ok else "error",
        "action": run.action,
        "durationSeconds": round(run.duration_seconds, 2),
        "inputTokens": run.usage.input_tokens,
        "outputTokens": run.usage.output_tokens,
        "cacheReadTokens": run.usage.cache_read_tokens,
        "totalTokens": run.usage.total_tokens,
        "estimatedUsd": round(estimate_usd(run.model, run.usage), 4),
    }


def _build_agent_throughput(
    runs: Sequence[AgentRunRecord],
    cutoffs: dict[str, datetime],
    now: datetime,
    primary_models: frozenset[str | None],
) -> dict[str, Any]:
    windows = {
        key: _summarize_agent_window([r for r in runs if r.timestamp >= cutoff], primary_models)
        for key, cutoff in cutoffs.items()
    }
    newest = sorted(runs, key=lambda r: (r.timestamp, r.number), reverse=True)[:RECENT_RUNS_LIMIT]
    return {
        "windows": windows,
        "dailyTrend30d": _build_daily_trend(runs, now),
        "recentRuns": [_serialize_recent_run(r) for r in newest],
    }


def _collect_spend_events(
    agent_runs: Sequence[AgentRunRecord], cr_spend: Sequence[CodeReviewSpendRecord]
) -> list[_SpendEvent]:
    events: list[_SpendEvent] = []
    for run in agent_runs:
        if run.usage.total_tokens == 0 and run.usage.cache_read_tokens == 0:
            continue
        wl = "shepherd" if run.kind == "shepherd" else "issue_agent"
        events.append(_SpendEvent(run.timestamp, wl, model_family(run.model), run.usage, estimate_usd(run.model, run.usage)))
    for item in cr_spend:
        events.append(_SpendEvent(item.timestamp, "code_review", model_family(item.model_id), item.usage, item.estimated_usd))
    return events


def _serialize_spend_bucket(events: Sequence[_SpendEvent]) -> dict[str, Any]:
    inp = sum(e.usage.input_tokens for e in events)
    out = sum(e.usage.output_tokens for e in events)
    cache = sum(e.usage.cache_read_tokens for e in events)
    return {
        "runs": len(events),
        "inputTokens": inp,
        "outputTokens": out,
        "cacheReadTokens": cache,
        "totalTokens": inp + out,
        "estimatedUsd": round(sum(e.estimated_usd for e in events), 4),
    }


def _summarize_spend_window(events: Sequence[_SpendEvent]) -> dict[str, Any]:
    base = _serialize_spend_bucket(events)
    return {
        "inputTokens": base["inputTokens"],
        "outputTokens": base["outputTokens"],
        "cacheReadTokens": base["cacheReadTokens"],
        "totalTokens": base["totalTokens"],
        "estimatedUsd": base["estimatedUsd"],
        "byWorkload": {
            wl: _serialize_spend_bucket([e for e in events if e.workload == wl]) for wl in WORKLOAD_KEYS
        },
        "byModelFamily": {
            fam: _serialize_spend_bucket([e for e in events if e.model_family == fam]) for fam in FAMILY_KEYS
        },
    }


def _serialize_quota(quota: OpsQuotaSnapshot | None) -> dict[str, Any]:
    return {
        "available": quota is not None,
        "claudeWeeklyUsedPct": None if quota is None else quota.claude_weekly_used_pct,
        "claudeFiveHourUsedPct": None if quota is None else quota.claude_five_hour_used_pct,
        "geminiWeeklyUsedPct": None if quota is None else quota.gemini_weekly_used_pct,
        "geminiFiveHourUsedPct": None if quota is None else quota.gemini_five_hour_used_pct,
    }


def _serialize_release(release: DeployReleaseSnapshot | None) -> dict[str, Any]:
    if release is None:
        return {"available": False, "releaseId": None, "sha": None, "shortSha": None, "deployedAtUtc": None, "unitCount": 0}
    return {
        "available": True,
        "releaseId": release.release_id,
        "sha": release.sha,
        "shortSha": release.sha[:7],
        "deployedAtUtc": release.deployed_at_utc,
        "unitCount": release.unit_count,
    }


def _serialize_workflow_run_item(run: WorkflowRunRecord) -> dict[str, Any]:
    return {
        "runId": run.run_id,
        "status": run.status,
        "conclusion": run.conclusion,
        "createdAt": format_iso_utc(run.created_at),
        "durationSeconds": run.duration_seconds,
        "event": run.event,
        "htmlUrl": run.html_url,
    }


def _build_auto_deploy(
    release: DeployReleaseSnapshot | None,
    deploy_runs: tuple[WorkflowRunRecord, ...] | None,
    cutoff_30d: datetime,
) -> dict[str, Any]:
    if deploy_runs is None:
        return {
            "release": _serialize_release(release),
            "actionsAvailable": False,
            "passRate30dPct": None,
            "failureCount30d": 0,
            "recentDeploys": [],
        }
    completed_30d = [r for r in deploy_runs if r.created_at >= cutoff_30d and r.conclusion is not None]
    ok_n = sum(1 for r in completed_30d if r.conclusion == "success")
    fail_n = sum(1 for r in completed_30d if r.conclusion not in ("success", "skipped", "neutral", "cancelled"))
    return {
        "release": _serialize_release(release),
        "actionsAvailable": True,
        "passRate30dPct": round(100.0 * ok_n / len(completed_30d), 1) if completed_30d else None,
        "failureCount30d": fail_n,
        "recentDeploys": [_serialize_workflow_run_item(r) for r in deploy_runs[:RECENT_DEPLOYS_LIMIT]],
    }


def _summarize_workflow(
    workflow_file: str, name: str, runs: tuple[WorkflowRunRecord, ...] | None
) -> dict[str, Any]:
    if runs is None:
        return {
            "workflowFile": workflow_file, "name": name, "available": False,
            "latestStatus": None, "latestConclusion": None, "latestRunAt": None,
            "latestDurationSeconds": None, "runsCount": 0, "passRatePct": None, "htmlUrl": None,
        }
    latest = runs[0] if runs else None
    completed = [r for r in runs if r.conclusion is not None]
    ok_n = sum(1 for r in completed if r.conclusion == "success")
    return {
        "workflowFile": workflow_file,
        "name": name,
        "available": True,
        "latestStatus": None if latest is None else latest.status,
        "latestConclusion": None if latest is None else latest.conclusion,
        "latestRunAt": None if latest is None else format_iso_utc(latest.created_at),
        "latestDurationSeconds": None if latest is None else latest.duration_seconds,
        "runsCount": len(runs),
        "passRatePct": round(100.0 * ok_n / len(completed), 1) if completed else None,
        "htmlUrl": None if latest is None else latest.html_url,
    }


def _evaluate_ops_alerts(
    quota: OpsQuotaSnapshot | None,
    workflow_items: Sequence[dict[str, Any]],
) -> tuple[SectionStatus, str, list[str]]:
    alerts: list[str] = []
    failed_wfs = [
        str(w["workflowFile"])
        for w in workflow_items
        if bool(w.get("available")) and w.get("latestConclusion") in _FAILURE_CONCLUSIONS
    ]
    for wf in failed_wfs:
        alerts.append(f"workflow_failure:{wf}")
    quota_warn = False
    if quota is not None:
        if quota.claude_weekly_used_pct is not None and quota.claude_weekly_used_pct >= CLAUDE_QUOTA_WARN_PCT:
            quota_warn = True
            alerts.append("claude_weekly_quota_high")
        if quota.claude_five_hour_used_pct is not None and quota.claude_five_hour_used_pct >= CLAUDE_QUOTA_WARN_PCT:
            quota_warn = True
            alerts.append("claude_5h_quota_high")
    if failed_wfs:
        return SectionStatus.ERROR, "error", alerts
    if quota_warn:
        return SectionStatus.STALE, "warn", alerts
    return SectionStatus.OK, "ok", alerts


def _derive_status_and_summary(
    agent_runs: Sequence[AgentRunRecord],
    cr_spend: Sequence[CodeReviewSpendRecord],
    quota: OpsQuotaSnapshot | None,
    release: DeployReleaseSnapshot | None,
    workflow_items: Sequence[dict[str, Any]],
    agent_7d: dict[str, Any],
    spend_30d: dict[str, Any],
) -> tuple[SectionStatus, str, list[str], str]:
    any_wf = any(bool(w["available"]) for w in workflow_items)
    if not agent_runs and not cr_spend and quota is None and release is None and not any_wf:
        return SectionStatus.PENDING, "pending", [], "Awaiting initial Ops & Harness operational telemetry."
    status, health_status, alerts = _evaluate_ops_alerts(quota, workflow_items)
    runs_7d = int(agent_7d["totalRuns"])
    rate_7d = agent_7d["successRatePct"]
    rate_str = "n/a" if rate_7d is None else f"{rate_7d:.1f}%"
    usd_30d = float(spend_30d["estimatedUsd"])
    rel_str = release.sha[:7] if release is not None else "n/a"
    base = f"7d runs: {runs_7d} ({rate_str} ok) · 30d est. ${usd_30d:.2f} · Deploy {rel_str}"
    summary = base if not alerts else f"{base} · Alerts: {', '.join(alerts)}"
    return status, health_status, alerts, summary


def _build_history_point(
    now: datetime,
    runs: Sequence[AgentRunRecord],
    agent_7d: dict[str, Any],
    spend_7d: dict[str, Any],
    spend_30d: dict[str, Any],
    quota: OpsQuotaSnapshot | None,
) -> HistoryPoint:
    cutoff_24h = now - timedelta(days=1)
    return HistoryPoint(
        point_id=f"{now.date().isoformat()}-{OPS_HARNESS_SECTION_ID}",
        timestamp=now,
        metrics={
            "runs24h": sum(1 for r in runs if r.timestamp >= cutoff_24h),
            "successRate7dPct": agent_7d["successRatePct"],
            "tokens7d": spend_7d["totalTokens"],
            "estimatedUsd30d": spend_30d["estimatedUsd"],
            "claudeWeeklyUsedPct": None if quota is None else quota.claude_weekly_used_pct,
            "geminiWeeklyUsedPct": None if quota is None else quota.gemini_weekly_used_pct,
        },
    )


def _build_spend_windows(
    agent_runs: Sequence[AgentRunRecord],
    cr_spend: Sequence[CodeReviewSpendRecord],
    cutoffs: dict[str, datetime],
) -> dict[str, dict[str, Any]]:
    events = _collect_spend_events(agent_runs, cr_spend)
    return {
        key: _summarize_spend_window([e for e in events if e.timestamp >= cutoff])
        for key, cutoff in cutoffs.items()
    }


def _assemble_ops_snapshot(
    now: datetime, repository: str, agent_runs: Sequence[AgentRunRecord],
    cr_spend: Sequence[CodeReviewSpendRecord], quota: OpsQuotaSnapshot | None,
    release: DeployReleaseSnapshot | None, wf_map: dict[str, tuple[WorkflowRunRecord, ...] | None],
    cutoffs: dict[str, datetime], primary_models: frozenset[str | None],
) -> SectionSnapshot:
    throughput = _build_agent_throughput(agent_runs, cutoffs, now, primary_models)
    spend_windows = _build_spend_windows(agent_runs, cr_spend, cutoffs)
    wf_health = [_summarize_workflow(wf, label, wf_map[wf]) for wf, label in CORE_WORKFLOWS]
    status, health_status, alerts, summary = _derive_status_and_summary(
        agent_runs, cr_spend, quota, release, wf_health, throughput["windows"]["7d"], spend_windows["30d"],
    )
    payload: dict[str, Any] = {
        "schemaVersion": OPS_HARNESS_SCHEMA_VERSION, "repository": repository,
        "healthStatus": health_status, "alerts": alerts,
        "spendBasis": "estimated_api_equivalent_usd", "rateTableVersion": RATE_TABLE_VERSION,
        "rateTable": rate_table_dict(), "agentThroughput": throughput,
        "spendAndQuota": {"windows": spend_windows, "quota": _serialize_quota(quota)},
        "autoDeploy": _build_auto_deploy(release, wf_map.get("deploy.yml"), cutoffs["30d"]),
        "workflowHealth": wf_health,
    }
    history = () if status is SectionStatus.PENDING else (
        _build_history_point(now, agent_runs, throughput["windows"]["7d"], spend_windows["7d"], spend_windows["30d"], quota),
    )
    return SectionSnapshot(
        OPS_HARNESS_SECTION_ID, SectionCategory.OPS, OPS_HARNESS_TITLE, now, status, summary,
        payload, history, OPS_HARNESS_FRESHNESS_SECONDS,
    )


def build_ops_harness_snapshot(
    reader: OpsDataReader,
    clock: Clock,
    *,
    repository: str = "wlindley/forecast",
    primary_models: frozenset[str | None] = frozenset({None}),
) -> SectionSnapshot:
    now = require_utc(clock.now_utc(), "clock.now_utc()")
    cutoffs = _window_cutoffs(now)
    wf_map = {wf_file: reader.read_workflow_runs(wf_file, limit=20) for wf_file, _ in CORE_WORKFLOWS}
    return _assemble_ops_snapshot(
        now, repository, reader.read_agent_runs(), reader.read_code_review_spend(),
        reader.read_quota(), reader.read_deploy_release(), wf_map, cutoffs, primary_models,
    )
