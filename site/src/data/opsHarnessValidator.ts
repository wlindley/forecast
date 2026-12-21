import { asArr, asObj, optFin, optStr, reqBool, reqEnum, reqFin, reqInt, reqIso, reqStr } from "./jsonPrimitives";
import {
  OPS_HEALTH_STATUSES,
  type OpsAgentKind,
  type OpsAgentThroughputPayload,
  type OpsAgentWindowSummary,
  type OpsAutoDeployPayload,
  type OpsDailyTrendPoint,
  type OpsDeployRelease,
  type OpsHarnessPayload,
  type OpsModelFamily,
  type OpsModelRate,
  type OpsModelSplitRow,
  type OpsQuotaPayload,
  type OpsRecentRun,
  type OpsSpendAndQuotaPayload,
  type OpsSpendBucket,
  type OpsSpendWindow,
  type OpsWindowKey,
  type OpsWorkflowHealthItem,
  type OpsWorkflowRunItem,
  type OpsWorkloadKey,
} from "./opsHarnessTypes";
import { SchemaValidationError } from "./types";

const WINDOW_KEYS: readonly OpsWindowKey[] = ["7d", "30d", "mtd"];
const AGENT_KINDS: readonly OpsAgentKind[] = ["issue", "pr", "shepherd"];
const WORKLOAD_KEYS: readonly OpsWorkloadKey[] = ["issue_agent", "shepherd", "code_review"];
const MODEL_FAMILIES: readonly OpsModelFamily[] = ["opus", "sonnet", "haiku", "gemini", "other"];
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function optNonNegInt(o: Record<string, unknown>, k: string): number | null {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "number" || !Number.isInteger(v) || v < 0) {
    throw new SchemaValidationError(`${k} must be a non-negative integer or null`);
  }
  return v;
}

function parseRateTable(raw: unknown): Record<OpsModelFamily, OpsModelRate> {
  const o = asObj(raw, "rateTable");
  const out = {} as Record<OpsModelFamily, OpsModelRate>;
  for (const fam of MODEL_FAMILIES) {
    const r = asObj(o[fam], `rateTable.${fam}`);
    out[fam] = {
      inputPerM: reqFin(r, "inputPerM", 0),
      outputPerM: reqFin(r, "outputPerM", 0),
      cacheReadPerM: reqFin(r, "cacheReadPerM", 0),
    };
  }
  return out;
}

function parseModelSplitRow(raw: unknown): OpsModelSplitRow {
  const o = asObj(raw, "modelSplitRow");
  return {
    model: reqStr(o, "model"),
    modelFamily: reqEnum(o, "modelFamily", MODEL_FAMILIES),
    runs: reqInt(o, "runs", 0),
    okRuns: reqInt(o, "okRuns", 0),
    totalTokens: reqInt(o, "totalTokens", 0),
    estimatedUsd: reqFin(o, "estimatedUsd", 0),
  };
}

function parseAgentWindow(raw: unknown, label: string): OpsAgentWindowSummary {
  const o = asObj(raw, label);
  const kindsObj = asObj(o.byKind, `${label}.byKind`);
  const byKind = {} as Record<OpsAgentKind, number>;
  for (const k of AGENT_KINDS) byKind[k] = reqInt(kindsObj, k, 0);
  return {
    totalRuns: reqInt(o, "totalRuns", 0),
    okRuns: reqInt(o, "okRuns", 0),
    errorRuns: reqInt(o, "errorRuns", 0),
    successRatePct: optFin(o, "successRatePct", 0, 100),
    byKind,
    medianDurationSeconds: optFin(o, "medianDurationSeconds", 0),
    p95DurationSeconds: optFin(o, "p95DurationSeconds", 0),
    llmRuns: reqInt(o, "llmRuns", 0),
    fallbackRuns: reqInt(o, "fallbackRuns", 0),
    fallbackRatePct: optFin(o, "fallbackRatePct", 0, 100),
    modelSplit: asArr(o.modelSplit, `${label}.modelSplit`).map(parseModelSplitRow),
  };
}

function parseDailyTrendPoint(raw: unknown): OpsDailyTrendPoint {
  const o = asObj(raw, "dailyTrendPoint");
  const date = reqStr(o, "date");
  if (!ISO_DATE_RE.test(date)) throw new SchemaValidationError(`dailyTrend.date must match YYYY-MM-DD`);
  return {
    date,
    totalRuns: reqInt(o, "totalRuns", 0),
    okRuns: reqInt(o, "okRuns", 0),
    errorRuns: reqInt(o, "errorRuns", 0),
    issueRuns: reqInt(o, "issueRuns", 0),
    prRuns: reqInt(o, "prRuns", 0),
    shepherdRuns: reqInt(o, "shepherdRuns", 0),
    totalTokens: reqInt(o, "totalTokens", 0),
    estimatedUsd: reqFin(o, "estimatedUsd", 0),
  };
}

function parseRecentRun(raw: unknown): OpsRecentRun {
  const o = asObj(raw, "recentRun");
  if ("output" in o || "error" in o) {
    throw new SchemaValidationError("recentRun must not expose raw output or error fields");
  }
  return {
    timestamp: reqIso(o, "timestamp"),
    kind: reqEnum(o, "kind", AGENT_KINDS),
    number: reqInt(o, "number", 1),
    model: reqStr(o, "model"),
    modelFamily: reqEnum(o, "modelFamily", MODEL_FAMILIES),
    status: reqEnum(o, "status", ["ok", "error"] as const),
    action: optStr(o, "action"),
    durationSeconds: reqFin(o, "durationSeconds", 0),
    inputTokens: reqInt(o, "inputTokens", 0),
    outputTokens: reqInt(o, "outputTokens", 0),
    cacheReadTokens: reqInt(o, "cacheReadTokens", 0),
    totalTokens: reqInt(o, "totalTokens", 0),
    estimatedUsd: reqFin(o, "estimatedUsd", 0),
  };
}

function parseAgentThroughput(raw: unknown): OpsAgentThroughputPayload {
  const o = asObj(raw, "agentThroughput");
  const wObj = asObj(o.windows, "agentThroughput.windows");
  const windows = {} as Record<OpsWindowKey, OpsAgentWindowSummary>;
  for (const k of WINDOW_KEYS) windows[k] = parseAgentWindow(wObj[k], `agentThroughput.windows.${k}`);
  return {
    windows,
    dailyTrend30d: asArr(o.dailyTrend30d, "dailyTrend30d").map(parseDailyTrendPoint),
    recentRuns: asArr(o.recentRuns, "recentRuns").map(parseRecentRun),
  };
}

function parseSpendBucket(raw: unknown, label: string): OpsSpendBucket {
  const o = asObj(raw, label);
  return {
    runs: reqInt(o, "runs", 0),
    inputTokens: reqInt(o, "inputTokens", 0),
    outputTokens: reqInt(o, "outputTokens", 0),
    cacheReadTokens: reqInt(o, "cacheReadTokens", 0),
    totalTokens: reqInt(o, "totalTokens", 0),
    estimatedUsd: reqFin(o, "estimatedUsd", 0),
  };
}

function parseSpendWindow(raw: unknown, label: string): OpsSpendWindow {
  const o = asObj(raw, label);
  const wlObj = asObj(o.byWorkload, `${label}.byWorkload`);
  const famObj = asObj(o.byModelFamily, `${label}.byModelFamily`);
  const byWorkload = {} as Record<OpsWorkloadKey, OpsSpendBucket>;
  for (const k of WORKLOAD_KEYS) byWorkload[k] = parseSpendBucket(wlObj[k], `${label}.byWorkload.${k}`);
  const byModelFamily = {} as Record<OpsModelFamily, OpsSpendBucket>;
  for (const k of MODEL_FAMILIES) byModelFamily[k] = parseSpendBucket(famObj[k], `${label}.byModelFamily.${k}`);
  return {
    inputTokens: reqInt(o, "inputTokens", 0),
    outputTokens: reqInt(o, "outputTokens", 0),
    cacheReadTokens: reqInt(o, "cacheReadTokens", 0),
    totalTokens: reqInt(o, "totalTokens", 0),
    estimatedUsd: reqFin(o, "estimatedUsd", 0),
    byWorkload,
    byModelFamily,
  };
}

function parseQuota(raw: unknown): OpsQuotaPayload {
  const o = asObj(raw, "quota");
  return {
    available: reqBool(o, "available"),
    claudeWeeklyUsedPct: optFin(o, "claudeWeeklyUsedPct", 0, 100),
    claudeFiveHourUsedPct: optFin(o, "claudeFiveHourUsedPct", 0, 100),
    geminiWeeklyUsedPct: optFin(o, "geminiWeeklyUsedPct", 0, 100),
    geminiFiveHourUsedPct: optFin(o, "geminiFiveHourUsedPct", 0, 100),
  };
}

function parseSpendAndQuota(raw: unknown): OpsSpendAndQuotaPayload {
  const o = asObj(raw, "spendAndQuota");
  const wObj = asObj(o.windows, "spendAndQuota.windows");
  const windows = {} as Record<OpsWindowKey, OpsSpendWindow>;
  for (const k of WINDOW_KEYS) windows[k] = parseSpendWindow(wObj[k], `spendAndQuota.windows.${k}`);
  return { windows, quota: parseQuota(o.quota) };
}

function parseDeployRelease(raw: unknown): OpsDeployRelease {
  const o = asObj(raw, "autoDeploy.release");
  return {
    available: reqBool(o, "available"),
    releaseId: optStr(o, "releaseId"),
    sha: optStr(o, "sha"),
    shortSha: optStr(o, "shortSha"),
    deployedAtUtc: optStr(o, "deployedAtUtc"),
    unitCount: reqInt(o, "unitCount", 0),
  };
}

function parseWorkflowRunItem(raw: unknown): OpsWorkflowRunItem {
  const o = asObj(raw, "workflowRun");
  return {
    runId: reqInt(o, "runId", 1),
    status: reqStr(o, "status"),
    conclusion: optStr(o, "conclusion"),
    createdAt: reqIso(o, "createdAt"),
    durationSeconds: optNonNegInt(o, "durationSeconds"),
    event: reqStr(o, "event"),
    htmlUrl: reqStr(o, "htmlUrl", true),
  };
}

function parseAutoDeploy(raw: unknown): OpsAutoDeployPayload {
  const o = asObj(raw, "autoDeploy");
  return {
    release: parseDeployRelease(o.release),
    actionsAvailable: reqBool(o, "actionsAvailable"),
    passRate30dPct: optFin(o, "passRate30dPct", 0, 100),
    failureCount30d: reqInt(o, "failureCount30d", 0),
    recentDeploys: asArr(o.recentDeploys, "autoDeploy.recentDeploys").map(parseWorkflowRunItem),
  };
}

function parseWorkflowHealthItem(raw: unknown): OpsWorkflowHealthItem {
  const o = asObj(raw, "workflowHealthItem");
  const latestRunAt = optStr(o, "latestRunAt");
  if (latestRunAt !== null && Number.isNaN(Date.parse(latestRunAt))) {
    throw new SchemaValidationError("workflowHealth.latestRunAt must be a valid ISO timestamp");
  }
  return {
    workflowFile: reqStr(o, "workflowFile"),
    name: reqStr(o, "name"),
    available: reqBool(o, "available"),
    latestStatus: optStr(o, "latestStatus"),
    latestConclusion: optStr(o, "latestConclusion"),
    latestRunAt,
    latestDurationSeconds: optNonNegInt(o, "latestDurationSeconds"),
    runsCount: reqInt(o, "runsCount", 0),
    passRatePct: optFin(o, "passRatePct", 0, 100),
    htmlUrl: optStr(o, "htmlUrl"),
  };
}

function parseOptionalAlerts(raw: unknown): readonly string[] | undefined {
  if (raw === undefined || raw === null) return undefined;
  return asArr(raw, "alerts").map((item, idx) => {
    if (typeof item !== "string" || item.trim() === "") {
      throw new SchemaValidationError(`alerts[${idx}] must be a non-empty string`);
    }
    return item;
  });
}

export function parseOpsHarnessPayload(raw: unknown): OpsHarnessPayload {
  const o = asObj(raw, "ops_harness payload");
  const alerts = parseOptionalAlerts(o.alerts);
  return {
    schemaVersion: reqInt(o, "schemaVersion", 1),
    repository: reqStr(o, "repository"),
    spendBasis: reqEnum(o, "spendBasis", ["estimated_api_equivalent_usd"] as const),
    rateTableVersion: reqStr(o, "rateTableVersion"),
    rateTable: parseRateTable(o.rateTable),
    agentThroughput: parseAgentThroughput(o.agentThroughput),
    spendAndQuota: parseSpendAndQuota(o.spendAndQuota),
    autoDeploy: parseAutoDeploy(o.autoDeploy),
    workflowHealth: asArr(o.workflowHealth, "workflowHealth").map(parseWorkflowHealthItem),
    ...(o.healthStatus === undefined ? {} : { healthStatus: reqEnum(o, "healthStatus", OPS_HEALTH_STATUSES) }),
    ...(alerts === undefined ? {} : { alerts }),
  };
}
