/**
 * Immutable TypeScript domain types for the `ops_harness` status section.
 *
 * User docs:
 *   Import these interfaces via `./types` when validating or rendering
 *   `data/sections/ops_harness.json`.
 *
 * Maintainer docs:
 *   Leaf type module (zero runtime imports). Mirrors `status_page/ops_harness.py`
 *   schema v1 strictly; excludes GCP billing, VM internals, and raw agent outputs.
 */
export type OpsWindowKey = "7d" | "30d" | "mtd";
export type OpsAgentKind = "issue" | "pr" | "shepherd";
export type OpsWorkloadKey = "issue_agent" | "shepherd" | "code_review";
export type OpsModelFamily = "opus" | "sonnet" | "haiku" | "gemini" | "other";

export interface OpsModelRate {
  readonly inputPerM: number;
  readonly outputPerM: number;
  readonly cacheReadPerM: number;
}

export interface OpsModelSplitRow {
  readonly model: string;
  readonly modelFamily: OpsModelFamily;
  readonly runs: number;
  readonly okRuns: number;
  readonly totalTokens: number;
  readonly estimatedUsd: number;
}

export interface OpsAgentWindowSummary {
  readonly totalRuns: number;
  readonly okRuns: number;
  readonly errorRuns: number;
  readonly successRatePct: number | null;
  readonly byKind: Readonly<Record<OpsAgentKind, number>>;
  readonly medianDurationSeconds: number | null;
  readonly p95DurationSeconds: number | null;
  readonly llmRuns: number;
  readonly fallbackRuns: number;
  readonly fallbackRatePct: number | null;
  readonly modelSplit: readonly OpsModelSplitRow[];
}

export interface OpsDailyTrendPoint {
  readonly date: string;
  readonly totalRuns: number;
  readonly okRuns: number;
  readonly errorRuns: number;
  readonly issueRuns: number;
  readonly prRuns: number;
  readonly shepherdRuns: number;
  readonly totalTokens: number;
  readonly estimatedUsd: number;
}

export interface OpsRecentRun {
  readonly timestamp: string;
  readonly kind: OpsAgentKind;
  readonly number: number;
  readonly model: string;
  readonly modelFamily: OpsModelFamily;
  readonly status: "ok" | "error";
  readonly action: string | null;
  readonly durationSeconds: number;
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly cacheReadTokens: number;
  readonly totalTokens: number;
  readonly estimatedUsd: number;
}

export interface OpsAgentThroughputPayload {
  readonly windows: Readonly<Record<OpsWindowKey, OpsAgentWindowSummary>>;
  readonly dailyTrend30d: readonly OpsDailyTrendPoint[];
  readonly recentRuns: readonly OpsRecentRun[];
}

export interface OpsSpendBucket {
  readonly runs: number;
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly cacheReadTokens: number;
  readonly totalTokens: number;
  readonly estimatedUsd: number;
}

export interface OpsSpendWindow {
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly cacheReadTokens: number;
  readonly totalTokens: number;
  readonly estimatedUsd: number;
  readonly byWorkload: Readonly<Record<OpsWorkloadKey, OpsSpendBucket>>;
  readonly byModelFamily: Readonly<Record<OpsModelFamily, OpsSpendBucket>>;
}

export interface OpsQuotaPayload {
  readonly available: boolean;
  readonly claudeWeeklyUsedPct: number | null;
  readonly claudeFiveHourUsedPct: number | null;
  readonly geminiWeeklyUsedPct: number | null;
  readonly geminiFiveHourUsedPct: number | null;
}

export interface OpsSpendAndQuotaPayload {
  readonly windows: Readonly<Record<OpsWindowKey, OpsSpendWindow>>;
  readonly quota: OpsQuotaPayload;
}

export interface OpsDeployRelease {
  readonly available: boolean;
  readonly releaseId: string | null;
  readonly sha: string | null;
  readonly shortSha: string | null;
  readonly deployedAtUtc: string | null;
  readonly unitCount: number;
}

export interface OpsWorkflowRunItem {
  readonly runId: number;
  readonly status: string;
  readonly conclusion: string | null;
  readonly createdAt: string;
  readonly durationSeconds: number | null;
  readonly event: string;
  readonly htmlUrl: string;
}

export interface OpsAutoDeployPayload {
  readonly release: OpsDeployRelease;
  readonly actionsAvailable: boolean;
  readonly passRate30dPct: number | null;
  readonly failureCount30d: number;
  readonly recentDeploys: readonly OpsWorkflowRunItem[];
}

export interface OpsWorkflowHealthItem {
  readonly workflowFile: string;
  readonly name: string;
  readonly available: boolean;
  readonly latestStatus: string | null;
  readonly latestConclusion: string | null;
  readonly latestRunAt: string | null;
  readonly latestDurationSeconds: number | null;
  readonly runsCount: number;
  readonly passRatePct: number | null;
  readonly htmlUrl: string | null;
}

export interface OpsHarnessPayload {
  readonly schemaVersion: number;
  readonly repository: string;
  readonly spendBasis: "estimated_api_equivalent_usd";
  readonly rateTableVersion: string;
  readonly rateTable: Readonly<Record<OpsModelFamily, OpsModelRate>>;
  readonly agentThroughput: OpsAgentThroughputPayload;
  readonly spendAndQuota: OpsSpendAndQuotaPayload;
  readonly autoDeploy: OpsAutoDeployPayload;
  readonly workflowHealth: readonly OpsWorkflowHealthItem[];
}
