import type {
  OpsAgentWindowSummary,
  OpsModelFamily,
  OpsSpendWindow,
  OpsWindowKey,
  OpsWorkflowHealthItem,
  OpsWorkflowRunItem,
  OpsWorkloadKey,
} from "../../data/opsHarnessTypes";
import type { DomainId, TriageAlert } from "../../state/triage";

export type OpsTabId = "triage" | "spend";
export type TriageDomainFilter = "all" | DomainId;

export const CLAUDE_PAUSE_CAP_PCT = 75;
export const OPS_WINDOWS: readonly OpsWindowKey[] = ["7d", "30d", "mtd"];
export const OPS_WINDOW_LABELS: Readonly<Record<OpsWindowKey, string>> = { "7d": "7d", "30d": "30d", mtd: "MTD" };
export const FAMILY_ORDER: readonly OpsModelFamily[] = ["opus", "sonnet", "haiku", "gemini", "other"];
export const WORKLOAD_ORDER: readonly OpsWorkloadKey[] = ["issue_agent", "shepherd", "code_review"];
export const WORKLOAD_LABELS: Readonly<Record<OpsWorkloadKey, string>> = {
  issue_agent: "Issue Agent",
  shepherd: "PR Shepherd",
  code_review: "Code Review",
};

const FAILURE_CONCLUSIONS = new Set(["failure", "timed_out", "action_required"]);

export function resolveOpsTab(query: Readonly<Record<string, string>>): OpsTabId {
  return query.tab === "spend" ? "spend" : "triage";
}

export function resolveTriageDomain(raw: string | undefined): TriageDomainFilter {
  if (raw === "forecast" || raw === "data" || raw === "quality" || raw === "ops") return raw;
  return "all";
}

export function resolveOpsWindow(query: Readonly<Record<string, string>>): OpsWindowKey {
  const raw = query.window ?? query.owin;
  if (raw === "30d" || raw === "mtd") return raw;
  return "7d";
}

export function formatOpsDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = Math.round(seconds % 60);
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
}

export function formatOpsTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

export function isWorkflowFailing(wf: OpsWorkflowHealthItem): boolean {
  return wf.available && wf.latestConclusion !== null && FAILURE_CONCLUSIONS.has(wf.latestConclusion);
}

export function conclusionPillClass(conclusion: string | null, status: string | null): string {
  if (conclusion === "success" || status === "ok") return "pill pill--ok";
  if ((conclusion !== null && FAILURE_CONCLUSIONS.has(conclusion)) || status === "error") return "pill pill--err";
  if (conclusion === "cancelled" || status === "in_progress" || status === "queued") return "pill pill--warn";
  return "pill pill--muted";
}

export interface UnifiedFamilyRow {
  readonly family: OpsModelFamily;
  readonly runs: number;
  readonly totalTokens: number;
  readonly cacheReadTokens: number;
  readonly estimatedUsd: number;
  readonly models: readonly string[];
}

export function buildUnifiedFamilyRows(
  spend: OpsSpendWindow,
  agent: OpsAgentWindowSummary,
): readonly UnifiedFamilyRow[] {
  const modelsByFamily = new Map<OpsModelFamily, string[]>();
  for (const row of agent.modelSplit) {
    const list = modelsByFamily.get(row.modelFamily) ?? [];
    if (!list.includes(row.model)) list.push(row.model);
    modelsByFamily.set(row.modelFamily, list);
  }
  return FAMILY_ORDER.map((family) => {
    const bucket = spend.byModelFamily[family];
    return {
      family,
      runs: bucket.runs,
      totalTokens: bucket.totalTokens,
      cacheReadTokens: bucket.cacheReadTokens,
      estimatedUsd: bucket.estimatedUsd,
      models: modelsByFamily.get(family) ?? [],
    };
  }).filter((row) => row.runs > 0 || row.totalTokens > 0 || row.estimatedUsd > 0);
}

export function causalContextForAlert(alert: TriageAlert): string {
  if (alert.domain === "forecast") {
    return "Coverage breaches below 99.9% often correlate with upstream feed staleness or sudden load regime ramps. Inspect the affected horizon and check upstream Data SLAs.";
  }
  if (alert.domain === "data") {
    return "Stale upstream telemetry or delayed backups can degrade downstream multi-horizon forecast accuracy and abstain rates.";
  }
  if (alert.domain === "quality") {
    return "Conformance ratchet regressions block CI on main, while BARS Level 1 findings highlight architectural risk in high-churn modules.";
  }
  return "Workflow failures or Claude quota reaching the 75% pause cap can delay nightly status snapshots and advisory architectural reviews.";
}

export type OpsInspectSelection =
  | { readonly kind: "workflow"; readonly wf: OpsWorkflowHealthItem }
  | { readonly kind: "deploy"; readonly run: OpsWorkflowRunItem };
