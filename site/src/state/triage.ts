import type {
  ActiveModelPayload,
  CodeQualityPayload,
  CodeReviewPayload,
  ManifestEntry,
  SectionSnapshot,
  SiteManifest,
} from "../data/types";
import type { OpsHarnessPayload } from "../data/opsHarnessTypes";
import type { PipelineHealthPayload } from "../data/pipelineHealthTypes";
import {
  parseActiveModelPayload,
  parseCodeQualityPayload,
  parseCodeReviewPayload,
  parseOpsHarnessPayload,
  parsePipelineHealthPayload,
} from "../data/validators";
import type { ViewId } from "./viewRoutes";

export type DomainId = "forecast" | "data" | "quality" | "ops";
export type AlertSeverity = "ok" | "warn" | "err";

export interface DomainBeacon {
  readonly domain: DomainId;
  readonly code: "F" | "D" | "Q" | "O";
  readonly label: string;
  readonly severity: AlertSeverity;
  readonly alertCount: number;
  readonly summary: string;
}

export interface TriageAlert {
  readonly id: string;
  readonly domain: DomainId;
  readonly severity: "warn" | "err";
  readonly headline: string;
  readonly narrative: string;
  readonly metric: string;
  readonly observedAt: string;
  readonly targetView: ViewId;
  readonly targetQuery: Readonly<Record<string, string>>;
  readonly ctaLabel: string;
}

export interface TriageDigestEvent {
  readonly id: string;
  readonly domain: DomainId;
  readonly severity: AlertSeverity;
  readonly timestamp: string;
  readonly title: string;
  readonly detail: string;
  readonly targetView: ViewId;
  readonly targetQuery: Readonly<Record<string, string>>;
}

export interface SystemHealthSummary {
  readonly overallSeverity: AlertSeverity;
  readonly activeAlertCount: number;
  readonly errCount: number;
  readonly warnCount: number;
  readonly beacons: readonly DomainBeacon[];
  readonly alerts: readonly TriageAlert[];
  readonly digest: readonly TriageDigestEvent[];
  readonly generatedAt: string | null;
}

const DOMAIN_ORDER: readonly DomainId[] = ["forecast", "data", "quality", "ops"];
const FAILURE_CONCLUSIONS = new Set(["failure", "timed_out", "action_required"]);
const CLAUDE_QUOTA_WARN_PCT = 75;
const MANIFEST_WARN_AGE_MS = 36 * 3_600_000;
const MANIFEST_ERR_AGE_MS = 72 * 3_600_000;

const DOMAIN_META: Readonly<Record<DomainId, { readonly code: "F" | "D" | "Q" | "O"; readonly label: string }>> = {
  forecast: { code: "F", label: "Forecast" },
  data: { code: "D", label: "Data" },
  quality: { code: "Q", label: "Quality" },
  ops: { code: "O", label: "Ops" },
};

function safeParse<T>(snap: SectionSnapshot | undefined, parser: (raw: unknown) => T): T | null {
  if (!snap || snap.status === "pending") return null;
  try {
    return parser(snap.payload);
  } catch {
    return null;
  }
}

function sectionToDomain(sectionId: string): DomainId {
  if (sectionId === "active_model" || sectionId === "models") return "forecast";
  if (sectionId === "pipeline_health" || sectionId === "data_granularity") return "data";
  if (sectionId === "code_quality" || sectionId === "code_review") return "quality";
  return "ops";
}

function sectionTargetQuery(sectionId: string): Readonly<Record<string, string>> {
  if (sectionId === "models") return { ftab: "leaderboard" };
  if (sectionId === "pipeline_health") return { tab: "slas" };
  if (sectionId === "data_granularity") return { tab: "explorer" };
  if (sectionId === "code_review") return { tab: "bars" };
  if (sectionId === "code_quality") return { tab: "conformance" };
  if (sectionId === "ops_harness") return { tab: "spend" };
  return {};
}

function entrySeverity(entry: ManifestEntry | undefined): AlertSeverity {
  if (!entry) return "ok";
  if (entry.status === "error") return "err";
  if (entry.status === "stale") return "warn";
  return "ok";
}

function manifestFallbackAlerts(
  ids: readonly string[],
  domain: DomainId,
  ctaLabel: string,
  entries: ReadonlyMap<string, ManifestEntry>,
): TriageAlert[] {
  const out: TriageAlert[] = [];
  for (const id of ids) {
    const entry = entries.get(id);
    const sev = entrySeverity(entry);
    if (!entry || sev === "ok") continue;
    out.push({
      id: `manifest-${id}`,
      domain,
      severity: sev,
      headline: `${entry.title} status is ${entry.status}`,
      narrative: entry.summary || `Section ${entry.id} reported ${entry.status}.`,
      metric: entry.status.toUpperCase(),
      observedAt: entry.updatedAt,
      targetView: domain,
      targetQuery: sectionTargetQuery(id),
      ctaLabel,
    });
  }
  return out;
}

function horizonForecastAlerts(am: ActiveModelPayload): TriageAlert[] {
  const out: TriageAlert[] = [];
  for (const h of am.horizons ?? []) {
    if (h.status !== "error" && (h.coverage30dPct === null || h.coverage30dPct >= 99.9)) continue;
    const sev: "warn" | "err" = h.status === "error" || (h.coverage30dPct ?? 100) < 99.5 ? "err" : "warn";
    const covLabel = h.coverage30dPct === null ? "n/a" : `${h.coverage30dPct.toFixed(2)}%`;
    const denom = h.scoredSlots30d ? ` (${h.exceedances30d ?? 0}/${h.scoredSlots30d})` : "";
    out.push({
      id: `forecast-horizon-${h.slug}`,
      domain: "forecast",
      severity: sev,
      headline: `${h.label} q99.9 coverage below 99.9% SLA`,
      narrative: h.summary || `Active forecaster ${h.activeForecasterId ?? "none"} trailing 30d coverage is ${covLabel}.`,
      metric: `${covLabel}${denom}`,
      observedAt: h.generatedAt,
      targetView: "forecast",
      targetQuery: { horizon: h.slug },
      ctaLabel: `Inspect ${h.slug} Forecast`,
    });
  }
  return out;
}

function collectForecastAlerts(
  am: ActiveModelPayload | null,
  amSnap: SectionSnapshot | undefined,
  entries: ReadonlyMap<string, ManifestEntry>,
): TriageAlert[] {
  if (am?.horizons && am.horizons.length > 0) {
    const horizonAlerts = horizonForecastAlerts(am);
    return horizonAlerts.length > 0 ? horizonAlerts : manifestFallbackAlerts(["active_model", "models"], "forecast", "Open Forecast", entries);
  }
  const w30 = am?.blendedWindows?.["30d"];
  if (am && w30 && w30.coveragePct !== null && w30.coveragePct < 99.9) {
    const observedAt = amSnap?.generatedAt ?? entries.get("active_model")?.updatedAt ?? "";
    return [{
      id: "forecast-blended-30d",
      domain: "forecast",
      severity: w30.coveragePct < 99.5 ? "err" : "warn",
      headline: "Blended 30d q99.9 coverage below 99.9% SLA",
      narrative: `${w30.exceedanceCount} exceedances across ${w30.scoredSlots} scored slots in the trailing 30d window.`,
      metric: `${w30.coveragePct.toFixed(2)}% (${w30.exceedanceCount}/${w30.scoredSlots})`,
      observedAt,
      targetView: "forecast",
      targetQuery: { horizon: am.horizonSlug ?? "1h" },
      ctaLabel: "Inspect Forecast",
    }];
  }
  return manifestFallbackAlerts(["active_model", "models"], "forecast", "Open Forecast", entries);
}

function collectDataAlerts(
  ph: PipelineHealthPayload | null,
  phSnap: SectionSnapshot | undefined,
  entries: ReadonlyMap<string, ManifestEntry>,
): TriageAlert[] {
  if (!ph) return manifestFallbackAlerts(["pipeline_health"], "data", "Open Data SLAs", entries);
  const observedAt = phSnap?.generatedAt ?? entries.get("pipeline_health")?.updatedAt ?? "";
  const alerts: TriageAlert[] = [];
  for (const src of ph.sources) {
    if (src.healthStatus !== "stale" && src.healthStatus !== "warn") continue;
    const lagMin = src.lagSeconds === null ? "n/a" : `${Math.round(src.lagSeconds / 60)}m lag`;
    alerts.push({
      id: `data-source-${src.sourceId}`,
      domain: "data",
      severity: src.healthStatus === "stale" ? "err" : "warn",
      headline: `${src.displayName} feed is ${src.healthStatus}`,
      narrative: `30d completeness ${src.completeness["30d"].completenessPct.toFixed(1)}% · ${lagMin}.`,
      metric: `${src.healthStatus.toUpperCase()} · ${lagMin}`,
      observedAt,
      targetView: "data",
      targetQuery: { tab: "slas", feed: src.sourceId },
      ctaLabel: "Inspect Feed SLA",
    });
  }
  if (ph.backups.healthStatus === "stale" || ph.backups.healthStatus === "warn") {
    const ageHrs = ph.backups.latest ? `${Math.round(ph.backups.latest.ageSeconds / 3600)}h old` : "missing";
    alerts.push({
      id: "data-backups",
      domain: "data",
      severity: ph.backups.healthStatus === "stale" ? "err" : "warn",
      headline: `Parquet backups are ${ph.backups.healthStatus}`,
      narrative: `Latest backup snapshot is ${ageHrs}.`,
      metric: ageHrs,
      observedAt,
      targetView: "data",
      targetQuery: { tab: "slas", feed: "backup" },
      ctaLabel: "Inspect Backups",
    });
  }
  return alerts;
}

function collectCodeQualityPayloadAlerts(cq: CodeQualityPayload, cqTime: string): TriageAlert[] {
  const alerts: TriageAlert[] = [];
  if (!cq.conformance.passed || cq.conformance.newViolationCount > 0) {
    alerts.push({
      id: "quality-conformance",
      domain: "quality",
      severity: "err",
      headline: "CI architecture conformance ratchet failed",
      narrative: `${cq.conformance.newViolationCount} new violation(s); ${cq.conformance.overLimitFunctionCount} function(s) over ${cq.conformance.maxSlocLimit} SLOC.`,
      metric: `${cq.conformance.newViolationCount} new`,
      observedAt: cqTime,
      targetView: "quality",
      targetQuery: { tab: "conformance" },
      ctaLabel: "Inspect Conformance",
    });
  }
  if (cq.testSpeed.available && !cq.testSpeed.allPassed) {
    alerts.push({
      id: "quality-tests",
      domain: "quality",
      severity: "err",
      headline: "Automated test suite reported failures",
      narrative: `${cq.testSpeed.suites.filter((s) => !s.passed).length} test suite(s) failed during snapshot generation.`,
      metric: "FAIL",
      observedAt: cqTime,
      targetView: "quality",
      targetQuery: { tab: "conformance" },
      ctaLabel: "Inspect Tests",
    });
  }
  return alerts;
}

function collectQualityAlerts(
  cq: CodeQualityPayload | null,
  cr: CodeReviewPayload | null,
  entries: ReadonlyMap<string, ManifestEntry>,
): TriageAlert[] {
  const alerts = cq ? collectCodeQualityPayloadAlerts(cq, entries.get("code_quality")?.updatedAt ?? "") : [];
  const l1Module = cr?.modules.find((m) => Object.values(m.scores).some((s) => s.level === 1));
  if (l1Module) {
    alerts.push({
      id: `quality-bars-${l1Module.path}`,
      domain: "quality",
      severity: "warn",
      headline: `BARS Level 1 concern in ${l1Module.path}`,
      narrative: `Architectural review flagged at least one Level 1 dimension on ${l1Module.path}.`,
      metric: "BARS L1",
      observedAt: l1Module.evaluatedAt,
      targetView: "quality",
      targetQuery: { tab: "bars", module: l1Module.path },
      ctaLabel: "Inspect Module",
    });
  }
  return alerts.length > 0 ? alerts : manifestFallbackAlerts(["code_quality", "code_review"], "quality", "Open Quality", entries);
}

function collectOpsPayloadAlerts(ops: OpsHarnessPayload, opsTime: string): TriageAlert[] {
  const alerts: TriageAlert[] = [];
  for (const wf of ops.workflowHealth) {
    if (!wf.available || !wf.latestConclusion || !FAILURE_CONCLUSIONS.has(wf.latestConclusion)) continue;
    const rate = wf.passRatePct !== null ? `${wf.passRatePct.toFixed(0)}% pass rate` : "pass rate n/a";
    alerts.push({
      id: `ops-wf-${wf.workflowFile}`,
      domain: "ops",
      severity: "err",
      headline: `Workflow ${wf.name} latest run ${wf.latestConclusion}`,
      narrative: `${wf.workflowFile} failed on its latest recorded run (${rate}).`,
      metric: wf.latestConclusion.toUpperCase(),
      observedAt: wf.latestRunAt ?? opsTime,
      targetView: "ops",
      targetQuery: { tab: "spend", wf: wf.workflowFile },
      ctaLabel: "Inspect Workflow",
    });
  }
  const q = ops.spendAndQuota.quota;
  const weekly = q.claudeWeeklyUsedPct ?? 0;
  const fiveHour = q.claudeFiveHourUsedPct ?? 0;
  if (q.available && (weekly >= CLAUDE_QUOTA_WARN_PCT || fiveHour >= CLAUDE_QUOTA_WARN_PCT)) {
    const peak = Math.max(weekly, fiveHour);
    alerts.push({
      id: "ops-claude-quota",
      domain: "ops",
      severity: "warn",
      headline: `Claude quota at ${peak.toFixed(1)}% (pause threshold 75%)`,
      narrative: `Weekly ${weekly.toFixed(1)}% · 5-hour ${fiveHour.toFixed(1)}%. Automated reviews pause at 75%.`,
      metric: `${peak.toFixed(1)}%`,
      observedAt: opsTime,
      targetView: "ops",
      targetQuery: { tab: "spend" },
      ctaLabel: "Inspect Spend & Quota",
    });
  }
  return alerts;
}

function collectOpsAlerts(
  ops: OpsHarnessPayload | null,
  manifest: SiteManifest | null,
  entries: ReadonlyMap<string, ManifestEntry>,
  nowMs: number,
): TriageAlert[] {
  const opsTime = entries.get("ops_harness")?.updatedAt ?? manifest?.generatedAt ?? "";
  const alerts = ops
    ? collectOpsPayloadAlerts(ops, opsTime)
    : manifestFallbackAlerts(["ops_harness"], "ops", "Open Ops", entries);
  if (manifest) {
    const ageMs = Math.max(0, nowMs - Date.parse(manifest.generatedAt));
    if (ageMs >= MANIFEST_WARN_AGE_MS) {
      const hours = Math.round(ageMs / 3_600_000);
      alerts.push({
        id: "ops-manifest-stale",
        domain: "ops",
        severity: ageMs >= MANIFEST_ERR_AGE_MS ? "err" : "warn",
        headline: `Status bundle is stale (${hours}h since last publish)`,
        narrative: `Manifest generatedAt ${manifest.generatedAt} exceeds the 36h freshness threshold.`,
        metric: `${hours}h old`,
        observedAt: manifest.generatedAt,
        targetView: "ops",
        targetQuery: { tab: "spend" },
        ctaLabel: "Inspect Workflows",
      });
    }
  }
  return alerts;
}

function buildDigest(manifest: SiteManifest | null): readonly TriageDigestEvent[] {
  if (!manifest) return [];
  return [...manifest.sections]
    .sort((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt))
    .slice(0, 10)
    .map((entry) => {
      const domain = sectionToDomain(entry.id);
      return {
        id: `digest-${entry.id}`,
        domain,
        severity: entrySeverity(entry),
        timestamp: entry.updatedAt,
        title: entry.title,
        detail: entry.summary || `Status: ${entry.status}`,
        targetView: domain,
        targetQuery: sectionTargetQuery(entry.id),
      };
    });
}

function buildBeacons(
  alerts: readonly TriageAlert[],
  manifest: SiteManifest | null,
): readonly DomainBeacon[] {
  return DOMAIN_ORDER.map((domain) => {
    const meta = DOMAIN_META[domain];
    const domainAlerts = alerts.filter((a) => a.domain === domain);
    const hasErr = domainAlerts.some((a) => a.severity === "err");
    const hasWarn = domainAlerts.some((a) => a.severity === "warn");
    const severity: AlertSeverity = hasErr ? "err" : hasWarn ? "warn" : "ok";
    const fallbackSummary = manifest
      ? manifest.sections.find((s) => sectionToDomain(s.id) === domain)?.summary || "Nominal"
      : "Loading";
    return {
      domain,
      code: meta.code,
      label: meta.label,
      severity,
      alertCount: domainAlerts.length,
      summary: domainAlerts.length > 0 ? domainAlerts[0].headline : fallbackSummary,
    };
  });
}

export function buildSystemHealthSummary(
  manifest: SiteManifest | null,
  sections: Readonly<Record<string, SectionSnapshot>>,
  nowMs: number,
): SystemHealthSummary {
  const entries = new Map<string, ManifestEntry>((manifest?.sections ?? []).map((e) => [e.id, e]));
  const am = safeParse(sections.active_model, parseActiveModelPayload);
  const ph = safeParse(sections.pipeline_health, parsePipelineHealthPayload);
  const cq = safeParse(sections.code_quality, parseCodeQualityPayload);
  const cr = safeParse(sections.code_review, parseCodeReviewPayload);
  const ops = safeParse(sections.ops_harness, parseOpsHarnessPayload);

  const alerts = [
    ...collectForecastAlerts(am, sections.active_model, entries),
    ...collectDataAlerts(ph, sections.pipeline_health, entries),
    ...collectQualityAlerts(cq, cr, entries),
    ...collectOpsAlerts(ops, manifest, entries, nowMs),
  ].sort((a, b) => {
    if (a.severity !== b.severity) return a.severity === "err" ? -1 : 1;
    const domDiff = DOMAIN_ORDER.indexOf(a.domain) - DOMAIN_ORDER.indexOf(b.domain);
    return domDiff !== 0 ? domDiff : a.id.localeCompare(b.id);
  });

  const errCount = alerts.filter((a) => a.severity === "err").length;
  const warnCount = alerts.filter((a) => a.severity === "warn").length;
  const overallSeverity: AlertSeverity = errCount > 0 ? "err" : warnCount > 0 ? "warn" : "ok";

  return {
    overallSeverity,
    activeAlertCount: alerts.length,
    errCount,
    warnCount,
    beacons: buildBeacons(alerts, manifest),
    alerts,
    digest: buildDigest(manifest),
    generatedAt: manifest?.generatedAt ?? null,
  };
}
