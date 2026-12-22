import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  CLAUDE_PAUSE_CAP_PCT,
  buildUnifiedFamilyRows,
  resolveOpsWindow,
} from "../components/ops/opsModels";
import { makeSampleOpsHarnessPayload } from "../data/opsHarnessValidator.test";
import { parseOpsHarnessPayload } from "../data/validators";
import { buildSystemHealthSummary } from "../state/triage";
import { makeManifest, makeManifestEntry, makeSectionSnapshot } from "../testing/fixtures";
import { OpsPage } from "./OpsPage";
import type { ViewPageProps } from "./pageProps";

function makeOpsProps(overrides: Partial<ViewPageProps> = {}, opsPayload?: Record<string, unknown>): ViewPageProps {
  const manifest = makeManifest({
    gitShortSha: "abc9876",
    trigger: "schedule",
    sections: [
      makeManifestEntry({ id: "ops_harness", category: "ops", title: "Ops & Harness" }),
      makeManifestEntry({ id: "overview", category: "overview", title: "System Overview" }),
    ],
  });
  const nowMs = Date.parse("2026-12-08T04:15:00Z");
  const sections = overrides.sections ?? {
    ops_harness: makeSectionSnapshot({
      sectionId: "ops_harness", category: "ops", title: "Ops & Harness",
      payload: opsPayload ?? makeSampleOpsHarnessPayload(),
    }),
    overview: makeSectionSnapshot({
      sectionId: "overview", category: "overview", title: "System Overview",
      history: [
        { pointId: "b1", timestamp: "2026-12-07T04:00:00Z", metrics: { gitShortSha: "def1111", trigger: "push", appVersion: "v1.0" } },
        { pointId: "b2", timestamp: "2026-12-08T04:00:00Z", metrics: { gitShortSha: "abc9876", trigger: "schedule", appVersion: "v1.1" } },
      ],
    }),
  };
  return {
    manifest,
    sections,
    traces: {},
    health: overrides.health ?? buildSystemHealthSummary(manifest, sections, nowMs),
    query: {},
    nowMs,
    timeZone: "UTC",
    onNavigate: () => {},
    onQueryChange: () => {},
    onLoadCompanion: () => {},
    onLoadTrace: () => {},
    ...overrides,
  };
}

describe("OpsPage & opsModels", () => {
  it("renders Triage mode nominal confirmation banner and operational digest when all 4 domains are healthy", () => {
    const html = renderToStaticMarkup(<OpsPage {...makeOpsProps({ query: { tab: "triage" } })} />);
    expect(html).toContain('data-view-page="ops"');
    expect(html).toContain('data-triage-nominal="1"');
    expect(html).toContain("All 4 domains nominal");
    expect(html).toContain("System Pulse · 4 Domains");
    expect(html).toContain("Operational Digest");
    expect(html).toContain("Triage Dossier");
  });

  it("renders Triage mode breach cards, domain filtering, and causal cross-links when alerts exist", () => {
    const base = makeSampleOpsHarnessPayload();
    const stressed = {
      ...base,
      spendAndQuota: {
        ...(base.spendAndQuota as Record<string, unknown>),
        quota: { available: true, claudeWeeklyUsedPct: 78.4, claudeFiveHourUsedPct: 20.0, geminiWeeklyUsedPct: 11.0, geminiFiveHourUsedPct: 2.0 },
      },
      workflowHealth: [
        {
          workflowFile: "status-page.yml", name: "Status Page", available: true,
          latestStatus: "completed", latestConclusion: "failure", latestRunAt: "2026-12-08T03:50:00Z",
          latestDurationSeconds: 95, runsCount: 20, passRatePct: 90.0, htmlUrl: "https://github.com/wlindley/forecast/actions/runs/1",
        },
      ],
    };
    const allHtml = renderToStaticMarkup(<OpsPage {...makeOpsProps({ query: { tab: "triage" } }, stressed)} />);
    expect(allHtml).toContain("Triage (2)");
    expect(allHtml).toContain('data-triage-alert="ops-wf-status-page.yml"');
    expect(allHtml).toContain('data-triage-alert="ops-claude-quota"');
    expect(allHtml).toContain("Causal Cross-Domain Context");
    expect(allHtml).toContain("Inspect Workflow");

    const filteredHtml = renderToStaticMarkup(<OpsPage {...makeOpsProps({ query: { tab: "triage", domain: "data" } }, stressed)} />);
    expect(filteredHtml).toContain("No active alerts in this domain filter");
  });

  it("renders Ops & Spend mode with 75% pause cap bullet, Est. API-Equiv. $, synced charts, unified family table, and Build History", () => {
    expect(resolveOpsWindow({ window: "30d" })).toBe("30d");
    expect(resolveOpsWindow({ owin: "mtd" })).toBe("mtd");
    expect(resolveOpsWindow({})).toBe("7d");

    const parsed = parseOpsHarnessPayload(makeSampleOpsHarnessPayload());
    const families = buildUnifiedFamilyRows(parsed.spendAndQuota.windows["7d"], parsed.agentThroughput.windows["7d"]);
    expect(families.some((f) => f.family === "opus" && f.models.includes("claude-opus-5-5-medium"))).toBe(true);
    expect(families.some((f) => f.family === "haiku")).toBe(false);

    const html = renderToStaticMarkup(<OpsPage {...makeOpsProps({ query: { tab: "spend", window: "30d" } })} />);
    expect(html).toContain("Claude Weekly Quota");
    expect(html).toContain(`left:${CLAUDE_PAUSE_CAP_PCT}%`);
    expect(html).toContain("75% pause cap");
    expect(html).toContain("Est. API-Equiv. $");
    expect(html).toContain("not GCP billing");
    expect(html).toContain('data-synced-ops-charts="1"');
    expect(html).toContain("KPI above also includes Code Review");
    expect(html).toContain("Unified Model Family Spend (30d)");
    expect(html).toContain("Core Workflows");
    expect(html).toContain("Recent Auto-Deploys");
    expect(html).toContain("Workflow &amp; Deploy Inspector");
    expect(html).toContain("Recent Build History &amp; Commit Metadata");
    expect(html).toContain("abc9876");
    expect(html).toContain("def1111");
  });

  it("escalates Claude quota tile when weekly quota hits >= 75% and handles pending Ops snapshot gracefully", () => {
    const base = makeSampleOpsHarnessPayload();
    const capped = {
      ...base,
      spendAndQuota: {
        ...(base.spendAndQuota as Record<string, unknown>),
        quota: { available: true, claudeWeeklyUsedPct: 76.2, claudeFiveHourUsedPct: 40.0, geminiWeeklyUsedPct: 12.0, geminiFiveHourUsedPct: 3.0 },
      },
    };
    const html = renderToStaticMarkup(<OpsPage {...makeOpsProps({ query: { tab: "spend" } }, capped)} />);
    expect(html).toContain("▲ ≥75% Cap");
    expect(html).toContain("76.2%");

    const pendingHtml = renderToStaticMarkup(<OpsPage {...makeOpsProps({ sections: {}, query: { tab: "spend" } })} />);
    expect(pendingHtml).toContain("Awaiting first Ops &amp; Harness snapshot");
  });

  it("renders Triage cards as articles with sibling buttons (zero nested buttons) and keeps Model Family rows non-clickable", () => {
    const base = makeSampleOpsHarnessPayload();
    const stressed = {
      ...base,
      spendAndQuota: {
        ...(base.spendAndQuota as Record<string, unknown>),
        quota: { available: true, claudeWeeklyUsedPct: 78.4, claudeFiveHourUsedPct: 20.0, geminiWeeklyUsedPct: 11.0, geminiFiveHourUsedPct: 2.0 },
      },
    };
    const triageHtml = renderToStaticMarkup(<OpsPage {...makeOpsProps({ query: { tab: "triage" } }, stressed)} />);
    expect(triageHtml).toContain('<article class="triage-card');
    expect(triageHtml).toContain('class="triage-card-body"');
    expect(triageHtml).not.toMatch(/<button\b[^>]*>(?:(?!<\/button>).)*<button\b/s);
    expect(triageHtml).not.toContain('role="button"');
    expect(triageHtml).toContain('class="tier3-chev mono" aria-hidden="true">▾</span>');

    const spendHtml = renderToStaticMarkup(<OpsPage {...makeOpsProps({ query: { tab: "spend" } }, stressed)} />);
    expect(spendHtml).toContain('class="desktop-only" data-desktop-triage-strip="1"');
    expect(spendHtml).toContain('<table class="qtable compact-mobile">');
    expect(spendHtml).toContain('<th class="r">Est. API $</th>');
    expect(spendHtml).toContain("Estimated API-Equivalent $");
    const familyTable = spendHtml.match(/<table class="qtable compact-mobile">[\s\S]*?<\/table>/)?.[0] ?? "";
    expect(familyTable).toContain("opus");
    expect(familyTable).not.toContain("is-clickable");
    expect(spendHtml).toContain('<span class="tier3-chev" aria-hidden="true">▾</span>');
  });
});
