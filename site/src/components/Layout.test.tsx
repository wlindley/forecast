import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { buildSystemHealthSummary } from "../state/triage";
import { makeManifest, makeManifestEntry } from "../testing/fixtures";
import { computeFreshness } from "./HealthRibbon";
import { Layout, formatRelativeAge } from "./Layout";

const NOW_MS = Date.parse("2026-12-08T04:15:00Z");
const MANIFEST = makeManifest({
  sections: [
    makeManifestEntry({ id: "active_model", category: "forecasting", title: "Active Forecaster", status: "ok" }),
    makeManifestEntry({ id: "pipeline_health", category: "pipeline", title: "Pipeline Health", status: "ok" }),
    makeManifestEntry({ id: "code_quality", category: "quality", title: "Code Quality", status: "ok" }),
    makeManifestEntry({ id: "ops_harness", category: "ops", title: "Ops & Harness", status: "ok" }),
  ],
});

describe("Layout, HealthRibbon, and freshness escalation", () => {
  it("formats relative age and escalates stale manifest ages cleanly", () => {
    expect(formatRelativeAge("2026-12-08T04:14:35Z", NOW_MS)).toBe("just now");
    expect(formatRelativeAge("2026-12-08T04:00:00Z", NOW_MS)).toBe("15m ago");
    expect(formatRelativeAge("2026-12-08T01:15:00Z", NOW_MS)).toBe("3h ago");
    expect(formatRelativeAge("2026-12-06T04:15:00Z", NOW_MS)).toBe("2d ago");

    expect(computeFreshness(MANIFEST, "ready", false, NOW_MS)).toMatchObject({ label: "Updated 15m ago", tone: "ok" });
    expect(computeFreshness(MANIFEST, "ready", true, NOW_MS)).toMatchObject({ label: "Offline — retrying", tone: "warn" });
    expect(computeFreshness(MANIFEST, "reloading", false, NOW_MS)).toMatchObject({ tone: "accent" });
    expect(computeFreshness(MANIFEST, "ready", false, Date.parse("2026-12-09T20:00:00Z")).tone).toBe("warn");
    expect(computeFreshness(MANIFEST, "ready", false, Date.parse("2026-12-11T10:00:00Z")).tone).toBe("err");
  });

  it("renders 4-view navigation, F/D/Q/O beacons, CC BY 4.0 footer, and touch-accessible exact UTC sheet", () => {
    const health = buildSystemHealthSummary(MANIFEST, {}, NOW_MS);
    const html = renderToStaticMarkup(
      <Layout
        manifest={MANIFEST}
        activeViewId="forecast"
        health={health}
        phase="ready"
        offline={false}
        nowMs={NOW_MS}
        timeZone="America/New_York"
        theme="light"
        healthSheetOpen={true}
        onToggleHealthSheet={() => {}}
        onOpenShortcuts={() => {}}
        onToggleTheme={() => {}}
        onNavigate={() => {}}
        onRefresh={() => {}}
      >
        <p>Main Body</p>
      </Layout>,
    );

    expect(html).toContain("Forecast");
    expect(html).toContain("Data");
    expect(html).toContain("Quality");
    expect(html).toContain("Ops");
    expect(html).toContain('data-beacon="F"');
    expect(html).toContain('data-beacon="D"');
    expect(html).toContain('data-beacon="Q"');
    expect(html).toContain('data-beacon="O"');
    expect(html).toContain("Updated 15m ago");
    expect(html).toContain("2026-12-08T04:00:00Z");
    expect(html).toContain("2026-12-07 23:00 EST");
    expect(html).toContain("CC BY 4.0");
    expect(html).toContain("HeatpumpMonitor.org");
    expect(html).toContain("Electricity Authority Te Mana Hiko");
    expect(html).toContain("Main Body");
    expect(html).not.toContain('data-mobile-alert-trigger="1"');
  });

  it("renders mobile alert trigger bar and breach styling when alerts are active", () => {
    const degradedManifest = makeManifest({
      sections: [
        makeManifestEntry({ id: "active_model", category: "forecasting", title: "Active Forecaster", status: "error", summary: "1w SLA breach" }),
      ],
    });
    const health = buildSystemHealthSummary(degradedManifest, {}, NOW_MS);
    const html = renderToStaticMarkup(
      <Layout
        manifest={degradedManifest}
        activeViewId="forecast"
        health={health}
        phase="ready"
        offline={false}
        nowMs={NOW_MS}
        timeZone="America/Los_Angeles"
        theme="dark"
        healthSheetOpen={false}
        onToggleHealthSheet={() => {}}
        onOpenShortcuts={() => {}}
        onToggleTheme={() => {}}
        onNavigate={() => {}}
        onRefresh={() => {}}
      >
        <p>Breach Body</p>
      </Layout>,
    );

    expect(html).toContain("health-pill breach");
    expect(html).toContain('data-mobile-alert-trigger="1"');
    expect(html).toContain("1 active alert");
    expect(html).toContain("Triage →");

    const opsHtml = renderToStaticMarkup(
      <Layout
        manifest={degradedManifest}
        activeViewId="ops"
        health={health}
        phase="ready"
        offline={false}
        nowMs={NOW_MS}
        timeZone="America/Los_Angeles"
        theme="dark"
        healthSheetOpen={false}
        onToggleHealthSheet={() => {}}
        onOpenShortcuts={() => {}}
        onToggleTheme={() => {}}
        onNavigate={() => {}}
        onRefresh={() => {}}
      >
        <p>Ops Body</p>
      </Layout>,
    );

    expect(opsHtml).toContain("health-pill breach");
    expect(opsHtml).not.toContain('data-mobile-alert-trigger="1"');
    expect(opsHtml).toContain("Ops Body");
  });
});
