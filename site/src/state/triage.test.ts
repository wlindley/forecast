import { describe, expect, it } from "vitest";
import { makeSampleActiveModelPayload } from "../data/activeModelValidator.test";
import { makeSampleCodeQualityPayload } from "../data/codeQualityValidator.test";
import { makeSampleOpsHarnessPayload } from "../data/opsHarnessValidator.test";
import { makeSamplePipelineHealthPayload } from "../data/pipelineHealthValidator.test";
import { makeManifest, makeManifestEntry, makeSectionSnapshot } from "../testing/fixtures";
import { buildSystemHealthSummary } from "./triage";

const NOW_MS = Date.parse("2026-12-08T04:15:00Z");

describe("buildSystemHealthSummary", () => {
  it("returns nominal F/D/Q/O beacons when manifest is missing or all domains are healthy", () => {
    const empty = buildSystemHealthSummary(null, {}, NOW_MS);
    expect(empty.overallSeverity).toBe("ok");
    expect(empty.activeAlertCount).toBe(0);
    expect(empty.beacons.map((b) => b.code)).toEqual(["F", "D", "Q", "O"]);

    const manifest = makeManifest({
      sections: [
        makeManifestEntry({ id: "active_model", category: "forecasting", title: "Active Forecaster", status: "ok" }),
        makeManifestEntry({ id: "pipeline_health", category: "pipeline", title: "Pipeline Health", status: "ok" }),
        makeManifestEntry({ id: "code_quality", category: "quality", title: "Code Quality", status: "ok" }),
        makeManifestEntry({ id: "ops_harness", category: "ops", title: "Ops & Harness", status: "ok" }),
      ],
    });
    const nominal = buildSystemHealthSummary(manifest, {}, NOW_MS);
    expect(nominal.overallSeverity).toBe("ok");
    expect(nominal.activeAlertCount).toBe(0);
    expect(nominal.digest).toHaveLength(4);
  });

  it("extracts and sorts severity-ordered cross-domain alerts from loaded payloads", () => {
    const manifest = makeManifest({
      sections: [
        makeManifestEntry({ id: "active_model", category: "forecasting", title: "Active Forecaster", status: "ok" }),
        makeManifestEntry({ id: "pipeline_health", category: "pipeline", title: "Pipeline Health", status: "stale" }),
        makeManifestEntry({ id: "code_quality", category: "quality", title: "Code Quality", status: "error" }),
        makeManifestEntry({ id: "ops_harness", category: "ops", title: "Ops & Harness", status: "stale" }),
      ],
    });

    const amPayload = makeSampleActiveModelPayload({
      horizons: [
        {
          slug: "1w", horizonSeconds: 604800, label: "1 Week", sectionId: "active_model_1w",
          dataPath: "data/sections/active_model_1w.json", status: "ok", generatedAt: "2026-12-08T04:00:00Z",
          summary: "1w breach", activeForecasterId: "quantile-v2@2", coverage30dPct: 99.2,
          normalizedPinball30dPct: 0.08, exceedances30d: 18, scoredSlots30d: 8640,
        },
      ],
    });

    const phPayload = makeSamplePipelineHealthPayload();
    ((phPayload.sources as Record<string, unknown>[])[0]).healthStatus = "warn";

    const cqPayload = makeSampleCodeQualityPayload();
    const cqConf = cqPayload.conformance as Record<string, unknown>;
    cqConf.passed = false;
    cqConf.newViolationCount = 2;

    const opsPayload = makeSampleOpsHarnessPayload();
    ((opsPayload.spendAndQuota as Record<string, unknown>).quota as Record<string, unknown>).claudeWeeklyUsedPct = 78.5;
    ((opsPayload.workflowHealth as Record<string, unknown>[])[0]).latestConclusion = "failure";

    const summary = buildSystemHealthSummary(
      manifest,
      {
        active_model: makeSectionSnapshot({ sectionId: "active_model", category: "forecasting", payload: amPayload }),
        pipeline_health: makeSectionSnapshot({ sectionId: "pipeline_health", category: "pipeline", payload: phPayload }),
        code_quality: makeSectionSnapshot({ sectionId: "code_quality", category: "quality", payload: cqPayload }),
        ops_harness: makeSectionSnapshot({ sectionId: "ops_harness", category: "ops", payload: opsPayload }),
      },
      NOW_MS,
    );

    expect(summary.overallSeverity).toBe("err");
    expect(summary.errCount).toBeGreaterThanOrEqual(3);
    expect(summary.warnCount).toBeGreaterThanOrEqual(2);
    expect(summary.alerts[0].severity).toBe("err");
    expect(summary.alerts[summary.alerts.length - 1].severity).toBe("warn");
    expect(summary.alerts.some((a) => a.targetView === "forecast" && a.targetQuery.horizon === "1w")).toBe(true);
    expect(summary.alerts.some((a) => a.domain === "ops" && a.id === "ops-claude-quota")).toBe(true);
    expect(summary.beacons.find((b) => b.code === "F")?.severity).toBe("err");
    expect(summary.beacons.find((b) => b.code === "D")?.severity).toBe("warn");
    expect(summary.beacons.find((b) => b.code === "Q")?.severity).toBe("err");
    expect(summary.beacons.find((b) => b.code === "O")?.severity).toBe("err");
  });

  it("escalates stale manifest age beyond 36h and 72h", () => {
    const manifest = makeManifest({ generatedAt: "2026-12-06T00:00:00Z" });
    const warnAge = buildSystemHealthSummary(manifest, {}, Date.parse("2026-12-07T18:00:00Z"));
    expect(warnAge.alerts.some((a) => a.id === "ops-manifest-stale" && a.severity === "warn")).toBe(true);

    const errAge = buildSystemHealthSummary(manifest, {}, Date.parse("2026-12-10T00:00:00Z"));
    expect(errAge.alerts.some((a) => a.id === "ops-manifest-stale" && a.severity === "err")).toBe(true);
  });
});
