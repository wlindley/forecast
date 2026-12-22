import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  parseActiveModelPayload,
  parseCodeQualityPayload,
  parseCodeReviewPayload,
  parseManifest,
  parseModelsPayload,
  parseOpsHarnessPayload,
  parseOverviewPayload,
  parsePipelineHealthPayload,
  parseSectionSnapshot,
} from "./validators";

const CONTRACT_DIR = process.env.STATUS_PAGE_CONTRACT_DIR;

describe("Python-to-TypeScript status_page JSON contract", () => {
  it.skipIf(!CONTRACT_DIR)("parses a live bundle emitted by `python3 -m status_page build`", () => {
    const contractDir = CONTRACT_DIR as string;
    const rawManifest = JSON.parse(readFileSync(join(contractDir, "data/manifest.json"), "utf8"));
    const manifest = parseManifest(rawManifest);
    expect(manifest.sections.length).toBeGreaterThanOrEqual(1);

    let seenActiveModel = false;
    let seenModels = false;
    let seenPipelineHealth = false;
    let seenOpsHarness = false;
    for (const entry of manifest.sections) {
      const rawSnap = JSON.parse(readFileSync(join(contractDir, entry.dataPath), "utf8"));
      const snap = parseSectionSnapshot(rawSnap);
      expect(snap.sectionId).toBe(entry.id);
      if (entry.id === "overview") {
        const overview = parseOverviewPayload(snap.payload);
        expect(overview.sections.length).toBe(manifest.sections.length);
      }
      if (entry.id === "active_model" && snap.status !== "pending") {
        seenActiveModel = true;
        const am = parseActiveModelPayload(snap.payload);
        expect(am.timezone).toBe("America/Los_Angeles");
        expect(am.activeForecaster?.forecasterId).toBe("persistence@1");
        expect(am.timeline.length).toBeGreaterThanOrEqual(1);
        expect(am.series).toHaveLength(15);
        expect(am.series[0].detail24h.length).toBeGreaterThan(0);
        expect(am.series[0].hourly30d.length).toBeGreaterThan(0);
        expect(am.series[0].windows["30d"].scoredSlots).toBeGreaterThan(0);
        if (am.headroom30d !== undefined) {
          expect(Array.isArray(am.headroom30d)).toBe(true);
        }
      }
      if (entry.id === "models" && snap.status !== "pending") {
        seenModels = true;
        const modelsRawText = readFileSync(join(contractDir, entry.dataPath), "utf8");
        expect(modelsRawText).not.toContain("gs://");
        const models = parseModelsPayload(snap.payload);
        expect(models.schemaVersion).toBe(1);
        expect(models.timezone).toBe("America/Los_Angeles");
        expect(models.latestRun.runId).toBe("ci-mc-1");
        expect(models.latestRun.mode).toBe("monte_carlo");
        expect(models.leaderboard.length).toBeGreaterThanOrEqual(1);
        expect(models.traces.length).toBeGreaterThanOrEqual(1);
        expect(models.traces[0].detailTail.length).toBeGreaterThan(0);
        expect(models.traces[0].hourly.length).toBeGreaterThan(0);
        expect(models.monteCarloDistributions.length).toBeGreaterThanOrEqual(1);
        expect(models.recentRuns.map((r) => r.runId)).toEqual(["ci-mc-1", "ci-verify-1"]);
      }
      if (entry.id === "pipeline_health" && snap.status !== "pending") {
        seenPipelineHealth = true;
        const ph = parsePipelineHealthPayload(snap.payload);
        expect(ph.schemaVersion).toBe(1);
        expect(ph.sources.length).toBeGreaterThanOrEqual(2);
        expect(ph.dailyCompleteness30d.length).toBeGreaterThanOrEqual(2);
        expect(ph.backups.latest?.manifestSha256Prefix).toHaveLength(12);
      }
      if (entry.id === "code_quality") {
        const cq = parseCodeQualityPayload(snap.payload);
        expect(cq.repository).toBe("wlindley/forecast");
        expect(cq.moduleDag.packages.length).toBeGreaterThanOrEqual(1);
        expect(cq.toolVersions.versionTag.length).toBeGreaterThan(0);
        expect(cq.mutation?.available).toBe(true);
        expect(cq.mutation?.modules.length).toBeGreaterThanOrEqual(1);
      }
      if (entry.id === "code_review" && snap.status !== "pending") {
        const cr = parseCodeReviewPayload(snap.payload);
        expect(cr.repository).toBe("wlindley/forecast");
        expect(cr.dimensions).toHaveLength(4);
        expect(cr.versionTag.length).toBeGreaterThan(0);
      }
      if (entry.id === "ops_harness" && snap.status !== "pending") {
        seenOpsHarness = true;
        const ops = parseOpsHarnessPayload(snap.payload);
        expect(ops.schemaVersion).toBe(1);
        expect(ops.spendBasis).toBe("estimated_api_equivalent_usd");
        expect(ops.agentThroughput.windows["7d"].totalRuns).toBeGreaterThanOrEqual(1);
        expect(ops.spendAndQuota.quota.available).toBe(true);
        expect(ops.workflowHealth.length).toBeGreaterThanOrEqual(7);
      }
    }
    expect(seenActiveModel).toBe(true);
    expect(seenModels).toBe(true);
    expect(seenPipelineHealth).toBe(true);
    expect(seenOpsHarness).toBe(true);
  });
});
