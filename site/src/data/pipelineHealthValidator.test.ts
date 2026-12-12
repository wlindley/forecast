import { describe, expect, it } from "vitest";
import { parsePipelineHealthPayload } from "./pipelineHealthValidator";
import { SchemaValidationError } from "./types";

export function makeSamplePipelineHealthPayload(): Record<string, unknown> {
  return {
    schemaVersion: 1,
    nowUtc: 1797109200,
    slas: {
      liveWarnSeconds: 3600,
      liveStaleSeconds: 21600,
      reconciledWarnSeconds: 129600,
      reconciledStaleSeconds: 259200,
      backupWarnSeconds: 108000,
      backupStaleSeconds: 172800,
    },
    sources: [
      {
        sourceId: "heatpump",
        displayName: "HeatpumpMonitor.org Fleet",
        mode: "live",
        healthStatus: "ok",
        earliestUtc: 1704067200,
        latestUtc: 1797108900,
        lagSeconds: 300,
        warnAfterSeconds: 3600,
        staleAfterSeconds: 21600,
        observationCount: 120000,
        entityCount: 42,
        completeness: {
          "24h": { expectedSlots: 288, validSlots: 288, completenessPct: 100.0, activeEntities: 40.5, meanKw: 18.2, maxKw: 31.4 },
          "7d": { expectedSlots: 2016, validSlots: 2010, completenessPct: 99.7, activeEntities: 40.1, meanKw: 17.5, maxKw: 34.0 },
          "30d": { expectedSlots: 8640, validSlots: 8600, completenessPct: 99.54, activeEntities: 39.8, meanKw: 16.9, maxKw: 36.2 },
        },
      },
      {
        sourceId: "nz_emi",
        displayName: "NZ EMI Grid Demand",
        mode: "reconciled_only",
        healthStatus: "ok",
        earliestUtc: 1577836800,
        latestUtc: 1797022800,
        lagSeconds: 86400,
        warnAfterSeconds: 129600,
        staleAfterSeconds: 259200,
        observationCount: 950000,
        entityCount: 185,
        completeness: {
          "24h": { expectedSlots: 288, validSlots: 240, completenessPct: 83.33, activeEntities: 184.0, meanKw: 4820.5, maxKw: 5610.0 },
          "7d": { expectedSlots: 2016, validSlots: 2016, completenessPct: 100.0, activeEntities: 184.5, meanKw: 4790.2, maxKw: 5720.0 },
          "30d": { expectedSlots: 8640, validSlots: 8620, completenessPct: 99.77, activeEntities: 184.2, meanKw: 4750.0, maxKw: 5890.0 },
        },
      },
    ],
    dailyCompleteness30d: [
      {
        sourceId: "heatpump",
        displayName: "HeatpumpMonitor.org Fleet",
        days: [
          { date: "2026-12-10", expectedSlots: 288, validSlots: 286, completenessPct: 99.31, activeEntities: 40.0 },
          { date: "2026-12-11", expectedSlots: 288, validSlots: 288, completenessPct: 100.0, activeEntities: 40.5 },
          { date: "2026-12-12", expectedSlots: 252, validSlots: 252, completenessPct: 100.0, activeEntities: 40.8 },
        ],
      },
    ],
    reconciliation: {
      sources: [
        {
          sourceId: "nz_emi",
          auditDays: 14,
          latestTradingDate: "2026-12-11",
          latestReconciledUtc: 1797042600,
          totalMatchedSlots: 4030,
          totalMissingLiveSlots: 2,
          meanAbsDiffKw: 4.25,
          maxAbsDiffKw: 15.5,
        },
      ],
      recentAudits: [
        {
          source: "nz_emi",
          tradingDate: "2026-12-11",
          reconciledUtc: 1797042600,
          matchedSlots: 288,
          missingLiveSlots: 0,
          meanAbsDiffKw: 4.1,
          maxAbsDiffKw: 12.3,
        },
      ],
    },
    ingestRuns: {
      summary24h: { total: 290, ok: 289, error: 1, running: 0 },
      summary7d: { total: 2016, ok: 2014, error: 2, running: 0 },
      recent: [
        {
          runId: 42,
          command: "poll",
          source: "heatpump",
          startedUtc: 1797108900,
          finishedUtc: 1797108905,
          durationSeconds: 5,
          status: "ok",
          rowsWritten: 42,
        },
      ],
    },
    backups: {
      healthStatus: "ok",
      warnAfterSeconds: 108000,
      staleAfterSeconds: 172800,
      totalCount: 14,
      latest: {
        snapshotId: "20261212T033000Z",
        createdUtc: 1797046200,
        ageSeconds: 63000,
        fileCount: 14,
        totalBytes: 12345678,
        manifestSha256Prefix: "abcdef012345",
      },
      recent: [
        {
          snapshotId: "20261212T033000Z",
          createdUtc: 1797046200,
          ageSeconds: 63000,
          fileCount: 14,
          totalBytes: 12345678,
          manifestSha256Prefix: "abcdef012345",
        },
      ],
    },
  };
}

describe("parsePipelineHealthPayload", () => {
  it("parses a valid pipeline_health payload", () => {
    const parsed = parsePipelineHealthPayload(makeSamplePipelineHealthPayload());
    expect(parsed.schemaVersion).toBe(1);
    expect(parsed.sources).toHaveLength(2);
    expect(parsed.sources[1].mode).toBe("reconciled_only");
    expect(parsed.backups.latest?.manifestSha256Prefix).toBe("abcdef012345");
  });

  it("rejects leaked private bucketUri or raw ingest detail fields", () => {
    const withBucket = makeSamplePipelineHealthPayload();
    ((withBucket.backups as Record<string, unknown>).latest as Record<string, unknown>).bucketUri = "gs://secret";
    expect(() => parsePipelineHealthPayload(withBucket)).toThrow(SchemaValidationError);

    const withDetail = makeSamplePipelineHealthPayload();
    (((withDetail.ingestRuns as Record<string, unknown>).recent as Record<string, unknown>[])[0]).detail = "Traceback";
    expect(() => parsePipelineHealthPayload(withDetail)).toThrow(SchemaValidationError);
  });

  it("rejects invalid mode, out-of-range completenessPct, and bad date", () => {
    const badMode = makeSamplePipelineHealthPayload();
    ((badMode.sources as Record<string, unknown>[])[0]).mode = "unknown";
    expect(() => parsePipelineHealthPayload(badMode)).toThrow(SchemaValidationError);

    const badPct = makeSamplePipelineHealthPayload();
    const comp = ((badPct.sources as Record<string, unknown>[])[0]).completeness as Record<string, Record<string, unknown>>;
    comp["24h"].completenessPct = 120;
    expect(() => parsePipelineHealthPayload(badPct)).toThrow(SchemaValidationError);

    const badDate = makeSamplePipelineHealthPayload();
    (((badDate.reconciliation as Record<string, unknown>).recentAudits as Record<string, unknown>[])[0]).tradingDate = "12/11/2026";
    expect(() => parsePipelineHealthPayload(badDate)).toThrow(SchemaValidationError);
  });
});
