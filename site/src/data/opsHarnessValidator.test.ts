import { describe, expect, it } from "vitest";
import { parseOpsHarnessPayload } from "./opsHarnessValidator";
import { SchemaValidationError } from "./types";

function makeBucket(runs = 1, tokens = 10000, usd = 0.25): Record<string, unknown> {
  return {
    runs,
    inputTokens: Math.round(tokens * 0.8),
    outputTokens: Math.round(tokens * 0.2),
    cacheReadTokens: 0,
    totalTokens: tokens,
    estimatedUsd: usd,
  };
}

function makeSpendWindow(usd = 12.5): Record<string, unknown> {
  return {
    inputTokens: 400000,
    outputTokens: 100000,
    cacheReadTokens: 50000,
    totalTokens: 500000,
    estimatedUsd: usd,
    byWorkload: {
      issue_agent: makeBucket(4, 300000, 8.0),
      shepherd: makeBucket(1, 50000, 1.5),
      code_review: makeBucket(2, 150000, 3.0),
    },
    byModelFamily: {
      opus: makeBucket(2, 150000, 7.0),
      sonnet: makeBucket(3, 250000, 4.0),
      haiku: makeBucket(0, 0, 0),
      gemini: makeBucket(1, 50000, 0.5),
      other: makeBucket(1, 50000, 1.0),
    },
  };
}

function makeAgentWindow(total = 5): Record<string, unknown> {
  return {
    totalRuns: total,
    okRuns: total - 1,
    errorRuns: 1,
    successRatePct: 80.0,
    byKind: { issue: 2, pr: 2, shepherd: 1 },
    medianDurationSeconds: 110.5,
    p95DurationSeconds: 240.0,
    llmRuns: 4,
    fallbackRuns: 1,
    fallbackRatePct: 25.0,
    modelSplit: [
      { model: "default", modelFamily: "other", runs: 3, okRuns: 3, totalTokens: 200000, estimatedUsd: 3.5 },
      { model: "claude-opus-5-5-medium", modelFamily: "opus", runs: 1, okRuns: 0, totalTokens: 100000, estimatedUsd: 4.5 },
    ],
  };
}

export function makeSampleOpsHarnessPayload(): Record<string, unknown> {
  return {
    schemaVersion: 1,
    repository: "wlindley/forecast",
    spendBasis: "estimated_api_equivalent_usd",
    rateTableVersion: "v1",
    rateTable: {
      opus: { inputPerM: 15, outputPerM: 75, cacheReadPerM: 1.5 },
      sonnet: { inputPerM: 3, outputPerM: 15, cacheReadPerM: 0.3 },
      haiku: { inputPerM: 0.8, outputPerM: 4, cacheReadPerM: 0.08 },
      gemini: { inputPerM: 1.25, outputPerM: 5, cacheReadPerM: 0.31 },
      other: { inputPerM: 5, outputPerM: 25, cacheReadPerM: 0.5 },
    },
    agentThroughput: {
      windows: { "7d": makeAgentWindow(5), "30d": makeAgentWindow(15), mtd: makeAgentWindow(10) },
      dailyTrend30d: [
        { date: "2026-12-11", totalRuns: 3, okRuns: 3, errorRuns: 0, issueRuns: 1, prRuns: 1, shepherdRuns: 1, totalTokens: 120000, estimatedUsd: 2.1 },
        { date: "2026-12-12", totalRuns: 2, okRuns: 1, errorRuns: 1, issueRuns: 1, prRuns: 1, shepherdRuns: 0, totalTokens: 180000, estimatedUsd: 4.9 },
      ],
      recentRuns: [
        {
          timestamp: "2026-12-12T20:00:00Z",
          kind: "issue",
          number: 119,
          model: "default",
          modelFamily: "other",
          status: "ok",
          action: null,
          durationSeconds: 120.0,
          inputTokens: 80000,
          outputTokens: 20000,
          cacheReadTokens: 10000,
          totalTokens: 100000,
          estimatedUsd: 1.2,
        },
      ],
    },
    spendAndQuota: {
      windows: { "7d": makeSpendWindow(12.5), "30d": makeSpendWindow(42.0), mtd: makeSpendWindow(24.0) },
      quota: {
        available: true,
        claudeWeeklyUsedPct: 22.5,
        claudeFiveHourUsedPct: 8.0,
        geminiWeeklyUsedPct: 11.0,
        geminiFiveHourUsedPct: 2.5,
      },
    },
    autoDeploy: {
      release: {
        available: true,
        releaseId: "20261212T180000Z-abcdef012345",
        sha: "abcdef0123456789",
        shortSha: "abcdef0",
        deployedAtUtc: "2026-12-12T18:00:00Z",
        unitCount: 11,
      },
      actionsAvailable: true,
      passRate30dPct: 90.0,
      failureCount30d: 1,
      recentDeploys: [
        {
          runId: 901,
          status: "completed",
          conclusion: "success",
          createdAt: "2026-12-12T18:00:00Z",
          durationSeconds: 95,
          event: "push",
          htmlUrl: "https://github.com/wlindley/forecast/actions/runs/901",
        },
      ],
    },
    workflowHealth: [
      {
        workflowFile: "tests.yml",
        name: "Unit Tests",
        available: true,
        latestStatus: "completed",
        latestConclusion: "success",
        latestRunAt: "2026-12-12T20:30:00Z",
        latestDurationSeconds: 145,
        runsCount: 20,
        passRatePct: 95.0,
        htmlUrl: "https://github.com/wlindley/forecast/actions/runs/910",
      },
    ],
  };
}

describe("parseOpsHarnessPayload", () => {
  it("parses a valid ops_harness payload", () => {
    const parsed = parseOpsHarnessPayload(makeSampleOpsHarnessPayload());
    expect(parsed.schemaVersion).toBe(1);
    expect(parsed.spendBasis).toBe("estimated_api_equivalent_usd");
    expect(parsed.agentThroughput.windows["7d"].totalRuns).toBe(5);
    expect(parsed.spendAndQuota.quota.claudeWeeklyUsedPct).toBe(22.5);
    expect(parsed.autoDeploy.release.shortSha).toBe("abcdef0");
  });

  it("rejects leaked raw output or error fields in recentRuns", () => {
    const withOutput = makeSampleOpsHarnessPayload();
    (((withOutput.agentThroughput as Record<string, unknown>).recentRuns as Record<string, unknown>[])[0]).output = "secret";
    expect(() => parseOpsHarnessPayload(withOutput)).toThrow(SchemaValidationError);

    const withError = makeSampleOpsHarnessPayload();
    (((withError.agentThroughput as Record<string, unknown>).recentRuns as Record<string, unknown>[])[0]).error = "stacktrace";
    expect(() => parseOpsHarnessPayload(withError)).toThrow(SchemaValidationError);
  });

  it("rejects invalid spendBasis or out-of-range quota percentage", () => {
    const badBasis = makeSampleOpsHarnessPayload();
    badBasis.spendBasis = "actual_billing";
    expect(() => parseOpsHarnessPayload(badBasis)).toThrow(SchemaValidationError);

    const badQuota = makeSampleOpsHarnessPayload();
    ((badQuota.spendAndQuota as Record<string, unknown>).quota as Record<string, unknown>).claudeWeeklyUsedPct = 150;
    expect(() => parseOpsHarnessPayload(badQuota)).toThrow(SchemaValidationError);
  });

  it("parses optional healthStatus and alerts and rejects invalid values", () => {
    const legacy = parseOpsHarnessPayload(makeSampleOpsHarnessPayload());
    expect(legacy.healthStatus).toBeUndefined();
    expect(legacy.alerts).toBeUndefined();

    const withAlerts = makeSampleOpsHarnessPayload();
    withAlerts.healthStatus = "warn";
    withAlerts.alerts = ["claude_weekly_quota_high"];
    const parsed = parseOpsHarnessPayload(withAlerts);
    expect(parsed.healthStatus).toBe("warn");
    expect(parsed.alerts).toEqual(["claude_weekly_quota_high"]);

    const badStatus = makeSampleOpsHarnessPayload();
    badStatus.healthStatus = "critical";
    expect(() => parseOpsHarnessPayload(badStatus)).toThrow(SchemaValidationError);

    const badAlerts = makeSampleOpsHarnessPayload();
    badAlerts.alerts = [""];
    expect(() => parseOpsHarnessPayload(badAlerts)).toThrow(SchemaValidationError);
  });
});
