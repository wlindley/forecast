import { describe, expect, it } from "vitest";
import {
  makeSampleModelsPayload,
  makeSampleMonteCarloModelsPayload,
} from "../testing/fixtures";
import { SchemaValidationError } from "./types";
import { parseModelsPayload } from "./validators";

function cloneJson(value: unknown): Record<string, unknown> {
  return JSON.parse(JSON.stringify(value)) as Record<string, unknown>;
}

describe("parseModelsPayload", () => {
  it("accepts valid verify, train_and_verify, and monte_carlo payloads", () => {
    const trainVerify = parseModelsPayload(cloneJson(makeSampleModelsPayload()));
    expect(trainVerify.schemaVersion).toBe(1);
    expect(trainVerify.latestRun.mode).toBe("train_and_verify");
    expect(trainVerify.leaderboard).toHaveLength(3);
    expect(trainVerify.leaderboard[0].savedArtifact?.artifactId).toBe("nightly-margin_v2-20261211");
    expect("gcsUri" in (trainVerify.leaderboard[0].savedArtifact as object)).toBe(false);
    expect("gcsUri" in (trainVerify.leaderboard[2].savedArtifact as object)).toBe(false);
    expect(trainVerify.traces).toHaveLength(1);
    expect(trainVerify.recentRuns).toHaveLength(2);

    const verifyRaw = cloneJson(
      makeSampleModelsPayload({
        latestRun: { ...makeSampleModelsPayload().latestRun, mode: "verify" },
        leaderboard: [
          { ...makeSampleModelsPayload().leaderboard[1], savedArtifact: null, monteCarlo: null },
        ],
        traces: [],
      }),
    );
    const verify = parseModelsPayload(verifyRaw);
    expect(verify.latestRun.mode).toBe("verify");
    expect(verify.leaderboard[0].savedArtifact).toBeNull();

    const mc = parseModelsPayload(cloneJson(makeSampleMonteCarloModelsPayload()));
    expect(mc.latestRun.mode).toBe("monte_carlo");
    expect(mc.monteCarloDistributions).toHaveLength(2);
    expect(mc.monteCarloDistributions[0].slaPassRatePct).toBe(95.0);
    expect(mc.leaderboard[0].monteCarlo?.trialCount).toBe(20);
  });

  it("ignores and strips legacy gcsUri on cached snapshots", () => {
    const legacy = cloneJson(makeSampleModelsPayload());
    (((legacy.leaderboard as Record<string, unknown>[])[0]).savedArtifact as Record<string, unknown>).gcsUri =
      "gs://private-bucket/models/legacy.tar.gz";
    const parsed = parseModelsPayload(legacy);
    expect(parsed.leaderboard[0].savedArtifact?.artifactId).toBe("nightly-margin_v2-20261211");
    expect("gcsUri" in (parsed.leaderboard[0].savedArtifact as object)).toBe(false);
    expect(JSON.stringify(parsed)).not.toContain("gs://");
  });

  it("accepts nullable metrics (e.g. 0 evaluated slots or 0 valid MC trials) and negative skill/bias", () => {
    const raw = cloneJson(makeSampleMonteCarloModelsPayload());
    const row0 = (raw.leaderboard as Record<string, unknown>[])[0];
    row0.meanPinballKw = null;
    row0.coveragePct = null;
    row0.pinballSkillScore = -0.45;
    row0.meanBiasKw = -3.2;
    row0.peakRssMb = null;
    const dist0 = (raw.monteCarloDistributions as Record<string, unknown>[])[0];
    dist0.pinballKw = { nValid: 0, mean: null, std: null, min: null, p05: null, p50: null, p95: null, max: null };
    const parsed = parseModelsPayload(raw);
    expect(parsed.leaderboard[0].pinballSkillScore).toBe(-0.45);
    expect(parsed.leaderboard[0].meanBiasKw).toBe(-3.2);
    expect(parsed.monteCarloDistributions[0].pinballKw.nValid).toBe(0);
  });

  it("rejects non-object root, wrong schemaVersion, invalid enums, and non-finite numbers", () => {
    expect(() => parseModelsPayload(null)).toThrow(SchemaValidationError);
    expect(() => parseModelsPayload([])).toThrow(SchemaValidationError);

    const badSchema = cloneJson(makeSampleModelsPayload());
    badSchema.schemaVersion = 2;
    expect(() => parseModelsPayload(badSchema)).toThrow(SchemaValidationError);

    const badMode = cloneJson(makeSampleModelsPayload());
    (badMode.latestRun as Record<string, unknown>).mode = "unknown_mode";
    expect(() => parseModelsPayload(badMode)).toThrow(SchemaValidationError);

    const badKind = cloneJson(makeSampleModelsPayload());
    ((badKind.leaderboard as Record<string, unknown>[])[0]).modelKind = "magic";
    expect(() => parseModelsPayload(badKind)).toThrow(SchemaValidationError);

    const nanPinball = cloneJson(makeSampleModelsPayload());
    ((nanPinball.leaderboard as Record<string, unknown>[])[0]).meanPinballKw = Number.NaN;
    expect(() => parseModelsPayload(nanPinball)).toThrow(SchemaValidationError);

    const infRmse = cloneJson(makeSampleModelsPayload());
    ((infRmse.leaderboard as Record<string, unknown>[])[0]).rmseKw = Number.POSITIVE_INFINITY;
    expect(() => parseModelsPayload(infRmse)).toThrow(SchemaValidationError);
  });

  it("rejects out-of-range quantiles/coverage, bad timestamps, and bad trace truncation", () => {
    const badQuantile = cloneJson(makeSampleModelsPayload());
    (badQuantile.latestRun as Record<string, unknown>).targetQuantiles = [1.0];
    expect(() => parseModelsPayload(badQuantile)).toThrow(SchemaValidationError);

    const badCov = cloneJson(makeSampleModelsPayload());
    ((badCov.leaderboard as Record<string, unknown>[])[0]).coveragePct = 101;
    expect(() => parseModelsPayload(badCov)).toThrow(SchemaValidationError);

    const badTimeOrder = cloneJson(makeSampleModelsPayload());
    (badTimeOrder.latestRun as Record<string, unknown>).completedUtc =
      ((badTimeOrder.latestRun as Record<string, unknown>).startedUtc as number) - 10;
    expect(() => parseModelsPayload(badTimeOrder)).toThrow(SchemaValidationError);

    const badTrunc = cloneJson(makeSampleModelsPayload());
    const t0 = (badTrunc.traces as Record<string, unknown>[])[0];
    t0.totalExceedances = 0;
    expect(() => parseModelsPayload(badTrunc)).toThrow(SchemaValidationError);

    const badTruncFlag = cloneJson(makeSampleModelsPayload());
    const t1 = (badTruncFlag.traces as Record<string, unknown>[])[0];
    t1.exceedancesTruncated = true;
    t1.totalExceedances = 1;
    expect(() => parseModelsPayload(badTruncFlag)).toThrow(SchemaValidationError);

    const badSlaPass = cloneJson(makeSampleMonteCarloModelsPayload());
    ((badSlaPass.monteCarloDistributions as Record<string, unknown>[])[0]).slaPassCount = 25;
    expect(() => parseModelsPayload(badSlaPass)).toThrow(SchemaValidationError);
  });

  it("parses optional multi-horizon skippedModels, horizons index, and exact hourly trace sums", () => {
    const raw = cloneJson(makeSampleModelsPayload());
    raw.horizonSeconds = 604800;
    raw.horizonSlug = "1w";
    raw.skippedModels = [
      { modelAlias: "chronos", modelName: "chronos", modelKind: "direct", horizonSeconds: 604800, reason: "horizon exceeds max" },
    ];
    raw.horizons = [
      { slug: "1w", horizonSeconds: 604800, label: "1 Week", sectionId: "models_1w", dataPath: "data/sections/models_1w.json", status: "ok", generatedAt: "2026-11-14T16:00:00Z", summary: "ok", modelCount: 2, skippedCount: 1, bestModelAlias: "quantile-v2" },
    ];
    const h0 = (((raw.traces as Record<string, unknown>[])[0]).hourly as Record<string, unknown>[])[0];
    h0.evaluatedSlots = 12;
    h0.shortfallSumKw = 5.5;
    h0.excessSumKw = 22.0;
    const parsed = parseModelsPayload(raw);
    expect(parsed.horizonSlug).toBe("1w");
    expect(parsed.skippedModels?.[0].reason).toBe("horizon exceeds max");
    expect(parsed.horizons?.[0].sectionId).toBe("models_1w");
    expect(parsed.traces[0].hourly[0].shortfallSumKw).toBe(5.5);
  });
});
