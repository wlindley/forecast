/**
 * Shared typed fixture builders for `SiteManifest`, `ManifestEntry`,
 * `SectionSnapshot`, and `OverviewPayload` in Vitest tests.
 *
 * Maintainer docs:
 *   Depends only on `../data/types`. Keeps test data single-sourced across
 *   validator, client, controller, layout, and page tests.
 */
import type {
  ManifestEntry,
  ModelsLeaderboardEntry,
  ModelsMetricQuantiles,
  ModelsMonteCarloDistribution,
  ModelsPayload,
  ModelsTrace,
  OverviewPayload,
  OverviewSectionDescriptor,
  SectionSnapshot,
  SiteManifest,
} from "../data/types";

export const DEFAULT_TEST_HASH = "a".repeat(64);
export const DEFAULT_GIT_SHA = "0123456789abcdef0123456789abcdef01234567";
export const DEFAULT_GIT_SHORT_SHA = "0123456";
export const DEFAULT_GENERATED_AT = "2026-12-08T04:00:00Z";
export const DEFAULT_COMMIT_TIME = "2026-12-08T03:59:00Z";

export function makeManifestEntry(overrides: Partial<ManifestEntry> = {}): ManifestEntry {
  const id = overrides.id ?? "overview";
  return {
    id,
    category: "overview",
    title: "System Overview",
    status: "ok",
    updatedAt: DEFAULT_GENERATED_AT,
    dataPath: `data/sections/${id}.json`,
    contentHash: DEFAULT_TEST_HASH,
    summary: `Build ${DEFAULT_GIT_SHORT_SHA} (push)`,
    ...overrides,
  };
}

export function makeManifest(overrides: Partial<SiteManifest> = {}): SiteManifest {
  return {
    schemaVersion: 1,
    appVersion: "abc1234",
    generatedAt: DEFAULT_GENERATED_AT,
    trigger: "push",
    gitSha: DEFAULT_GIT_SHA,
    gitShortSha: DEFAULT_GIT_SHORT_SHA,
    gitCommitTime: DEFAULT_COMMIT_TIME,
    sections: [makeManifestEntry()],
    ...overrides,
  };
}

export function makeOverviewPayload(
  sections: readonly OverviewSectionDescriptor[] = [
    {
      id: "overview",
      category: "overview",
      title: "System Overview",
      description: "Build metadata.",
      mode: "in_ci",
      freshnessMaxAgeSeconds: 129600,
    },
  ],
  overrides: Partial<OverviewPayload> = {},
): OverviewPayload {
  return {
    repository: "wlindley/forecast",
    trigger: "push",
    appVersion: "abc1234",
    git: {
      gitSha: DEFAULT_GIT_SHA,
      gitShortSha: DEFAULT_GIT_SHORT_SHA,
      gitCommitTime: DEFAULT_COMMIT_TIME,
    },
    sections,
    ...overrides,
  };
}

export function makeSectionSnapshot(overrides: Partial<SectionSnapshot> = {}): SectionSnapshot {
  return {
    schemaVersion: 1,
    sectionId: "overview",
    category: "overview",
    title: "System Overview",
    generatedAt: DEFAULT_GENERATED_AT,
    status: "ok",
    freshnessMaxAgeSeconds: 129600,
    summary: `Build ${DEFAULT_GIT_SHORT_SHA} (push)`,
    payload: { ok: true },
    history: [],
    ...overrides,
  };
}

export const MODELS_RUN_COMPLETED_UTC = Date.UTC(2026, 11, 11, 20, 0, 0) / 1000;
export const MODELS_RUN_STARTED_UTC = MODELS_RUN_COMPLETED_UTC - 600;

export function makeMetricQuantiles(
  p50: number,
  spread = 0.08,
  nValid = 20,
): ModelsMetricQuantiles {
  return {
    nValid,
    mean: p50,
    std: spread * 0.4,
    min: p50 - spread * 1.4,
    p05: p50 - spread,
    p50,
    p95: p50 + spread,
    max: p50 + spread * 1.4,
  };
}

function makeSampleTrace(
  seriesId = "heatpump:fleet_total",
  modelAlias = "margin_v2",
  horizonSeconds = 3600,
): ModelsTrace {
  const end = MODELS_RUN_COMPLETED_UTC;
  return {
    seriesId, modelAlias, horizonSeconds, targetQuantile: 0.999,
    detailTail: [
      { tsUtc: end - 3600, actualKw: 810.0, forecastKw: 826.0, baselineKw: 818.0, isExceedance: false },
      { tsUtc: end - 1800, actualKw: 844.5, forecastKw: 832.0, baselineKw: 824.0, isExceedance: true },
      { tsUtc: end, actualKw: 818.0, forecastKw: 834.0, baselineKw: 829.0, isExceedance: false },
    ],
    hourly: [
      {
        bucketStartUtc: end - 7200, actualMinKw: 785.0, actualMeanKw: 805.0, actualMaxKw: 820.0,
        forecastAtMaxActualKw: 832.0, forecastMeanKw: 830.0, exceedanceCount: 0, abstainedCount: 0, slotCount: 12,
      },
      {
        bucketStartUtc: end - 3600, actualMinKw: 802.0, actualMeanKw: 824.0, actualMaxKw: 844.5,
        forecastAtMaxActualKw: 832.0, forecastMeanKw: 833.0, exceedanceCount: 1, abstainedCount: 0, slotCount: 12,
      },
    ],
    exceedances: [{ tsUtc: end - 1800, actualKw: 844.5, forecastKw: 832.0, shortfallKw: 12.5 }],
    totalExceedances: 1, exceedancesTruncated: false,
  };
}

function makeLeaderboardEntry(
  overrides: Partial<ModelsLeaderboardEntry> = {},
): ModelsLeaderboardEntry {
  return {
    modelAlias: "margin_v2", modelName: "quantile_margin", modelVersion: "2.0.0", modelKind: "trainable",
    seriesId: "heatpump:fleet_total", horizonSeconds: 3600, targetQuantile: 0.999,
    meanPinballKw: 0.31, normalizedPinballPct: 0.038, pinballSkillScore: 0.38, fallbackPinballKw: 0.315,
    coveragePct: 99.94, exceedanceCount: 1, exceedanceRatePct: 0.06, meanExcessKw: 12.4,
    meanShortfallKw: 0.01, maxShortfallKw: 12.5, abstentionRatePct: 0.2, maeKw: 12.5, rmseKw: 15.2,
    meanBiasKw: 12.3, evaluatedSlots: 1600, abstainedSlots: 3, totalSlots: 1603,
    fitSeconds: 1.8, predictSeconds: 0.4, peakRssMb: 128.5, foldCount: 4,
    savedArtifact: {
      modelAlias: "margin_v2", seriesId: "heatpump:fleet_total", horizonSeconds: 3600, targetQuantile: 0.999,
      artifactId: "nightly-margin_v2-20261211", trainedAsOfUtc: MODELS_RUN_COMPLETED_UTC - 3600,
      trainedAsOfPacific: "2026-12-11T11:00:00-08:00",
      gcsUri: "gs://forecast-artifacts/models/nightly-margin_v2-20261211.tar.gz",
    },
    monteCarlo: null,
    ...overrides,
  };
}

export function makeSampleModelsPayload(overrides: Partial<ModelsPayload> = {}): ModelsPayload {
  const entries: readonly ModelsLeaderboardEntry[] = [
    makeLeaderboardEntry(),
    makeLeaderboardEntry({
      modelAlias: "persistence", modelName: "persistence", modelVersion: "1", modelKind: "direct",
      meanPinballKw: 0.5, normalizedPinballPct: 0.061, pinballSkillScore: 0.0, fallbackPinballKw: 0.5,
      coveragePct: 99.4, exceedanceCount: 9, exceedanceRatePct: 0.6, maxShortfallKw: 24.8,
      abstentionRatePct: 0.0, maeKw: 18.4, rmseKw: 22.1, fitSeconds: 0.02, predictSeconds: 0.15,
      savedArtifact: null,
    }),
    makeLeaderboardEntry({
      modelAlias: "margin_v2", seriesId: "nz_emi:total:NZ", horizonSeconds: 14400,
      meanPinballKw: 0.42, normalizedPinballPct: 0.049, pinballSkillScore: 0.25, fallbackPinballKw: 0.42,
      coveragePct: 99.85, exceedanceCount: 2, exceedanceRatePct: 0.15, maxShortfallKw: 18.0,
      savedArtifact: {
        modelAlias: "margin_v2", seriesId: "nz_emi:total:NZ", horizonSeconds: 14400, targetQuantile: 0.999,
        artifactId: "nightly-margin_v2-nz", trainedAsOfUtc: MODELS_RUN_COMPLETED_UTC - 3600,
        trainedAsOfPacific: "2026-12-11T11:00:00-08:00", gcsUri: null,
      },
    }),
  ];
  return {
    schemaVersion: 1, timezone: "America/Los_Angeles",
    latestRun: {
      runId: "run-train-20261211", specName: "nightly_train_verify", specSha256: DEFAULT_TEST_HASH,
      mode: "train_and_verify", startedUtc: MODELS_RUN_STARTED_UTC, completedUtc: MODELS_RUN_COMPLETED_UTC,
      startedPacific: "2026-12-11T11:50:00-08:00", completedPacific: "2026-12-11T12:00:00-08:00",
      seriesIds: ["heatpump:fleet_total", "nz_emi:total:NZ"], horizonsSeconds: [3600, 14400],
      targetQuantiles: [0.999], includePersistenceBaseline: true,
    },
    leaderboard: entries,
    traces: [makeSampleTrace()],
    monteCarloDistributions: [],
    recentRuns: [
      {
        runId: "run-train-20261211", specName: "nightly_train_verify", mode: "train_and_verify",
        startedUtc: MODELS_RUN_STARTED_UTC, completedUtc: MODELS_RUN_COMPLETED_UTC,
        completedPacific: "2026-12-11T12:00:00-08:00", seriesCount: 2, modelCount: 2, resultCount: 3,
        bestModelAlias: "margin_v2", bestSeriesId: "heatpump:fleet_total", bestMeanPinballKw: 0.31, bestCoveragePct: 99.94,
      },
      {
        runId: "run-verify-20261210", specName: "baseline_verify", mode: "verify",
        startedUtc: MODELS_RUN_STARTED_UTC - 86400, completedUtc: MODELS_RUN_COMPLETED_UTC - 86400,
        completedPacific: "2026-12-10T12:00:00-08:00", seriesCount: 1, modelCount: 1, resultCount: 1,
        bestModelAlias: "persistence", bestSeriesId: "heatpump:fleet_total", bestMeanPinballKw: 0.5, bestCoveragePct: 99.4,
      },
    ],
    ...overrides,
  };
}

function makeMcDistribution(
  modelAlias: string,
  pinballP50: number,
  covP50: number,
  slaPassCount: number,
): ModelsMonteCarloDistribution {
  return {
    modelAlias, seriesId: "heatpump:fleet_total", horizonSeconds: 3600, targetQuantile: 0.999,
    trialCount: 20, slaTargetCoveragePct: 99.9, slaPassCount, slaPassRatePct: (slaPassCount / 20) * 100,
    pinballKw: makeMetricQuantiles(pinballP50, 0.06),
    normalizedPinballPct: makeMetricQuantiles(pinballP50 * 0.12, 0.01),
    pinballSkillScore: makeMetricQuantiles(modelAlias === "margin_v2" ? 0.35 : 0.0, 0.05),
    coveragePct: {
      nValid: 20, mean: covP50, std: 0.15, min: Math.max(0, covP50 - 0.5),
      p05: Math.max(0, covP50 - 0.3), p50: covP50, p95: Math.min(100, covP50 + 0.08), max: 100,
    },
    meanExcessKw: makeMetricQuantiles(14.0, 1.5),
    maxShortfallKw: makeMetricQuantiles(10.0, 3.0),
    abstentionRatePct: makeMetricQuantiles(0.1, 0.05),
    maeKw: makeMetricQuantiles(14.2, 1.4),
    rmseKw: makeMetricQuantiles(17.5, 1.8),
  };
}

export function makeSampleMonteCarloModelsPayload(overrides: Partial<ModelsPayload> = {}): ModelsPayload {
  const distA = makeMcDistribution("margin_v2", 0.34, 99.92, 19);
  const distB = makeMcDistribution("persistence", 0.54, 99.35, 14);
  return makeSampleModelsPayload({
    latestRun: {
      runId: "run-mc-20261211", specName: "stress_monte_carlo", specSha256: DEFAULT_TEST_HASH,
      mode: "monte_carlo", startedUtc: MODELS_RUN_STARTED_UTC, completedUtc: MODELS_RUN_COMPLETED_UTC,
      startedPacific: "2026-12-11T11:50:00-08:00", completedPacific: "2026-12-11T12:00:00-08:00",
      seriesIds: ["heatpump:fleet_total"], horizonsSeconds: [3600], targetQuantiles: [0.999],
      includePersistenceBaseline: true,
    },
    leaderboard: [
      makeLeaderboardEntry({
        foldCount: 0, savedArtifact: null,
        monteCarlo: {
          trialCount: 20, slaTargetCoveragePct: 99.9, slaPassCount: 19, slaPassRatePct: 95.0,
          pinballP50Kw: 0.34, pinballP95Kw: 0.4, coverageP05Pct: 99.62, coverageP50Pct: 99.92,
        },
      }),
      makeLeaderboardEntry({
        modelAlias: "persistence", modelName: "persistence", modelVersion: "1", modelKind: "direct",
        meanPinballKw: 0.54, coveragePct: 99.35, foldCount: 0, savedArtifact: null,
        monteCarlo: {
          trialCount: 20, slaTargetCoveragePct: 99.9, slaPassCount: 14, slaPassRatePct: 70.0,
          pinballP50Kw: 0.54, pinballP95Kw: 0.6, coverageP05Pct: 99.05, coverageP50Pct: 99.35,
        },
      }),
    ],
    monteCarloDistributions: [distA, distB],
    recentRuns: [
      {
        runId: "run-mc-20261211", specName: "stress_monte_carlo", mode: "monte_carlo",
        startedUtc: MODELS_RUN_STARTED_UTC, completedUtc: MODELS_RUN_COMPLETED_UTC,
        completedPacific: "2026-12-11T12:00:00-08:00", seriesCount: 1, modelCount: 2, resultCount: 2,
        bestModelAlias: "margin_v2", bestSeriesId: "heatpump:fleet_total", bestMeanPinballKw: 0.34, bestCoveragePct: 99.92,
      },
    ],
    ...overrides,
  });
}
