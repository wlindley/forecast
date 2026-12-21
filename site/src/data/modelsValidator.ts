import {
  asArr, asNonEmptyStrArr, asObj, asPosIntArr, asUnitOpenArr,
  optFin, optStr, reqBool, reqEnum, reqFin, reqInt, reqIso, reqStr, reqUnitOpen,
} from "./jsonPrimitives";
import {
  MODELS_KINDS, MODELS_RUN_MODES, SECTION_STATUSES, SchemaValidationError,
  type ModelsHorizonSummary, type ModelsLatestRun, type ModelsLeaderboardEntry, type ModelsMetricQuantiles,
  type ModelsMonteCarloDistribution, type ModelsMonteCarloSummary, type ModelsPayload,
  type ModelsRecentRun, type ModelsSavedArtifact, type ModelsSkippedModel, type ModelsTrace,
  type ModelsTraceDetailPoint, type ModelsTraceExceedance, type ModelsTraceHourlyBucket,
  type SectionStatus,
} from "./types";

const SHA256_RE = /^[0-9a-f]{64}$/;

function parseSavedArtifact(raw: unknown): ModelsSavedArtifact {
  const o = asObj(raw, "savedArtifact");
  const gcsUri = optStr(o, "gcsUri");
  if (gcsUri !== null && (!gcsUri.startsWith("gs://") || gcsUri.slice(5).replace(/^\/+|\/+$/g, "") === "")) {
    throw new SchemaValidationError("gcsUri must be a valid gs://<bucket>/... URI or null");
  }
  return {
    modelAlias: reqStr(o, "modelAlias"), seriesId: reqStr(o, "seriesId"),
    horizonSeconds: reqInt(o, "horizonSeconds", 1), targetQuantile: reqUnitOpen(o, "targetQuantile"),
    artifactId: reqStr(o, "artifactId"), trainedAsOfUtc: reqInt(o, "trainedAsOfUtc", 0),
    trainedAsOfPacific: reqIso(o, "trainedAsOfPacific"), gcsUri,
  };
}

function parseMetricQuantiles(raw: unknown, label: string): ModelsMetricQuantiles {
  const o = asObj(raw, label);
  return {
    nValid: reqInt(o, "nValid", 0), mean: optFin(o, "mean"), std: optFin(o, "std", 0),
    min: optFin(o, "min"), p05: optFin(o, "p05"), p50: optFin(o, "p50"),
    p95: optFin(o, "p95"), max: optFin(o, "max"),
  };
}

function parseMcSummary(raw: unknown): ModelsMonteCarloSummary {
  const o = asObj(raw, "monteCarlo");
  const trialCount = reqInt(o, "trialCount", 1);
  return {
    trialCount, slaTargetCoveragePct: reqFin(o, "slaTargetCoveragePct", 0, 100),
    slaPassCount: reqInt(o, "slaPassCount", 0, trialCount),
    slaPassRatePct: reqFin(o, "slaPassRatePct", 0, 100),
    pinballP50Kw: optFin(o, "pinballP50Kw", 0), pinballP95Kw: optFin(o, "pinballP95Kw", 0),
    coverageP05Pct: optFin(o, "coverageP05Pct", 0, 100), coverageP50Pct: optFin(o, "coverageP50Pct", 0, 100),
  };
}

function parseMcDistribution(raw: unknown): ModelsMonteCarloDistribution {
  const o = asObj(raw, "monteCarloDistribution");
  const trialCount = reqInt(o, "trialCount", 1);
  return {
    modelAlias: reqStr(o, "modelAlias"), seriesId: reqStr(o, "seriesId"),
    horizonSeconds: reqInt(o, "horizonSeconds", 1), targetQuantile: reqUnitOpen(o, "targetQuantile"),
    trialCount, slaTargetCoveragePct: reqFin(o, "slaTargetCoveragePct", 0, 100),
    slaPassCount: reqInt(o, "slaPassCount", 0, trialCount),
    slaPassRatePct: reqFin(o, "slaPassRatePct", 0, 100),
    pinballKw: parseMetricQuantiles(o.pinballKw, "pinballKw"),
    normalizedPinballPct: parseMetricQuantiles(o.normalizedPinballPct, "normalizedPinballPct"),
    pinballSkillScore: parseMetricQuantiles(o.pinballSkillScore, "pinballSkillScore"),
    coveragePct: parseMetricQuantiles(o.coveragePct, "coveragePct"),
    meanExcessKw: parseMetricQuantiles(o.meanExcessKw, "meanExcessKw"),
    maxShortfallKw: parseMetricQuantiles(o.maxShortfallKw, "maxShortfallKw"),
    abstentionRatePct: parseMetricQuantiles(o.abstentionRatePct, "abstentionRatePct"),
    maeKw: parseMetricQuantiles(o.maeKw, "maeKw"),
    rmseKw: parseMetricQuantiles(o.rmseKw, "rmseKw"),
  };
}

function parseLeaderboardEntry(raw: unknown): ModelsLeaderboardEntry {
  const o = asObj(raw, "leaderboard entry");
  return {
    modelAlias: reqStr(o, "modelAlias"), modelName: reqStr(o, "modelName"),
    modelVersion: reqStr(o, "modelVersion"), modelKind: reqEnum(o, "modelKind", MODELS_KINDS),
    seriesId: reqStr(o, "seriesId"), horizonSeconds: reqInt(o, "horizonSeconds", 1),
    targetQuantile: reqUnitOpen(o, "targetQuantile"),
    meanPinballKw: optFin(o, "meanPinballKw", 0), normalizedPinballPct: optFin(o, "normalizedPinballPct", 0),
    pinballSkillScore: optFin(o, "pinballSkillScore"), fallbackPinballKw: optFin(o, "fallbackPinballKw", 0),
    coveragePct: optFin(o, "coveragePct", 0, 100), exceedanceCount: reqInt(o, "exceedanceCount", 0),
    exceedanceRatePct: optFin(o, "exceedanceRatePct", 0, 100), meanExcessKw: optFin(o, "meanExcessKw", 0),
    meanShortfallKw: optFin(o, "meanShortfallKw", 0), maxShortfallKw: optFin(o, "maxShortfallKw", 0),
    abstentionRatePct: optFin(o, "abstentionRatePct", 0, 100), maeKw: optFin(o, "maeKw", 0),
    rmseKw: optFin(o, "rmseKw", 0), meanBiasKw: optFin(o, "meanBiasKw"),
    evaluatedSlots: reqInt(o, "evaluatedSlots", 0), abstainedSlots: reqInt(o, "abstainedSlots", 0),
    totalSlots: reqInt(o, "totalSlots", 0), fitSeconds: reqFin(o, "fitSeconds", 0),
    predictSeconds: reqFin(o, "predictSeconds", 0), peakRssMb: optFin(o, "peakRssMb", 0),
    foldCount: reqInt(o, "foldCount", 0),
    runId: o.runId === undefined ? null : optStr(o, "runId"),
    evaluatedUtc: o.evaluatedUtc === undefined || o.evaluatedUtc === null ? null : reqInt(o, "evaluatedUtc", 0),
    subsetStartUtc: o.subsetStartUtc === undefined || o.subsetStartUtc === null ? null : reqInt(o, "subsetStartUtc", 0),
    subsetEndUtc: o.subsetEndUtc === undefined || o.subsetEndUtc === null ? null : reqInt(o, "subsetEndUtc", 0),
    savedArtifact: o.savedArtifact === null || o.savedArtifact === undefined ? null : parseSavedArtifact(o.savedArtifact),
    monteCarlo: o.monteCarlo === null || o.monteCarlo === undefined ? null : parseMcSummary(o.monteCarlo),
  };
}

function parseTraceDetailPoint(raw: unknown): ModelsTraceDetailPoint {
  const o = asObj(raw, "detailTail point");
  return {
    tsUtc: reqInt(o, "tsUtc", 0), actualKw: optFin(o, "actualKw"),
    forecastKw: optFin(o, "forecastKw"), baselineKw: optFin(o, "baselineKw"),
    isExceedance: reqBool(o, "isExceedance"),
  };
}

function parseTraceHourlyBucket(raw: unknown): ModelsTraceHourlyBucket {
  const o = asObj(raw, "hourly bucket");
  return {
    bucketStartUtc: reqInt(o, "bucketStartUtc", 0), actualMinKw: optFin(o, "actualMinKw"),
    actualMeanKw: optFin(o, "actualMeanKw"), actualMaxKw: optFin(o, "actualMaxKw"),
    forecastAtMaxActualKw: optFin(o, "forecastAtMaxActualKw"), forecastMeanKw: optFin(o, "forecastMeanKw"),
    exceedanceCount: reqInt(o, "exceedanceCount", 0), abstainedCount: reqInt(o, "abstainedCount", 0),
    slotCount: reqInt(o, "slotCount", 0),
    ...(o.evaluatedSlots === undefined ? {} : { evaluatedSlots: reqInt(o, "evaluatedSlots", 0) }),
    ...(o.shortfallSumKw === undefined ? {} : { shortfallSumKw: reqFin(o, "shortfallSumKw", 0) }),
    ...(o.excessSumKw === undefined ? {} : { excessSumKw: reqFin(o, "excessSumKw", 0) }),
    ...(o.maxShortfallKw === undefined ? {} : { maxShortfallKw: optFin(o, "maxShortfallKw", 0) }),
  };
}

function parseTraceExceedance(raw: unknown): ModelsTraceExceedance {
  const o = asObj(raw, "trace exceedance");
  return {
    tsUtc: reqInt(o, "tsUtc", 0), actualKw: reqFin(o, "actualKw"),
    forecastKw: reqFin(o, "forecastKw"), shortfallKw: reqFin(o, "shortfallKw", 0),
  };
}

export function parseModelsTrace(raw: unknown): ModelsTrace {
  const o = asObj(raw, "trace");
  const exceedances = asArr(o.exceedances, "trace.exceedances").map(parseTraceExceedance);
  const totalExceedances = reqInt(o, "totalExceedances", exceedances.length);
  const exceedancesTruncated = reqBool(o, "exceedancesTruncated");
  if (exceedancesTruncated && totalExceedances <= exceedances.length) {
    throw new SchemaValidationError("exceedancesTruncated=true requires totalExceedances > exceedances.length");
  }
  return {
    seriesId: reqStr(o, "seriesId"), modelAlias: reqStr(o, "modelAlias"),
    horizonSeconds: reqInt(o, "horizonSeconds", 1), targetQuantile: reqUnitOpen(o, "targetQuantile"),
    ...(o.bucketSeconds === undefined ? {} : { bucketSeconds: reqInt(o, "bucketSeconds", 1) }),
    ...(o.tracePath === undefined ? {} : { tracePath: reqStr(o, "tracePath") }),
    detailTail: asArr(o.detailTail, "trace.detailTail").map(parseTraceDetailPoint),
    hourly: asArr(o.hourly, "trace.hourly").map(parseTraceHourlyBucket),
    exceedances, totalExceedances, exceedancesTruncated,
  };
}

function parseOptionalStrArr(raw: unknown, label: string): readonly string[] {
  if (raw === undefined || raw === null) return [];
  return asArr(raw, label).map((item, idx) => {
    if (typeof item !== "string" || item.trim() === "") {
      throw new SchemaValidationError(`${label}[${idx}] must be a non-empty string`);
    }
    return item;
  });
}

function parseSkippedModel(raw: unknown): ModelsSkippedModel {
  const o = asObj(raw, "skippedModel");
  return {
    modelAlias: reqStr(o, "modelAlias"), modelName: reqStr(o, "modelName"),
    modelKind: reqEnum(o, "modelKind", MODELS_KINDS),
    horizonSeconds: reqInt(o, "horizonSeconds", 1), reason: reqStr(o, "reason"),
  };
}

function parseOptionalSkipped(raw: unknown, label: string): readonly ModelsSkippedModel[] | undefined {
  if (raw === undefined || raw === null) return undefined;
  return asArr(raw, label).map(parseSkippedModel);
}

function parseModelsHorizonSummary(raw: unknown): ModelsHorizonSummary {
  const o = asObj(raw, "models horizon entry");
  return {
    slug: reqStr(o, "slug"), horizonSeconds: reqInt(o, "horizonSeconds", 1), label: reqStr(o, "label"),
    sectionId: reqStr(o, "sectionId"), dataPath: reqStr(o, "dataPath"),
    status: reqEnum(o, "status", SECTION_STATUSES) as SectionStatus,
    generatedAt: reqIso(o, "generatedAt"), summary: reqStr(o, "summary", true),
    modelCount: reqInt(o, "modelCount", 0), skippedCount: reqInt(o, "skippedCount", 0),
    bestModelAlias: optStr(o, "bestModelAlias"),
  };
}

function parseLatestRun(raw: unknown): ModelsLatestRun {
  const o = asObj(raw, "latestRun");
  const specSha256 = reqStr(o, "specSha256");
  if (!SHA256_RE.test(specSha256)) throw new SchemaValidationError("specSha256 must be a 64-char hex digest");
  const startedUtc = reqInt(o, "startedUtc", 0);
  const completedUtc = reqInt(o, "completedUtc", startedUtc);
  const skippedModels = parseOptionalSkipped(o.skippedModels, "latestRun.skippedModels");
  return {
    runId: reqStr(o, "runId"), specName: reqStr(o, "specName"), specSha256,
    mode: reqEnum(o, "mode", MODELS_RUN_MODES), startedUtc, completedUtc,
    startedPacific: reqIso(o, "startedPacific"), completedPacific: reqIso(o, "completedPacific"),
    subsetStartUtc: o.subsetStartUtc === undefined || o.subsetStartUtc === null ? null : reqInt(o, "subsetStartUtc", 0),
    subsetEndUtc: o.subsetEndUtc === undefined || o.subsetEndUtc === null ? null : reqInt(o, "subsetEndUtc", 0),
    seriesIds: asNonEmptyStrArr(o.seriesIds, "latestRun.seriesIds"),
    horizonsSeconds: asPosIntArr(o.horizonsSeconds, "latestRun.horizonsSeconds"),
    targetQuantiles: asUnitOpenArr(o.targetQuantiles, "latestRun.targetQuantiles"),
    includePersistenceBaseline: reqBool(o, "includePersistenceBaseline"),
    failedModels: parseOptionalStrArr(o.failedModels, "latestRun.failedModels"),
    ...(skippedModels === undefined ? {} : { skippedModels }),
  };
}

function parseRecentRun(raw: unknown): ModelsRecentRun {
  const o = asObj(raw, "recentRun");
  const startedUtc = reqInt(o, "startedUtc", 0);
  const completedUtc = reqInt(o, "completedUtc", startedUtc);
  return {
    runId: reqStr(o, "runId"), specName: reqStr(o, "specName"),
    mode: reqEnum(o, "mode", MODELS_RUN_MODES), startedUtc, completedUtc,
    completedPacific: reqIso(o, "completedPacific"),
    seriesCount: reqInt(o, "seriesCount", 0), modelCount: reqInt(o, "modelCount", 0),
    resultCount: reqInt(o, "resultCount", 0),
    bestModelAlias: optStr(o, "bestModelAlias"), bestSeriesId: optStr(o, "bestSeriesId"),
    bestMeanPinballKw: optFin(o, "bestMeanPinballKw", 0), bestCoveragePct: optFin(o, "bestCoveragePct", 0, 100),
  };
}

export function parseModelsPayload(raw: unknown): ModelsPayload {
  const o = asObj(raw, "models payload");
  const skippedModels = parseOptionalSkipped(o.skippedModels, "skippedModels");
  const horizons = o.horizons === undefined ? undefined : asArr(o.horizons, "horizons").map(parseModelsHorizonSummary);
  return {
    schemaVersion: reqInt(o, "schemaVersion", 1, 1), timezone: reqStr(o, "timezone"),
    ...(o.horizonSeconds === undefined ? {} : { horizonSeconds: reqInt(o, "horizonSeconds", 1) }),
    ...(o.horizonSlug === undefined ? {} : { horizonSlug: reqStr(o, "horizonSlug") }),
    latestRun: parseLatestRun(o.latestRun),
    leaderboard: asArr(o.leaderboard, "leaderboard").map(parseLeaderboardEntry),
    traces: asArr(o.traces, "traces").map(parseModelsTrace),
    ...(skippedModels === undefined ? {} : { skippedModels }),
    ...(horizons === undefined ? {} : { horizons }),
    monteCarloDistributions: asArr(o.monteCarloDistributions, "monteCarloDistributions").map(parseMcDistribution),
    recentRuns: asArr(o.recentRuns, "recentRuns").map(parseRecentRun),
  };
}
