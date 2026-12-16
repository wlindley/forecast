import {
  ACTIVE_MODEL_WINDOW_KEYS,
  SchemaValidationError,
  type ActiveForecasterTimelineEntry,
  type ActiveModelDetailPoint,
  type ActiveModelExceedance,
  type ActiveModelHourlyBucket,
  type ActiveModelObjective,
  type ActiveModelObjectiveTransition,
  type ActiveModelPayload,
  type ActiveModelSeriesPayload,
  type ActiveModelWindowKey,
  type ActiveModelWindowSummary,
} from "./types";

const asObj = (v: unknown, label: string): Record<string, unknown> => {
  if (typeof v !== "object" || v === null || Array.isArray(v)) throw new SchemaValidationError(`${label} must be a JSON object`);
  return v as Record<string, unknown>;
};
const asArr = (v: unknown, label: string): unknown[] => {
  if (!Array.isArray(v)) throw new SchemaValidationError(`${label} must be an array`);
  return v;
};
const reqStr = (o: Record<string, unknown>, k: string, allowEmpty = false): string => {
  const v = o[k];
  if (typeof v !== "string" || (!allowEmpty && v.trim() === "")) throw new SchemaValidationError(`${k} must be a non-empty string`);
  return v;
};
const optStr = (o: Record<string, unknown>, k: string): string | null => {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "string" || v.trim() === "") throw new SchemaValidationError(`${k} must be a non-empty string or null`);
  return v;
};
const reqInt = (o: Record<string, unknown>, k: string, min = 0): number => {
  const v = o[k];
  if (typeof v !== "number" || !Number.isInteger(v) || v < min) throw new SchemaValidationError(`${k} must be an integer >= ${min}`);
  return v;
};
const optInt = (o: Record<string, unknown>, k: string, min = 0): number | null => {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "number" || !Number.isInteger(v) || v < min) throw new SchemaValidationError(`${k} must be an integer >= ${min} or null`);
  return v;
};
const reqFin = (o: Record<string, unknown>, k: string, min = -Infinity, max = Infinity): number => {
  const v = o[k];
  if (typeof v !== "number" || !Number.isFinite(v) || v < min || v > max) throw new SchemaValidationError(`${k} out of range`);
  return v;
};
const optFin = (o: Record<string, unknown>, k: string, min = -Infinity, max = Infinity): number | null => {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "number" || !Number.isFinite(v) || v < min || v > max) throw new SchemaValidationError(`${k} out of range`);
  return v;
};
const reqBool = (o: Record<string, unknown>, k: string): boolean => {
  const v = o[k];
  if (typeof v !== "boolean") throw new SchemaValidationError(`${k} must be a boolean`);
  return v;
};
const reqUnitInterval = (o: Record<string, unknown>, k: string): number => {
  const v = reqFin(o, k);
  if (v <= 0 || v >= 1) throw new SchemaValidationError(`${k} must be strictly in (0, 1)`);
  return v;
};
const optUnitInterval = (o: Record<string, unknown>, k: string): number | null => {
  const v = optFin(o, k);
  if (v === null) return null;
  if (v <= 0 || v >= 1) throw new SchemaValidationError(`${k} must be strictly in (0, 1)`);
  return v;
};

function parseObjective(raw: unknown): ActiveModelObjective {
  const o = asObj(raw, "objective");
  return {
    name: reqStr(o, "name"), quantile: reqUnitInterval(o, "quantile"),
    shortfallWeight: reqUnitInterval(o, "shortfallWeight"), excessWeight: reqUnitInterval(o, "excessWeight"),
    ratioLabel: reqStr(o, "ratioLabel"), unit: reqStr(o, "unit"), lowerIsBetter: reqBool(o, "lowerIsBetter"),
  };
}

function parseObjectiveTransition(raw: unknown): ActiveModelObjectiveTransition {
  const o = asObj(raw, "objectiveTransition");
  return {
    tsUtc: reqInt(o, "tsUtc", 0),
    fromQuantile: reqUnitInterval(o, "fromQuantile"),
    toQuantile: reqUnitInterval(o, "toQuantile"),
    fromRatioLabel: reqStr(o, "fromRatioLabel"),
    toRatioLabel: reqStr(o, "toRatioLabel"),
  };
}

function parseEntry(raw: unknown): ActiveForecasterTimelineEntry {
  const o = asObj(raw, "timeline entry");
  const pacific = reqStr(o, "effectiveFromPacific");
  if (Number.isNaN(Date.parse(pacific))) throw new SchemaValidationError("effectiveFromPacific must be an ISO timestamp");
  return {
    forecasterId: reqStr(o, "forecasterId"), modelName: reqStr(o, "modelName"), modelVersion: reqStr(o, "modelVersion"),
    effectiveFromUtc: reqInt(o, "effectiveFromUtc", 0), effectiveFromPacific: pacific,
    recordedAtUtc: reqInt(o, "recordedAtUtc", 0), artifactId: optStr(o, "artifactId"), reason: reqStr(o, "reason", true),
  };
}

function parseWindow(raw: unknown, expectedKey: ActiveModelWindowKey): ActiveModelWindowSummary {
  const o = asObj(raw, `windows.${expectedKey}`);
  const windowKey = reqStr(o, "windowKey");
  if (windowKey !== expectedKey) throw new SchemaValidationError(`windowKey must equal ${expectedKey}`);
  const startUtc = reqInt(o, "startUtc", 0);
  const endUtc = reqInt(o, "endUtc", startUtc);
  return {
    windowKey: expectedKey, windowSeconds: reqInt(o, "windowSeconds", 1), startUtc, endUtc,
    totalSlots: reqInt(o, "totalSlots", 0), scoredSlots: reqInt(o, "scoredSlots", 0),
    evaluatedSlots: reqInt(o, "evaluatedSlots", 0), abstainedSlots: reqInt(o, "abstainedSlots", 0),
    missingActualSlots: reqInt(o, "missingActualSlots", 0), coveredSlots: reqInt(o, "coveredSlots", 0),
    exceedanceCount: reqInt(o, "exceedanceCount", 0), coveragePct: optFin(o, "coveragePct", 0, 100),
    abstentionRatePct: optFin(o, "abstentionRatePct", 0, 100), meanPinballKw: optFin(o, "meanPinballKw", 0),
    normalizedPinballPct: optFin(o, "normalizedPinballPct", 0), meanExcessKw: optFin(o, "meanExcessKw", 0),
    meanExcessPct: optFin(o, "meanExcessPct", 0), maxShortfallKw: optFin(o, "maxShortfallKw", 0),
    meanActualKw: optFin(o, "meanActualKw"),
  };
}

function parseDetailPoint(raw: unknown): ActiveModelDetailPoint {
  const o = asObj(raw, "detail24h point");
  return {
    tsUtc: reqInt(o, "tsUtc", 0), actualKw: optFin(o, "actualKw"), forecastKw: optFin(o, "forecastKw"),
    forecasterId: optStr(o, "forecasterId"), isExceedance: reqBool(o, "isExceedance"),
    targetQuantile: optUnitInterval(o, "targetQuantile"),
  };
}

function parseHourlyBucket(raw: unknown): ActiveModelHourlyBucket {
  const o = asObj(raw, "hourly30d bucket");
  return {
    bucketStartUtc: reqInt(o, "bucketStartUtc", 0), actualMinKw: optFin(o, "actualMinKw"),
    actualMeanKw: optFin(o, "actualMeanKw"), actualMaxKw: optFin(o, "actualMaxKw"),
    forecastAtMaxActualKw: optFin(o, "forecastAtMaxActualKw"), forecastMeanKw: optFin(o, "forecastMeanKw"),
    forecasterId: optStr(o, "forecasterId"), targetQuantile: optUnitInterval(o, "targetQuantile"),
    exceedanceCount: reqInt(o, "exceedanceCount", 0),
    abstainedCount: reqInt(o, "abstainedCount", 0), slotCount: reqInt(o, "slotCount", 0),
  };
}

function parseExceedance(raw: unknown): ActiveModelExceedance {
  const o = asObj(raw, "exceedance");
  return {
    tsUtc: reqInt(o, "tsUtc", 0), actualKw: reqFin(o, "actualKw"), forecastKw: reqFin(o, "forecastKw"),
    shortfallKw: reqFin(o, "shortfallKw", 0), forecasterId: optStr(o, "forecasterId"),
  };
}

function parseSeries(raw: unknown): ActiveModelSeriesPayload {
  const o = asObj(raw, "series");
  const winObj = asObj(o.windows, "series.windows");
  const windows = {} as Record<ActiveModelWindowKey, ActiveModelWindowSummary>;
  for (const k of ACTIVE_MODEL_WINDOW_KEYS) windows[k] = parseWindow(winObj[k], k);
  const exceedances30d = asArr(o.exceedances30d, "exceedances30d").map(parseExceedance);
  const totalExceedances30d = reqInt(o, "totalExceedances30d", exceedances30d.length);
  return {
    seriesId: reqStr(o, "seriesId"), source: reqStr(o, "source"), level: reqStr(o, "level"),
    key: optStr(o, "key"), label: reqStr(o, "label"), shortLabel: reqStr(o, "shortLabel"),
    latestActualUtc: optInt(o, "latestActualUtc", 0), referenceMeanActualKw: optFin(o, "referenceMeanActualKw"),
    windows, detail24h: asArr(o.detail24h, "detail24h").map(parseDetailPoint),
    hourly30d: asArr(o.hourly30d, "hourly30d").map(parseHourlyBucket),
    exceedances30d, totalExceedances30d, exceedancesTruncated: reqBool(o, "exceedancesTruncated"),
  };
}

export function parseActiveModelPayload(raw: unknown): ActiveModelPayload {
  const o = asObj(raw, "active_model payload");
  const activeForecaster =
    o.activeForecaster === null || o.activeForecaster === undefined ? null : parseEntry(o.activeForecaster);
  const objectiveTransitions = o.objectiveTransitions === undefined || o.objectiveTransitions === null
    ? []
    : asArr(o.objectiveTransitions, "objectiveTransitions").map(parseObjectiveTransition);
  return {
    schemaVersion: reqInt(o, "schemaVersion", 1), timezone: reqStr(o, "timezone"),
    horizonSeconds: reqInt(o, "horizonSeconds", 1), targetQuantile: reqUnitInterval(o, "targetQuantile"),
    windowDays: reqInt(o, "windowDays", 1), asOfUtc: reqInt(o, "asOfUtc", 0),
    objective: parseObjective(o.objective), objectiveTransitions, activeForecaster,
    timeline: asArr(o.timeline, "timeline").map(parseEntry),
    series: asArr(o.series, "series").map(parseSeries),
  };
}
