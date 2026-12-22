import {
  ACTIVE_MODEL_WINDOW_KEYS,
  SECTION_STATUSES,
  SchemaValidationError,
  type ActiveForecasterTimelineEntry,
  type ActiveModelBlendedWindow,
  type ActiveModelDetailPoint,
  type ActiveModelExceedance,
  type ActiveModelForwardBucket,
  type ActiveModelForwardOutlook,
  type ActiveModelForwardPoint,
  type ActiveModelHeadroomPoint,
  type ActiveModelHorizonSummary,
  type ActiveModelHourlyBucket,
  type ActiveModelObjective,
  type ActiveModelPayload,
  type ActiveModelSeriesPayload,
  type ActiveModelTraceShard,
  type ActiveModelWindowKey,
  type ActiveModelWindowSummary,
  type SectionStatus,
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

function parseObjective(raw: unknown): ActiveModelObjective {
  const o = asObj(raw, "objective");
  return {
    name: reqStr(o, "name"), quantile: reqUnitInterval(o, "quantile"),
    shortfallWeight: reqUnitInterval(o, "shortfallWeight"), excessWeight: reqUnitInterval(o, "excessWeight"),
    ratioLabel: reqStr(o, "ratioLabel"), unit: reqStr(o, "unit"), lowerIsBetter: reqBool(o, "lowerIsBetter"),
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
  };
}

function parseHourlyBucket(raw: unknown): ActiveModelHourlyBucket {
  const o = asObj(raw, "hourly30d bucket");
  return {
    bucketStartUtc: reqInt(o, "bucketStartUtc", 0), actualMinKw: optFin(o, "actualMinKw"),
    actualMeanKw: optFin(o, "actualMeanKw"), actualMaxKw: optFin(o, "actualMaxKw"),
    forecastAtMaxActualKw: optFin(o, "forecastAtMaxActualKw"), forecastMeanKw: optFin(o, "forecastMeanKw"),
    forecasterId: optStr(o, "forecasterId"), exceedanceCount: reqInt(o, "exceedanceCount", 0),
    abstainedCount: reqInt(o, "abstainedCount", 0), slotCount: reqInt(o, "slotCount", 0),
    ...(o.evaluatedSlots === undefined ? {} : { evaluatedSlots: reqInt(o, "evaluatedSlots", 0) }),
    ...(o.shortfallSumKw === undefined ? {} : { shortfallSumKw: reqFin(o, "shortfallSumKw", 0) }),
    ...(o.excessSumKw === undefined ? {} : { excessSumKw: reqFin(o, "excessSumKw", 0) }),
    ...(o.maxShortfallKw === undefined ? {} : { maxShortfallKw: optFin(o, "maxShortfallKw", 0) }),
    ...(o.pinballSumKw === undefined ? {} : { pinballSumKw: reqFin(o, "pinballSumKw", 0) }),
  };
}

function parseExceedance(raw: unknown): ActiveModelExceedance {
  const o = asObj(raw, "exceedance");
  return {
    tsUtc: reqInt(o, "tsUtc", 0), actualKw: reqFin(o, "actualKw"), forecastKw: reqFin(o, "forecastKw"),
    shortfallKw: reqFin(o, "shortfallKw", 0), forecasterId: optStr(o, "forecasterId"),
  };
}

function parseForwardPoint(raw: unknown): ActiveModelForwardPoint {
  const o = asObj(raw, "forwardOutlook point");
  return {
    tsUtc: reqInt(o, "tsUtc", 0), forecastKw: reqFin(o, "forecastKw"),
    forecasterId: optStr(o, "forecasterId"), originUtc: reqInt(o, "originUtc", 0),
  };
}

function parseForwardBucket(raw: unknown): ActiveModelForwardBucket {
  const o = asObj(raw, "forwardOutlook bucket");
  return {
    bucketStartUtc: reqInt(o, "bucketStartUtc", 0), forecastMinKw: reqFin(o, "forecastMinKw"),
    forecastMeanKw: reqFin(o, "forecastMeanKw"), forecastMaxKw: reqFin(o, "forecastMaxKw"),
    slotCount: reqInt(o, "slotCount", 1), forecasterId: optStr(o, "forecasterId"),
  };
}

function parseForwardOutlook(raw: unknown): ActiveModelForwardOutlook {
  const o = asObj(raw, "forwardOutlook");
  const startUtc = reqInt(o, "startUtc", 0);
  return {
    startUtc, endUtc: reqInt(o, "endUtc", startUtc), resolutionSeconds: reqInt(o, "resolutionSeconds", 1),
    slotCount: reqInt(o, "slotCount", 0), latestOriginUtc: optInt(o, "latestOriginUtc", 0),
    maxForecastKw: optFin(o, "maxForecastKw"), maxForecastUtc: optInt(o, "maxForecastUtc", 0),
    meanForecastKw: optFin(o, "meanForecastKw"),
    points: asArr(o.points, "forwardOutlook.points").map(parseForwardPoint),
    buckets: asArr(o.buckets, "forwardOutlook.buckets").map(parseForwardBucket),
  };
}

function parseBlendedWindow(raw: unknown, expectedKey: ActiveModelWindowKey): ActiveModelBlendedWindow {
  const o = asObj(raw, `blendedWindows.${expectedKey}`);
  return {
    windowKey: expectedKey, seriesCount: reqInt(o, "seriesCount", 0),
    coveragePct: optFin(o, "coveragePct", 0, 100), normalizedPinballPct: optFin(o, "normalizedPinballPct", 0),
    meanPinballKw: optFin(o, "meanPinballKw", 0), abstentionRatePct: optFin(o, "abstentionRatePct", 0, 100),
    exceedanceCount: reqInt(o, "exceedanceCount", 0), evaluatedSlots: reqInt(o, "evaluatedSlots", 0),
    scoredSlots: reqInt(o, "scoredSlots", 0), maxShortfallKw: optFin(o, "maxShortfallKw", 0),
  };
}

function parseHeadroomPoint(raw: unknown): ActiveModelHeadroomPoint {
  const o = asObj(raw, "headroom30d point");
  return {
    bucketStartUtc: reqInt(o, "bucketStartUtc", 0),
    minMarginPct: reqFin(o, "minMarginPct"),
    medianMarginPct: reqFin(o, "medianMarginPct"),
    maxMarginPct: reqFin(o, "maxMarginPct"),
    exceedanceCount: reqInt(o, "exceedanceCount", 0),
    seriesCount: reqInt(o, "seriesCount", 1),
  };
}

function parseHeadroomSpark(raw: unknown): readonly number[] {
  return asArr(raw, "headroomSpark30d").map((item, idx) => {
    if (typeof item !== "number" || !Number.isFinite(item)) {
      throw new SchemaValidationError(`headroomSpark30d[${idx}] must be a finite number`);
    }
    return item;
  });
}

function parseHorizonSummary(raw: unknown): ActiveModelHorizonSummary {
  const o = asObj(raw, "horizons entry");
  const status = reqStr(o, "status") as SectionStatus;
  if (!SECTION_STATUSES.includes(status)) throw new SchemaValidationError(`invalid horizon status: ${status}`);
  return {
    slug: reqStr(o, "slug"), horizonSeconds: reqInt(o, "horizonSeconds", 1), label: reqStr(o, "label"),
    sectionId: reqStr(o, "sectionId"), dataPath: reqStr(o, "dataPath"), status,
    generatedAt: reqStr(o, "generatedAt"), summary: reqStr(o, "summary", true),
    activeForecasterId: optStr(o, "activeForecasterId"), coverage30dPct: optFin(o, "coverage30dPct", 0, 100),
    normalizedPinball30dPct: optFin(o, "normalizedPinball30dPct", 0), exceedances30d: optInt(o, "exceedances30d", 0),
    ...(o.evaluatedSlots30d === undefined ? {} : { evaluatedSlots30d: optInt(o, "evaluatedSlots30d", 0) }),
    ...(o.scoredSlots30d === undefined ? {} : { scoredSlots30d: optInt(o, "scoredSlots30d", 0) }),
    ...(o.headroomSpark30d === undefined ? {} : { headroomSpark30d: parseHeadroomSpark(o.headroomSpark30d) }),
  };
}

function parseSeries(raw: unknown): ActiveModelSeriesPayload {
  const o = asObj(raw, "series");
  const winObj = asObj(o.windows, "series.windows");
  const windows = {} as Record<ActiveModelWindowKey, ActiveModelWindowSummary>;
  for (const k of ACTIVE_MODEL_WINDOW_KEYS) windows[k] = parseWindow(winObj[k], k);
  const exceedances30d = asArr(o.exceedances30d, "exceedances30d").map(parseExceedance);
  const totalExceedances30d = reqInt(o, "totalExceedances30d", exceedances30d.length);
  const forwardOutlook = o.forwardOutlook === undefined || o.forwardOutlook === null ? undefined : parseForwardOutlook(o.forwardOutlook);
  return {
    seriesId: reqStr(o, "seriesId"), source: reqStr(o, "source"), level: reqStr(o, "level"),
    key: optStr(o, "key"), label: reqStr(o, "label"), shortLabel: reqStr(o, "shortLabel"),
    latestActualUtc: optInt(o, "latestActualUtc", 0), referenceMeanActualKw: optFin(o, "referenceMeanActualKw"),
    ...(o.referenceMeanAbsActualKw === undefined ? {} : { referenceMeanAbsActualKw: optFin(o, "referenceMeanAbsActualKw", 0) }),
    ...(o.bucketSeconds === undefined ? {} : { bucketSeconds: reqInt(o, "bucketSeconds", 1) }),
    ...(o.tracePath === undefined ? {} : { tracePath: reqStr(o, "tracePath") }),
    windows, detail24h: asArr(o.detail24h, "detail24h").map(parseDetailPoint),
    hourly30d: asArr(o.hourly30d, "hourly30d").map(parseHourlyBucket),
    exceedances30d, totalExceedances30d, exceedancesTruncated: reqBool(o, "exceedancesTruncated"),
    ...(forwardOutlook === undefined ? {} : { forwardOutlook }),
  };
}

export function parseActiveModelTraceShard(raw: unknown): ActiveModelTraceShard {
  const o = asObj(raw, "active_model trace shard");
  const exceedances30d = asArr(o.exceedances30d, "exceedances30d").map(parseExceedance);
  const totalExceedances30d = reqInt(o, "totalExceedances30d", exceedances30d.length);
  const forwardOutlook = o.forwardOutlook === undefined || o.forwardOutlook === null ? undefined : parseForwardOutlook(o.forwardOutlook);
  return {
    seriesId: reqStr(o, "seriesId"),
    ...(o.bucketSeconds === undefined ? {} : { bucketSeconds: reqInt(o, "bucketSeconds", 1) }),
    detail24h: asArr(o.detail24h, "detail24h").map(parseDetailPoint),
    hourly30d: asArr(o.hourly30d, "hourly30d").map(parseHourlyBucket),
    exceedances30d, totalExceedances30d, exceedancesTruncated: reqBool(o, "exceedancesTruncated"),
    ...(forwardOutlook === undefined ? {} : { forwardOutlook }),
  };
}

export function parseActiveModelPayload(raw: unknown): ActiveModelPayload {
  const o = asObj(raw, "active_model payload");
  const activeForecaster =
    o.activeForecaster === null || o.activeForecaster === undefined ? null : parseEntry(o.activeForecaster);
  let blendedWindows: Record<ActiveModelWindowKey, ActiveModelBlendedWindow> | undefined;
  if (o.blendedWindows !== undefined && o.blendedWindows !== null) {
    const bwObj = asObj(o.blendedWindows, "blendedWindows");
    blendedWindows = {} as Record<ActiveModelWindowKey, ActiveModelBlendedWindow>;
    for (const k of ACTIVE_MODEL_WINDOW_KEYS) {
      if (bwObj[k] !== undefined) blendedWindows[k] = parseBlendedWindow(bwObj[k], k);
    }
  }
  const horizons = o.horizons === undefined ? undefined : asArr(o.horizons, "horizons").map(parseHorizonSummary);
  const headroom30d =
    o.headroom30d === undefined || o.headroom30d === null
      ? undefined
      : asArr(o.headroom30d, "headroom30d").map(parseHeadroomPoint);
  return {
    schemaVersion: reqInt(o, "schemaVersion", 1), timezone: reqStr(o, "timezone"),
    horizonSeconds: reqInt(o, "horizonSeconds", 1),
    ...(o.horizonSlug === undefined ? {} : { horizonSlug: reqStr(o, "horizonSlug") }),
    targetQuantile: reqUnitInterval(o, "targetQuantile"),
    windowDays: reqInt(o, "windowDays", 1), asOfUtc: reqInt(o, "asOfUtc", 0),
    objective: parseObjective(o.objective), activeForecaster,
    timeline: asArr(o.timeline, "timeline").map(parseEntry),
    ...(blendedWindows === undefined ? {} : { blendedWindows }),
    ...(horizons === undefined ? {} : { horizons }),
    ...(headroom30d === undefined ? {} : { headroom30d }),
    series: asArr(o.series, "series").map(parseSeries),
  };
}
