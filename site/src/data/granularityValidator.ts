import { asArr, asObj, optFin, reqInt, reqStr } from "./jsonPrimitives";
import {
  GRANULARITY_METRIC_KEYS,
  type DataGranularityPayload,
  type GranularityLevelBlock,
  type GranularityLevelOverview,
  type GranularityLevelWindow,
  type GranularityMetricKey,
  type GranularitySeriesRow,
  type GranularitySourceBlock,
  type GranularityWindowBounds,
  type GranularityWindowKey,
  type MetricTriplet,
} from "./granularityTypes";
import { SchemaValidationError } from "./types";

const WINDOW_KEYS: readonly GranularityWindowKey[] = ["7d", "30d"];

function reqBool(o: Record<string, unknown>, k: string): boolean {
  const v = o[k];
  if (typeof v !== "boolean") throw new SchemaValidationError(`${k} must be a boolean`);
  return v;
}

function parseTriplet(raw: unknown, label: string): MetricTriplet {
  const arr = asArr(raw, label);
  if (arr.length !== 3) throw new SchemaValidationError(`${label} must have 3 elements`);
  const out = arr.map((v, idx) => {
    if (v === null || v === undefined) return null;
    if (typeof v !== "number" || !Number.isFinite(v)) {
      throw new SchemaValidationError(`${label}[${idx}] must be finite number or null`);
    }
    return v;
  });
  return [out[0] ?? null, out[1] ?? null, out[2] ?? null];
}

function parseRow(raw: unknown): GranularitySeriesRow {
  const o = asObj(raw, "granularity row");
  const metrics = {} as Record<GranularityMetricKey, number | null>;
  for (const k of GRANULARITY_METRIC_KEYS) {
    metrics[k] = optFin(o, k);
  }
  return {
    key: reqStr(o, "key"),
    label: reqStr(o, "label"),
    emb: reqBool(o, "emb"),
    actMin: reqInt(o, "actMin", 0),
    actMax: reqInt(o, "actMax", 0),
    min: optFin(o, "min"),
    metrics,
  };
}

function parseOverview(raw: unknown): GranularityLevelOverview {
  const o = asObj(raw, "overview");
  const mObj = asObj(o.metrics, "overview.metrics");
  const metrics = {} as Record<GranularityMetricKey, MetricTriplet>;
  for (const k of GRANULARITY_METRIC_KEYS) {
    metrics[k] = mObj[k] === undefined ? [null, null, null] : parseTriplet(mObj[k], `overview.metrics.${k}`);
  }
  return {
    total: reqInt(o, "total", 0),
    eligible: reqInt(o, "eligible", 0),
    incomplete: reqInt(o, "incomplete", 0),
    negP50: reqInt(o, "negP50", 0),
    embedded: reqInt(o, "embedded", 0),
    metrics,
  };
}

function parseTraces(raw: unknown): Readonly<Record<string, readonly (number | null)[]>> {
  const o = asObj(raw, "traces");
  const out: Record<string, readonly (number | null)[]> = {};
  for (const [k, val] of Object.entries(o)) {
    const arr = asArr(val, `traces.${k}`);
    out[k] = arr.map((v, idx) => {
      if (v === null || v === undefined) return null;
      if (typeof v !== "number" || !Number.isFinite(v)) {
        throw new SchemaValidationError(`traces.${k}[${idx}] must be finite number or null`);
      }
      return v;
    });
  }
  return out;
}

function parseLevel(raw: unknown): GranularityLevelBlock {
  const o = asObj(raw, "level");
  const wObj = asObj(o.windows, "level.windows");
  const windows: Partial<Record<GranularityWindowKey, GranularityLevelWindow>> = {};
  for (const wk of WINDOW_KEYS) {
    if (wObj[wk] !== undefined) {
      const wItem = asObj(wObj[wk], `level.windows.${wk}`);
      windows[wk] = {
        overview: parseOverview(wItem.overview),
        rows: asArr(wItem.rows, `level.windows.${wk}.rows`).map(parseRow),
      };
    }
  }
  return {
    level: reqStr(o, "level"),
    label: reqStr(o, "label"),
    guarded: reqBool(o, "guarded"),
    windows,
    traces: parseTraces(o.traces),
  };
}

function parseSource(raw: unknown): GranularitySourceBlock {
  const o = asObj(raw, "source");
  return {
    sourceId: reqStr(o, "sourceId"),
    displayName: reqStr(o, "displayName"),
    timezone: reqStr(o, "timezone"),
    attribution: typeof o.attribution === "string" ? o.attribution : "",
    allowPublicEntityIds: reqBool(o, "allowPublicEntityIds"),
    defaultLevel: reqStr(o, "defaultLevel"),
    levels: asArr(o.levels, "source.levels").map(parseLevel),
  };
}

export function parseDataGranularityPayload(raw: unknown): DataGranularityPayload {
  const o = asObj(raw, "data_granularity payload");
  const schemaVersion = reqInt(o, "schemaVersion", 1);
  if (schemaVersion !== 1) throw new SchemaValidationError(`Unsupported data_granularity schemaVersion: ${schemaVersion}`);
  const winObj = asObj(o.windows, "windows");
  const windows = {} as Record<GranularityWindowKey, GranularityWindowBounds>;
  for (const wk of WINDOW_KEYS) {
    const b = asObj(winObj[wk], `windows.${wk}`);
    windows[wk] = { startUtc: reqInt(b, "startUtc", 0), endUtc: reqInt(b, "endUtc", 0) };
  }
  const tg = asObj(o.traceGrid, "traceGrid");
  return {
    schemaVersion,
    anchorUtc: reqInt(o, "anchorUtc", 0),
    windows,
    traceGrid: { startUtc: reqInt(tg, "startUtc", 0), stepSeconds: reqInt(tg, "stepSeconds", 1), count: reqInt(tg, "count", 1) },
    sources: asArr(o.sources, "sources").map(parseSource),
  };
}
