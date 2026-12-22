import type {
  ActiveModelHorizonSummary,
  ActiveModelPayload,
  ActiveModelSeriesPayload,
  ModelsHorizonSummary,
  ModelsPayload,
  ModelsTrace,
  SectionSnapshot,
  SectionStatus,
} from "../../data/types";
import { parseActiveModelPayload, parseActiveModelTraceShard } from "../../data/activeModelValidator";
import { parseModelsPayload, parseModelsTrace } from "../../data/modelsValidator";
import { inferAbstainedSlots } from "./formatters";
import { isSeriesScored, resolveHorizonSparkline, type ForecastWindow } from "./headroomModel";

export const CANONICAL_HORIZONS = ["1h", "1w", "1m"] as const;
export type HorizonSlug = (typeof CANONICAL_HORIZONS)[number];
export type ActiveForecastMode = "blended" | "multi" | "single";
export type PhoneForecastTab = "active" | "leaderboard" | "compare";

export interface ParsedSectionState<T> {
  readonly phase: "loading" | "pending" | "error" | "ready";
  readonly data: T | null;
  readonly message: string | null;
}

export interface HorizonCardView {
  readonly slug: HorizonSlug;
  readonly label: string;
  readonly status: SectionStatus;
  readonly activeForecasterId: string | null;
  readonly wqlPct: number | null;
  readonly coveragePct: number | null;
  readonly breaches: number | null;
  readonly slots: number | null;
  readonly abstainedSlots: number;
  readonly headroomSpark: readonly number[];
  readonly generatedAt: string | null;
  readonly preloadActiveId: string | null;
  readonly preloadActivePath: string | null;
  readonly activeCompanionId: string | null;
  readonly activeCompanionPath: string | null;
  readonly modelsCompanionId: string | null;
  readonly modelsCompanionPath: string | null;
}

export function resolveHorizonSlug(raw: string | undefined, fallback: HorizonSlug = "1h"): HorizonSlug {
  return raw === "1h" || raw === "1w" || raw === "1m" ? raw : fallback;
}

export function resolveActiveMode(raw: string | undefined): ActiveForecastMode {
  if (raw === "outlook" || raw === "single") return "single";
  return raw === "multi" || raw === "blended" ? raw : "blended";
}

export function resolvePhoneTab(raw: string | undefined): PhoneForecastTab {
  return raw === "leaderboard" || raw === "compare" || raw === "active" ? raw : "active";
}

export function resolveForecastWindow(raw: string | undefined, hasDetail24h: boolean): ForecastWindow {
  return raw === "24h" && hasDetail24h ? "24h" : "30d";
}

export function parseActiveModelState(snap: SectionSnapshot | undefined): ParsedSectionState<ActiveModelPayload> {
  if (!snap) return { phase: "loading", data: null, message: "Loading Active Forecaster snapshot…" };
  if (snap.payload.awaitingFirstSnapshot === true || snap.status === "pending") {
    return { phase: "pending", data: null, message: snap.summary || "Awaiting Active Forecaster snapshot." };
  }
  try {
    return { phase: "ready", data: parseActiveModelPayload(snap.payload), message: null };
  } catch (err) {
    return { phase: "error", data: null, message: err instanceof Error ? err.message : "Invalid Active Forecaster payload." };
  }
}

export function parseModelsState(snap: SectionSnapshot | undefined): ParsedSectionState<ModelsPayload> {
  if (!snap) return { phase: "loading", data: null, message: "Loading Model Performance snapshot…" };
  if (snap.payload.awaitingFirstSnapshot === true || snap.status === "pending") {
    return { phase: "pending", data: null, message: snap.summary || "Awaiting Model Performance snapshot." };
  }
  try {
    return { phase: "ready", data: parseModelsPayload(snap.payload), message: null };
  } catch (err) {
    return { phase: "error", data: null, message: err instanceof Error ? err.message : "Invalid Model Performance payload." };
  }
}

export function hydrateActiveSeries(
  series: ActiveModelSeriesPayload,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
): ActiveModelSeriesPayload {
  if (!series.tracePath || !traces[series.tracePath]) return series;
  try {
    const shard = parseActiveModelTraceShard(traces[series.tracePath]);
    return {
      ...series,
      bucketSeconds: shard.bucketSeconds ?? series.bucketSeconds,
      detail24h: shard.detail24h, hourly30d: shard.hourly30d, exceedances30d: shard.exceedances30d,
      totalExceedances30d: shard.totalExceedances30d, exceedancesTruncated: shard.exceedancesTruncated,
      ...(shard.forwardOutlook !== undefined ? { forwardOutlook: shard.forwardOutlook } : {}),
    };
  } catch {
    return series;
  }
}

export function hydrateModelsTrace(
  trace: ModelsTrace,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
): ModelsTrace {
  if (!trace.tracePath || !traces[trace.tracePath]) return trace;
  try {
    return { ...parseModelsTrace(traces[trace.tracePath]), tracePath: trace.tracePath };
  } catch {
    return trace;
  }
}

export function resolveMultiSeriesSelection(
  querySeries: string | undefined,
  allSeries: readonly ActiveModelSeriesPayload[],
  win: ForecastWindow = "30d",
): readonly string[] {
  if (allSeries.length === 0) return [];
  const allIds = allSeries.map((s) => s.seriesId);
  const valid = new Set(allIds);
  const parsed = (querySeries ?? "")
    .split(",").map((s) => s.trim())
    .filter((id, idx, arr) => id.length > 0 && valid.has(id) && arr.indexOf(id) === idx);
  const minCount = Math.min(2, allIds.length);
  if (parsed.length >= minCount) return parsed;
  const scoredIds = allSeries.filter((s) => isSeriesScored(s, win)).map((s) => s.seriesId);
  const target = scoredIds.length > 0 ? Math.min(5, Math.max(minCount, scoredIds.length)) : Math.min(3, allIds.length);
  const out = [...parsed];
  for (const id of scoredIds) {
    if (!out.includes(id) && out.length < target) out.push(id);
  }
  const fallbackTarget = scoredIds.length > 0 ? minCount : target;
  for (const id of allIds) {
    if (!out.includes(id) && out.length < fallbackTarget) out.push(id);
  }
  return out;
}

export function resolveSingleSeriesId(querySingle: string | undefined, allSeriesIds: readonly string[]): string | null {
  if (allSeriesIds.length === 0) return null;
  return querySingle && allSeriesIds.includes(querySingle) ? querySingle : allSeriesIds[0];
}

function resolveCardSpark(
  summarySpark: readonly number[] | undefined,
  primary: ActiveModelPayload | null,
  fallback: ActiveModelPayload | null,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
): readonly number[] {
  const hydratedPrimary = primary ? primary.series.map((s) => hydrateActiveSeries(s, traces)) : undefined;
  const spark = resolveHorizonSparkline(summarySpark, primary, hydratedPrimary);
  if (spark.length >= 2 || !fallback || fallback === primary) return spark;
  return resolveHorizonSparkline(undefined, fallback, fallback.series.map((s) => hydrateActiveSeries(s, traces)));
}

function companionRef(
  isPrimary: boolean,
  summary: { readonly sectionId: string; readonly dataPath: string } | undefined,
  prefix: string,
  slug: HorizonSlug,
): { readonly id: string | null; readonly path: string | null } {
  if (isPrimary) return { id: null, path: null };
  return {
    id: summary?.sectionId ?? `${prefix}_${slug}`,
    path: summary?.dataPath ?? `data/sections/${prefix}_${slug}.json`,
  };
}

function preloadActiveRef(
  summary: { readonly sectionId: string; readonly dataPath: string } | undefined,
  slug: HorizonSlug,
): { readonly id: string | null; readonly path: string | null } {
  const id = summary?.sectionId ?? `active_model_${slug}`;
  const path = summary?.dataPath ?? `data/sections/active_model_${slug}.json`;
  return id === "active_model" ? { id: null, path: null } : { id, path };
}

function resolveCardSlots(
  aSum: ActiveModelHorizonSummary | undefined,
  payload: ActiveModelPayload | null,
): { readonly slots: number | null; readonly abstainedSlots: number } {
  const w30 = payload?.blendedWindows?.["30d"];
  const scored = aSum?.scoredSlots30d ?? w30?.scoredSlots ?? null;
  const evaluated = aSum?.evaluatedSlots30d ?? w30?.evaluatedSlots ?? null;
  const slots = scored !== null && evaluated !== null ? Math.max(scored, evaluated) : (scored ?? evaluated);
  const seriesAbst = payload ? payload.series.reduce((acc, s) => acc + s.windows["30d"].abstainedSlots, 0) : 0;
  return { slots, abstainedSlots: inferAbstainedSlots(scored, evaluated) || seriesAbst };
}

function buildHorizonCard(
  slug: HorizonSlug,
  payload: ActiveModelPayload | null,
  fallbackPayload: ActiveModelPayload | null,
  aSum: ActiveModelHorizonSummary | undefined,
  mSum: ModelsHorizonSummary | undefined,
  isPrimary: boolean,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
): HorizonCardView {
  const w30 = payload?.blendedWindows?.["30d"];
  const aRef = companionRef(isPrimary, aSum, "active_model", slug);
  const mRef = companionRef(isPrimary, mSum, "models", slug);
  const preloadRef = preloadActiveRef(aSum, slug);
  const { slots, abstainedSlots } = resolveCardSlots(aSum, payload);
  return {
    slug, label: aSum?.label ?? mSum?.label ?? slug, status: aSum?.status ?? (payload ? "ok" : "pending"),
    activeForecasterId: aSum?.activeForecasterId ?? payload?.activeForecaster?.forecasterId ?? null,
    wqlPct: aSum?.normalizedPinball30dPct ?? w30?.normalizedPinballPct ?? null,
    coveragePct: aSum?.coverage30dPct ?? w30?.coveragePct ?? null,
    breaches: aSum?.exceedances30d ?? w30?.exceedanceCount ?? null,
    slots, abstainedSlots,
    headroomSpark: resolveCardSpark(aSum?.headroomSpark30d, payload, fallbackPayload, traces),
    generatedAt: aSum?.generatedAt ?? null,
    preloadActiveId: preloadRef.id, preloadActivePath: preloadRef.path,
    activeCompanionId: aRef.id, activeCompanionPath: aRef.path,
    modelsCompanionId: mRef.id, modelsCompanionPath: mRef.path,
  };
}

export function buildHorizonDeckViews(
  primaryActive: ActiveModelPayload | null,
  primaryModels: ModelsPayload | null,
  sections: Readonly<Record<string, SectionSnapshot>>,
  traces: Readonly<Record<string, Readonly<Record<string, unknown>>>> = {},
): readonly HorizonCardView[] {
  const primarySlug = resolveHorizonSlug(primaryActive?.horizonSlug ?? primaryModels?.horizonSlug, "1h");
  const activeBySlug = new Map((primaryActive?.horizons ?? []).map((h) => [h.slug, h]));
  const modelsBySlug = new Map((primaryModels?.horizons ?? []).map((h) => [h.slug, h]));
  return CANONICAL_HORIZONS.map((slug) => {
    const aSum = activeBySlug.get(slug);
    const companionId = aSum?.sectionId ?? `active_model_${slug}`;
    const isPrimary = slug === primarySlug;
    const companionData = sections[companionId] ? parseActiveModelState(sections[companionId]).data : null;
    const loaded = companionData ?? (isPrimary ? primaryActive : null);
    return buildHorizonCard(slug, loaded, isPrimary ? primaryActive : null, aSum, modelsBySlug.get(slug), isPrimary, traces);
  });
}
