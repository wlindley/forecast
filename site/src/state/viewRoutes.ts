import type { ParsedRoute } from "./router";

export type ViewId = "forecast" | "data" | "quality" | "ops";

export const VIEW_IDS: readonly ViewId[] = ["forecast", "data", "quality", "ops"];
export const DEFAULT_VIEW_ID: ViewId = "forecast";

export interface ViewMeta {
  readonly id: ViewId;
  readonly label: string;
  readonly shortcut: string;
  readonly sectionIds: readonly string[];
}

export const VIEW_META: Readonly<Record<ViewId, ViewMeta>> = {
  forecast: {
    id: "forecast",
    label: "Forecast",
    shortcut: "1",
    sectionIds: ["active_model", "models"],
  },
  data: {
    id: "data",
    label: "Data",
    shortcut: "2",
    sectionIds: ["pipeline_health", "data_granularity"],
  },
  quality: {
    id: "quality",
    label: "Quality",
    shortcut: "3",
    sectionIds: ["code_review", "code_quality"],
  },
  ops: {
    id: "ops",
    label: "Ops",
    shortcut: "4",
    sectionIds: [
      "ops_harness",
      "overview",
      "pipeline_health",
      "active_model",
      "code_review",
      "code_quality",
    ],
  },
};

interface LegacyAliasTarget {
  readonly viewId: ViewId;
  readonly defaultQuery: Readonly<Record<string, string>>;
}

const LEGACY_ALIASES: Readonly<Record<string, LegacyAliasTarget>> = {
  active_model: { viewId: "forecast", defaultQuery: { ftab: "active" } },
  models: { viewId: "forecast", defaultQuery: { ftab: "leaderboard" } },
  pipeline_health: { viewId: "data", defaultQuery: { tab: "slas" } },
  data_granularity: { viewId: "data", defaultQuery: { tab: "explorer" } },
  code_review: { viewId: "quality", defaultQuery: { tab: "bars" } },
  code_quality: { viewId: "quality", defaultQuery: { tab: "conformance" } },
  ops_harness: { viewId: "ops", defaultQuery: { tab: "spend" } },
  overview: { viewId: "ops", defaultQuery: { tab: "triage" } },
};

export interface NormalizedRoute {
  readonly viewId: ViewId;
  readonly query: Readonly<Record<string, string>>;
  readonly redirected: boolean;
}

export function isViewId(value: string): value is ViewId {
  return (VIEW_IDS as readonly string[]).includes(value);
}

export function normalizeRoute(parsed: ParsedRoute): NormalizedRoute {
  if (isViewId(parsed.sectionId)) {
    return { viewId: parsed.sectionId, query: parsed.query, redirected: false };
  }
  const legacy = LEGACY_ALIASES[parsed.sectionId];
  if (legacy) {
    return {
      viewId: legacy.viewId,
      query: { ...legacy.defaultQuery, ...parsed.query },
      redirected: true,
    };
  }
  return { viewId: DEFAULT_VIEW_ID, query: parsed.query, redirected: true };
}

export function mergeQuery(
  current: Readonly<Record<string, string>>,
  patch: Readonly<Record<string, string | null>>,
): Readonly<Record<string, string>> {
  const next: Record<string, string> = { ...current };
  for (const [key, value] of Object.entries(patch)) {
    if (value === null || value === "") {
      delete next[key];
    } else {
      next[key] = value;
    }
  }
  return next;
}
