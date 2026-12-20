import type { OverlayAlign, OverlayScale } from "../components/granularityChartModel";
import type {
  DataGranularityPayload,
  GranularityLevelBlock,
  GranularitySourceBlock,
  GranularityWindowKey,
} from "../data/granularityTypes";

export interface GranularitySelection {
  readonly refLevel: string;
  readonly level: string;
  readonly key: string;
  readonly win: GranularityWindowKey;
  readonly scale: OverlayScale;
  readonly align: OverlayAlign;
}

export interface ResolvedGranularityView {
  readonly refSource: GranularitySourceBlock | null;
  readonly tgtSource: GranularitySourceBlock | null;
  readonly refLevelBlock: GranularityLevelBlock | null;
  readonly tgtLevelBlock: GranularityLevelBlock | null;
  readonly selection: GranularitySelection;
  readonly fallbackNotice: string | null;
}

export function defaultNodeKey(level: GranularityLevelBlock | null, win: GranularityWindowKey): string {
  if (!level) return "";
  const rows = level.windows[win]?.rows ?? [];
  const preferred = rows.find((r) => !r.emb && Boolean(level.traces[r.key]));
  if (preferred) return preferred.key;
  const withTrace = rows.find((r) => Boolean(level.traces[r.key]));
  return withTrace?.key ?? rows[0]?.key ?? Object.keys(level.traces)[0] ?? "";
}

function pickLevel(source: GranularitySourceBlock | null, requested: string | undefined): GranularityLevelBlock | null {
  if (!source || source.levels.length === 0) return null;
  if (requested) {
    const found = source.levels.find((l) => l.level === requested);
    if (found) return found;
  }
  return source.levels.find((l) => l.level === source.defaultLevel) ?? source.levels[0] ?? null;
}

export function resolveGranularityView(
  payload: DataGranularityPayload,
  query: Readonly<Record<string, string>>,
): ResolvedGranularityView {
  const refSource = payload.sources.find((s) => !s.allowPublicEntityIds) ?? payload.sources[0] ?? null;
  const tgtSource = payload.sources.find((s) => s.allowPublicEntityIds) ?? payload.sources[1] ?? payload.sources[0] ?? null;
  const win: GranularityWindowKey = query.win === "7d" ? "7d" : "30d";
  const scale: OverlayScale = query.scale === "zscore" || query.scale === "raw" ? query.scale : "p50";
  const align: OverlayAlign = query.align === "local" ? "local" : "utc";
  const refLevelBlock = pickLevel(refSource, query.refLevel);
  const tgtLevelBlock = pickLevel(tgtSource, query.level);
  const rows = tgtLevelBlock?.windows[win]?.rows ?? [];
  const reqKey = query.key;
  const keyExists = Boolean(reqKey && (rows.some((r) => r.key === reqKey) || (tgtLevelBlock && reqKey in tgtLevelBlock.traces)));
  const key = keyExists && reqKey ? reqKey : defaultNodeKey(tgtLevelBlock, win);
  const notices: string[] = [];
  if (query.level && tgtLevelBlock && query.level !== tgtLevelBlock.level) {
    notices.push(`Granularity "${query.level}" not in snapshot; showing ${tgtLevelBlock.label}.`);
  }
  if (reqKey && !keyExists && key) {
    notices.push(`Series "${reqKey}" not in snapshot; showing ${key}.`);
  }
  return {
    refSource,
    tgtSource,
    refLevelBlock,
    tgtLevelBlock,
    selection: {
      refLevel: refLevelBlock?.level ?? "",
      level: tgtLevelBlock?.level ?? "",
      key,
      win,
      scale,
      align,
    },
    fallbackNotice: notices.length > 0 ? notices.join(" ") : null,
  };
}

export function selectionToQuery(sel: GranularitySelection): Readonly<Record<string, string>> {
  const out: Record<string, string> = { win: sel.win, scale: sel.scale, align: sel.align };
  if (sel.refLevel) out.refLevel = sel.refLevel;
  if (sel.level) out.level = sel.level;
  if (sel.key) out.key = sel.key;
  return out;
}
