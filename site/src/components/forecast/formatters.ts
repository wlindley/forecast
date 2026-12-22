export type PowerUnit = "kW" | "MW" | "GW";
export type MetricTone = "ok" | "warn" | "err" | "muted";

export interface PowerScale {
  readonly unit: PowerUnit;
  readonly divisor: number;
}

export function pickPowerScale(values: readonly (number | null)[]): PowerScale {
  let maxAbs = 0;
  for (const v of values) {
    if (v !== null && Number.isFinite(v)) maxAbs = Math.max(maxAbs, Math.abs(v));
  }
  if (maxAbs >= 1_000_000) return { unit: "GW", divisor: 1_000_000 };
  if (maxAbs >= 1_000) return { unit: "MW", divisor: 1_000 };
  return { unit: "kW", divisor: 1 };
}

export function formatPowerKw(kw: number | null | undefined): string {
  if (kw === null || kw === undefined || !Number.isFinite(kw)) return "—";
  const abs = Math.abs(kw);
  if (abs >= 1_000_000) {
    const gw = kw / 1_000_000;
    return `${gw.toFixed(Math.abs(gw) >= 100 ? 1 : 2)} GW`;
  }
  if (abs >= 1_000) {
    const mw = kw / 1_000;
    return `${mw.toFixed(Math.abs(mw) >= 100 ? 1 : 2)} MW`;
  }
  return `${kw.toFixed(abs >= 100 ? 0 : 1)} kW`;
}

export function formatPowerTick(kw: number, scale: PowerScale): string {
  const scaled = kw / scale.divisor;
  const abs = Math.abs(scaled);
  if (abs >= 100 || Number.isInteger(scaled)) return `${scaled.toFixed(0)}`;
  if (abs >= 10) return `${scaled.toFixed(1)}`;
  return `${scaled.toFixed(2)}`;
}

export function formatMarginPct(marginPct: number | null | undefined): string {
  if (marginPct === null || marginPct === undefined || !Number.isFinite(marginPct)) return "—";
  const sign = marginPct > 0 ? "+" : "";
  return `${sign}${marginPct.toFixed(2)}%`;
}

export function formatWqlPct(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${val.toFixed(3)}%`;
}

export function formatCovPct(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${val.toFixed(2)}%`;
}

export function formatInt(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return Math.round(val).toLocaleString("en-US");
}

export function inferAbstainedSlots(
  scoredSlots: number | null | undefined,
  evaluatedSlots: number | null | undefined,
): number {
  if (scoredSlots === null || scoredSlots === undefined || evaluatedSlots === null || evaluatedSlots === undefined) return 0;
  if (!Number.isFinite(scoredSlots) || !Number.isFinite(evaluatedSlots)) return 0;
  return Math.max(0, Math.abs(scoredSlots - evaluatedSlots));
}

export function formatBreachRatio(
  breaches: number | null | undefined,
  slots: number | null | undefined,
  abstainedSlots?: number | null,
  compact = false,
): string {
  if (breaches === null || breaches === undefined) return "—";
  const b = formatInt(breaches);
  const hasSlots = slots !== null && slots !== undefined && slots > 0;
  const abst = abstainedSlots !== null && abstainedSlots !== undefined && Number.isFinite(abstainedSlots) && abstainedSlots > 0
    ? formatInt(abstainedSlots)
    : null;
  if (abst) {
    const head = compact ? `${b}b · ${abst} abst` : `${b} breaches · ${abst} abst.`;
    return hasSlots ? `${head} / ${formatInt(slots)}` : head;
  }
  if (!hasSlots) return `${b} breaches`;
  return compact ? `${b}b / ${formatInt(slots)}` : `${b} breaches / ${formatInt(slots)}`;
}

export function formatPersistenceDelta(deltaPct: number | null): string {
  if (deltaPct === null || !Number.isFinite(deltaPct)) return "Equal-weighted suite";
  if (deltaPct > 0) return `+${deltaPct.toFixed(1)}% worse vs pers.`;
  if (deltaPct < 0) return `${deltaPct.toFixed(1)}% better vs pers.`;
  return "0.0% vs pers.";
}

export function formatDurationSec(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = Math.round(seconds % 60);
  return `${mins}m ${rem}s`;
}

export function coverageTone(covPct: number | null | undefined, targetPct = 99.9): MetricTone {
  if (covPct === null || covPct === undefined || !Number.isFinite(covPct)) return "muted";
  if (covPct < targetPct - 0.05) return "err";
  if (covPct < targetPct) return "warn";
  return "ok";
}

export function formatHorizonTitle(slug: string): string {
  if (slug === "1h") return "1h Horizon";
  if (slug === "1w") return "1w Horizon";
  if (slug === "1m") return "1m Horizon";
  return `${slug} Horizon`;
}

export function formatRelativeAge(isoUtc: string | null | undefined, nowMs: number): string {
  if (!isoUtc) return "—";
  const tsMs = Date.parse(isoUtc);
  if (!Number.isFinite(tsMs)) return "—";
  const diffSec = Math.max(0, Math.round((nowMs - tsMs) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  return `${Math.floor(diffSec / 86400)}d ago`;
}
