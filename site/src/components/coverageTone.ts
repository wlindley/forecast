export type CoverageTone = "ok" | "warn" | "err";

export function coverageTone(coveragePct: number | null, targetQuantile = 0.99): CoverageTone | null {
  if (coveragePct === null) return null;
  const okMin = Math.round(targetQuantile * 100 * 1e6) / 1e6;
  const warnSpan = Math.max(0.9, Math.round((1 - targetQuantile) * 100 * 1e6) / 1e6);
  const warnMin = Math.max(0, Math.round((okMin - warnSpan) * 1e6) / 1e6);
  if (coveragePct >= okMin) return "ok";
  if (coveragePct >= warnMin) return "warn";
  return "err";
}

export function coverageTintClass(coveragePct: number | null, targetQuantile = 0.99): string {
  const tone = coverageTone(coveragePct, targetQuantile);
  return tone === null ? "pill" : `pill pill--${tone}`;
}
