/**
 * Deterministic `America/Los_Angeles` (PST/PDT) timestamp formatters.
 *
 * User docs:
 *   Import `formatPacificDateTime`, `formatPacificDate`, `formatPacificTime`,
 *   or `formatPacificAxisLabel` to display UTC epoch seconds in US Pacific time.
 *
 * Maintainer docs:
 *   Leaf module (zero internal imports). Uses `Intl.DateTimeFormat.formatToParts`
 *   with `hourCycle: "h23"` so output is DST-aware and deterministic across Node
 *   and browser ICU builds.
 */

export const PACIFIC_TIMEZONE = "America/Los_Angeles" as const;

export type AxisWindow = "24h" | "7d" | "30d";

const FULL_PARTS_FMT = new Intl.DateTimeFormat("en-US", {
  timeZone: PACIFIC_TIMEZONE,
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
  timeZoneName: "short",
});

const SHORT_DATE_FMT = new Intl.DateTimeFormat("en-US", {
  timeZone: PACIFIC_TIMEZONE,
  month: "short",
  day: "numeric",
});

function partsMap(epochSeconds: number): Readonly<Record<string, string>> {
  const out: Record<string, string> = {};
  for (const part of FULL_PARTS_FMT.formatToParts(new Date(epochSeconds * 1000))) {
    out[part.type] = part.value;
  }
  return out;
}

export function formatPacificDateTime(epochSeconds: number): string {
  const p = partsMap(epochSeconds);
  return `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute} ${p.timeZoneName}`;
}

export function formatPacificDate(epochSeconds: number): string {
  return SHORT_DATE_FMT.format(new Date(epochSeconds * 1000));
}

export function formatPacificTime(epochSeconds: number): string {
  const p = partsMap(epochSeconds);
  return `${p.hour}:${p.minute}`;
}

export function formatPacificAxisLabel(epochSeconds: number, window: AxisWindow): string {
  return window === "24h" ? formatPacificTime(epochSeconds) : formatPacificDate(epochSeconds);
}
