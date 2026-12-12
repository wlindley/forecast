/**
 * Timezone-aware local timestamp formatters for the status page SPA.
 *
 * User docs:
 *   Import `formatLocalDateTime`, `formatLocalIsoDate`, `formatLocalShortDate`,
 *   `formatLocalTime`, `formatLocalAxisLabel`, or `formatUtcIso` to display UTC
 *   epoch seconds or ISO-8601 strings in the viewer's local timezone (or an
 *   explicit IANA timezone in deterministic tests).
 *
 * Maintainer docs:
 *   Leaf module (zero internal imports). Caches `Intl.DateTimeFormat` pairs per
 *   IANA timezone and uses `formatToParts` with `hourCycle: "h23"` so output is
 *   DST-aware and deterministic across Node and browser ICU builds. Invalid or
 *   empty timezones safely fall back to `"UTC"`.
 */

export type AxisWindow = "24h" | "7d" | "30d";

interface FormatterBundle {
  readonly timeZone: string;
  readonly full: Intl.DateTimeFormat;
  readonly shortDate: Intl.DateTimeFormat;
}

const FORMATTER_CACHE = new Map<string, FormatterBundle>();

function buildBundle(timeZone: string): FormatterBundle {
  return {
    timeZone,
    full: new Intl.DateTimeFormat("en-US", {
      timeZone, year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZoneName: "short",
    }),
    shortDate: new Intl.DateTimeFormat("en-US", { timeZone, month: "short", day: "numeric" }),
  };
}

function getBundle(timeZone?: string): FormatterBundle {
  const candidate = (timeZone ?? resolveLocalTimeZone()).trim() || "UTC";
  const cached = FORMATTER_CACHE.get(candidate);
  if (cached) return cached;
  try {
    const bundle = buildBundle(candidate);
    FORMATTER_CACHE.set(candidate, bundle);
    return bundle;
  } catch {
    // Invalid IANA names throw RangeError; fall back to cached UTC without caching arbitrary keys.
    const utc = FORMATTER_CACHE.get("UTC") ?? buildBundle("UTC");
    FORMATTER_CACHE.set("UTC", utc);
    return utc;
  }
}

function toEpochMs(input: number | string): number | null {
  if (typeof input === "number") return Number.isFinite(input) ? input * 1000 : null;
  const parsed = Date.parse(input);
  return Number.isFinite(parsed) ? parsed : null;
}

function partsMap(ms: number, bundle: FormatterBundle): Readonly<Record<string, string>> {
  const out: Record<string, string> = {};
  for (const part of bundle.full.formatToParts(new Date(ms))) out[part.type] = part.value;
  return out;
}

export function resolveLocalTimeZone(): string {
  try {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
    return tz && tz.trim().length > 0 ? tz : "UTC";
  } catch {
    return "UTC";
  }
}

export function normalizeTimeZone(timeZone?: string): string {
  return getBundle(timeZone).timeZone;
}

export function formatLocalDateTime(input: number | string, timeZone?: string): string {
  const ms = toEpochMs(input);
  if (ms === null) return typeof input === "string" ? input : "—";
  const p = partsMap(ms, getBundle(timeZone));
  return `${p.year}-${p.month}-${p.day} ${p.hour}:${p.minute} ${p.timeZoneName}`;
}

export function formatLocalIsoDate(input: number | string, timeZone?: string): string {
  const ms = toEpochMs(input);
  if (ms === null) return typeof input === "string" ? input.slice(0, 10) : "—";
  const p = partsMap(ms, getBundle(timeZone));
  return `${p.year}-${p.month}-${p.day}`;
}

export function formatLocalShortDate(epochSeconds: number, timeZone?: string): string {
  const ms = toEpochMs(epochSeconds);
  return ms === null ? "—" : getBundle(timeZone).shortDate.format(new Date(ms));
}

export function formatLocalTime(epochSeconds: number, timeZone?: string): string {
  const ms = toEpochMs(epochSeconds);
  if (ms === null) return "—";
  const p = partsMap(ms, getBundle(timeZone));
  return `${p.hour}:${p.minute}`;
}

export function formatLocalAxisLabel(epochSeconds: number, window: AxisWindow, timeZone?: string): string {
  return window === "24h" ? formatLocalTime(epochSeconds, timeZone) : formatLocalShortDate(epochSeconds, timeZone);
}

export function formatUtcIso(input: number | string): string {
  if (typeof input === "string") return input;
  return Number.isFinite(input) ? new Date(input * 1000).toISOString().replace(/\.000Z$/, "Z") : "";
}
