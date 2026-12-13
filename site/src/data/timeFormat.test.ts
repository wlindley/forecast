import { describe, expect, it } from "vitest";
import {
  formatLocalAxisLabel,
  formatLocalDateTime,
  formatLocalIsoDate,
  formatLocalShortDate,
  formatLocalTime,
  formatUtcIso,
  normalizeTimeZone,
  resolveLocalTimeZone,
} from "./timeFormat";

describe("timeFormat helpers", () => {
  // 2026-11-07T08:00:00Z -> Saturday 2026-11-07 00:00 PST (UTC-8)
  const WINTER_SAT_UTC = Date.UTC(2026, 10, 7, 8, 0, 0) / 1000;
  // 2026-07-11T21:35:00Z -> Saturday 2026-07-11 14:35 PDT (UTC-7)
  const SUMMER_SAT_UTC = Date.UTC(2026, 6, 11, 21, 35, 0) / 1000;
  // 2026-03-08T10:00:00Z -> Sunday 2026-03-08 03:00 PDT (spring-forward boundary)
  const SPRING_FORWARD_UTC = Date.UTC(2026, 2, 8, 10, 0, 0) / 1000;
  // 2026-11-01T09:00:00Z -> Sunday 2026-11-01 01:00 PST (fall-back boundary)
  const FALL_BACK_UTC = Date.UTC(2026, 10, 1, 9, 0, 0) / 1000;

  it("resolves a valid non-empty local timezone and normalizes invalid ones to UTC", () => {
    const resolved = resolveLocalTimeZone();
    expect(typeof resolved).toBe("string");
    expect(resolved.length).toBeGreaterThan(0);

    expect(normalizeTimeZone("America/New_York")).toBe("America/New_York");
    expect(normalizeTimeZone("Pacific/Auckland")).toBe("Pacific/Auckland");
    expect(normalizeTimeZone("")).toBe("UTC");
    expect(normalizeTimeZone("   ")).toBe("UTC");
    expect(normalizeTimeZone("Invalid/Zone_Name")).toBe("UTC");
  });

  it("formats epoch seconds across timezones and DST transitions", () => {
    expect(formatLocalDateTime(WINTER_SAT_UTC, "America/Los_Angeles")).toBe("2026-11-07 00:00 PST");
    expect(formatLocalDateTime(SUMMER_SAT_UTC, "America/Los_Angeles")).toBe("2026-07-11 14:35 PDT");
    expect(formatLocalDateTime(SPRING_FORWARD_UTC, "America/Los_Angeles")).toBe("2026-03-08 03:00 PDT");
    expect(formatLocalDateTime(FALL_BACK_UTC, "America/Los_Angeles")).toBe("2026-11-01 01:00 PST");

    expect(formatLocalDateTime(WINTER_SAT_UTC, "America/New_York")).toBe("2026-11-07 03:00 EST");
    expect(formatLocalDateTime(SUMMER_SAT_UTC, "America/New_York")).toBe("2026-07-11 17:35 EDT");
    expect(formatLocalDateTime(WINTER_SAT_UTC, "UTC")).toBe("2026-11-07 08:00 UTC");
    expect(formatLocalDateTime(SUMMER_SAT_UTC, "Pacific/Auckland")).toBe("2026-07-12 09:35 GMT+12");
  });

  it("formats ISO-8601 strings and handles UTC midnight date rollover", () => {
    const rolloverIso = "2026-12-09T04:00:00Z";
    expect(formatLocalDateTime(rolloverIso, "America/Los_Angeles")).toBe("2026-12-08 20:00 PST");
    expect(formatLocalDateTime(rolloverIso, "America/New_York")).toBe("2026-12-08 23:00 EST");
    expect(formatLocalDateTime(rolloverIso, "Pacific/Auckland")).toBe("2026-12-09 17:00 GMT+13");
    expect(formatLocalDateTime(rolloverIso, "UTC")).toBe("2026-12-09 04:00 UTC");

    expect(formatLocalIsoDate(rolloverIso, "America/Los_Angeles")).toBe("2026-12-08");
    expect(formatLocalIsoDate(rolloverIso, "Pacific/Auckland")).toBe("2026-12-09");
    expect(formatLocalIsoDate(WINTER_SAT_UTC, "America/Los_Angeles")).toBe("2026-11-07");
  });

  it("falls back to UTC on invalid timezones and guards unparseable timestamps", () => {
    expect(formatLocalDateTime("2026-12-09T04:00:00Z", "Not/A_Real_Zone")).toBe("2026-12-09 04:00 UTC");
    expect(formatLocalDateTime("2026-12-09T04:00:00Z", "")).toBe("2026-12-09 04:00 UTC");
    expect(formatLocalDateTime("not-a-timestamp", "America/New_York")).toBe("not-a-timestamp");
    expect(formatLocalDateTime(Number.NaN, "America/New_York")).toBe("—");
    expect(formatLocalIsoDate("not-a-timestamp", "America/New_York")).toBe("not-a-time");
    expect(formatLocalIsoDate(Number.POSITIVE_INFINITY, "America/New_York")).toBe("—");
  });

  it("formats compact short dates, 24-hour times, axis labels, and UTC ISO tooltips", () => {
    expect(formatLocalShortDate(WINTER_SAT_UTC, "America/Los_Angeles")).toBe("Nov 7");
    expect(formatLocalShortDate(SUMMER_SAT_UTC, "Pacific/Auckland")).toBe("Jul 12");
    expect(formatLocalTime(WINTER_SAT_UTC, "America/Los_Angeles")).toBe("00:00");
    expect(formatLocalTime(SUMMER_SAT_UTC, "America/New_York")).toBe("17:35");

    expect(formatLocalAxisLabel(SUMMER_SAT_UTC, "24h", "America/New_York")).toBe("17:35");
    expect(formatLocalAxisLabel(SUMMER_SAT_UTC, "7d", "America/New_York")).toBe("Jul 11");
    expect(formatLocalAxisLabel(SUMMER_SAT_UTC, "30d", "Pacific/Auckland")).toBe("Jul 12");

    expect(formatUtcIso(WINTER_SAT_UTC)).toBe("2026-11-07T08:00:00Z");
    expect(formatUtcIso("2026-12-09T04:00:00Z")).toBe("2026-12-09T04:00:00Z");
    expect(formatUtcIso(Number.NaN)).toBe("");
  });
});
