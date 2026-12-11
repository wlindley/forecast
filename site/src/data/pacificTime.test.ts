import { describe, expect, it } from "vitest";
import {
  PACIFIC_TIMEZONE,
  formatPacificAxisLabel,
  formatPacificDate,
  formatPacificDateTime,
  formatPacificTime,
} from "./pacificTime";

describe("pacificTime helpers (America/Los_Angeles)", () => {
  // 2026-11-07T08:00:00Z -> Saturday 2026-11-07 00:00 PST (UTC-8)
  const WINTER_SAT_UTC = Date.UTC(2026, 10, 7, 8, 0, 0) / 1000;
  // 2026-07-11T21:35:00Z -> Saturday 2026-07-11 14:35 PDT (UTC-7)
  const SUMMER_SAT_UTC = Date.UTC(2026, 6, 11, 21, 35, 0) / 1000;
  // 2026-03-08T10:00:00Z -> Sunday 2026-03-08 03:00 PDT (spring-forward boundary)
  const SPRING_FORWARD_UTC = Date.UTC(2026, 2, 8, 10, 0, 0) / 1000;
  // 2026-11-01T09:00:00Z -> Sunday 2026-11-01 01:00 PST (fall-back boundary)
  const FALL_BACK_UTC = Date.UTC(2026, 10, 1, 9, 0, 0) / 1000;

  it("exports canonical America/Los_Angeles timezone", () => {
    expect(PACIFIC_TIMEZONE).toBe("America/Los_Angeles");
  });

  it("formats full Pacific date-time with PST/PDT abbreviation across DST", () => {
    expect(formatPacificDateTime(WINTER_SAT_UTC)).toBe("2026-11-07 00:00 PST");
    expect(formatPacificDateTime(SUMMER_SAT_UTC)).toBe("2026-07-11 14:35 PDT");
    expect(formatPacificDateTime(SPRING_FORWARD_UTC)).toBe("2026-03-08 03:00 PDT");
    expect(formatPacificDateTime(FALL_BACK_UTC)).toBe("2026-11-01 01:00 PST");
  });

  it("formats compact Pacific dates and 24-hour times", () => {
    expect(formatPacificDate(WINTER_SAT_UTC)).toBe("Nov 7");
    expect(formatPacificDate(SUMMER_SAT_UTC)).toBe("Jul 11");
    expect(formatPacificTime(WINTER_SAT_UTC)).toBe("00:00");
    expect(formatPacificTime(SUMMER_SAT_UTC)).toBe("14:35");
  });

  it("picks time labels for 24h axis and date labels for 7d/30d axis", () => {
    expect(formatPacificAxisLabel(SUMMER_SAT_UTC, "24h")).toBe("14:35");
    expect(formatPacificAxisLabel(SUMMER_SAT_UTC, "7d")).toBe("Jul 11");
    expect(formatPacificAxisLabel(WINTER_SAT_UTC, "30d")).toBe("Nov 7");
  });
});
