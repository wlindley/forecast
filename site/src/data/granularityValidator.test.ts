import { describe, expect, it } from "vitest";
import { parseDataGranularityPayload } from "./granularityValidator";
import { SchemaValidationError } from "./types";

function makeValidPayload(): Record<string, unknown> {
  return {
    schemaVersion: 1,
    anchorUtc: 1797487200,
    windows: {
      "7d": { startUtc: 1796882400, endUtc: 1797487200 },
      "30d": { startUtc: 1794895200, endUtc: 1797487200 },
    },
    traceGrid: { startUtc: 1794895200, stepSeconds: 3600, count: 3 },
    sources: [
      {
        sourceId: "heatpump",
        displayName: "HeatpumpMonitor.org",
        timezone: "UTC",
        attribution: "HeatpumpMonitor.org",
        allowPublicEntityIds: false,
        defaultLevel: "fleet_total",
        levels: [
          {
            level: "fleet_total",
            label: "Fleet Total",
            guarded: true,
            windows: {
              "30d": {
                overview: { total: 1, eligible: 1, incomplete: 0, negP50: 0, embedded: 0, metrics: { p50: [500, 500, 500] } },
                rows: [{ key: "fleet_total", label: "fleet_total", emb: false, actMin: 50, actMax: 55, min: 100, p50: 500, r1hUp: 34.4 }],
              },
            },
            traces: { fleet_total: [480, null, 520] },
          },
        ],
      },
    ],
  };
}

describe("parseDataGranularityPayload", () => {
  it("parses valid compact payload and normalizes optional metrics", () => {
    const parsed = parseDataGranularityPayload(makeValidPayload());
    expect(parsed.sources).toHaveLength(1);
    expect(parsed.sources[0].levels[0].windows["30d"]?.rows[0].metrics.p50).toBe(500);
    expect(parsed.sources[0].levels[0].windows["30d"]?.rows[0].metrics.cv).toBeNull();
    expect(parsed.sources[0].levels[0].traces.fleet_total).toEqual([480, null, 520]);
  });

  it("rejects unsupported schemaVersion and invalid trace values", () => {
    expect(() => parseDataGranularityPayload({ ...makeValidPayload(), schemaVersion: 2 })).toThrow(SchemaValidationError);
    const bad = makeValidPayload();
    (bad.sources as Array<Record<string, unknown>>)[0].levels = [
      { level: "fleet_total", label: "Fleet", guarded: true, windows: {}, traces: { fleet_total: ["bad"] } },
    ];
    expect(() => parseDataGranularityPayload(bad)).toThrow(SchemaValidationError);
  });
});
