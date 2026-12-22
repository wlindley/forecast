import { describe, expect, it } from "vitest";
import { buildBaselineAreaPath, buildExceedanceRibbonPaths, collectBreachRugXs } from "./exceedanceVisuals";

const invertY = (value: number): number => 200 - value;

describe("exceedanceVisuals", () => {
  it("builds a closed SVG area path anchored to baselineY and returns empty for < 2 points", () => {
    expect(buildBaselineAreaPath([], 50)).toBe("");
    expect(buildBaselineAreaPath([{ x: 10, y: 20 }], 50)).toBe("");
    expect(
      buildBaselineAreaPath(
        [
          { x: 10, y: 60 },
          { x: 20, y: 30 },
          { x: 30, y: 55 },
        ],
        50,
      ),
    ).toBe("M10.0,50.0 L10.0,60.0 L20.0,30.0 L30.0,55.0 L30.0,50.0 Z");
  });

  it("interpolates exact zero-crossing entry and exit vertices for a single-point exceedance spike", () => {
    const paths = buildExceedanceRibbonPaths(
      [
        { x: 0, actual: 90, forecast: 100 },
        { x: 10, actual: 110, forecast: 100 },
        { x: 20, actual: 90, forecast: 100 },
      ],
      invertY,
    );
    expect(paths).toEqual(["M5.0,100.0 L10.0,90.0 L15.0,100.0 L10.0,100.0 Z"]);
  });

  it("interpolates crossing accurately when both actual and forecast curves have non-zero slopes", () => {
    const paths = buildExceedanceRibbonPaths(
      [
        { x: 0, actual: 80, forecast: 100 },
        { x: 30, actual: 120, forecast: 110 },
      ],
      invertY,
    );
    expect(paths).toEqual(["M20.0,93.3 L30.0,80.0 L30.0,90.0 Z"]);
  });

  it("handles boundary exceedances starting at index 0, spanning multiple points, and split by null gaps", () => {
    const paths = buildExceedanceRibbonPaths(
      [
        { x: 0, actual: 110, forecast: 100 },
        { x: 10, actual: 90, forecast: 100 },
        { x: 20, actual: null, forecast: 100 },
        { x: 30, actual: 120, forecast: 100 },
        { x: 40, actual: 130, forecast: 105 },
      ],
      invertY,
    );
    expect(paths).toEqual([
      "M0.0,90.0 L5.0,100.0 L0.0,100.0 Z",
      "M30.0,80.0 L40.0,70.0 L40.0,95.0 L30.0,100.0 Z",
    ]);
  });

  it("returns no ribbons when actual never exceeds forecast or only an isolated point is surrounded by nulls", () => {
    expect(
      buildExceedanceRibbonPaths(
        [
          { x: 0, actual: 95, forecast: 100 },
          { x: 10, actual: 100, forecast: 100 },
        ],
        invertY,
      ),
    ).toEqual([]);
    expect(
      buildExceedanceRibbonPaths(
        [
          { x: 0, actual: null, forecast: 100 },
          { x: 10, actual: 120, forecast: 100 },
          { x: 20, actual: null, forecast: 100 },
        ],
        invertY,
      ),
    ).toEqual([]);
  });

  it("sorts, filters non-finite coordinates, and deduplicates dense breach rug ticks", () => {
    expect(collectBreachRugXs([30, Number.NaN, 10, 10.4, 11.2, 29.5, Number.POSITIVE_INFINITY], 1)).toEqual([
      10,
      11.2,
      29.5,
    ]);
    expect(collectBreachRugXs([], 1)).toEqual([]);
  });
});
