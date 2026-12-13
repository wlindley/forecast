import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeSampleMonteCarloModelsPayload } from "../testing/fixtures";
import { MonteCarloChart, aggregateMonteCarloByModel } from "./MonteCarloChart";

describe("MonteCarloChart", () => {
  const payload = makeSampleMonteCarloModelsPayload();

  it("returns empty markup when distributions array is empty", () => {
    const html = renderToStaticMarkup(<MonteCarloChart distributions={[]} />);
    expect(html).toBe("");
  });

  it("renders Pinball Loss (kW) and Coverage (%) SVG whisker charts with SLA pass-rate badges", () => {
    const html = renderToStaticMarkup(
      <MonteCarloChart distributions={payload.monteCarloDistributions} />,
    );
    expect(html).toContain("Monte Carlo Trial Distributions");
    expect(html).toContain("Pinball Loss (kW)");
    expect(html).toContain("Coverage (%)");
    expect(html).toContain('data-mc-metric="pinball"');
    expect(html).toContain('data-mc-metric="coverage"');
    expect(html).toContain('data-mc-whisker="margin_v2"');
    expect(html).toContain('data-mc-whisker="persistence"');
    expect(html).toContain('data-mc-sla-badge="1"');
    expect(html).toContain("19/20");
    expect(html).toContain("95.0%");
    expect(html).toContain("14/20");
    expect(html).toContain("70.0%");
    expect(html).toContain("SLA ≥ 99.9%");
    expect(html).toContain("pill--ok");
    expect(html).toContain("pill--err");
  });

  it("aggregates multi-series distributions into Combined wQL (%) and lets users select a single series", () => {
    const multiSeries = [
      ...payload.monteCarloDistributions,
      ...payload.monteCarloDistributions.map((d) => ({ ...d, seriesId: "nz_emi:total:NZ" })),
    ];
    const combined = aggregateMonteCarloByModel(multiSeries);
    expect(combined).toHaveLength(2);
    expect(combined[0].trialCount).toBe(40);

    const combinedHtml = renderToStaticMarkup(<MonteCarloChart distributions={multiSeries} />);
    expect(combinedHtml).toContain("All Series (Combined)");
    expect(combinedHtml).toContain("Combined wQL (%)");
    expect(combinedHtml).toContain('data-mc-metric="wql"');
    expect(combinedHtml).toContain("equal-weighted across series");

    const singleHtml = renderToStaticMarkup(
      <MonteCarloChart distributions={multiSeries} selectedSeriesId="nz_emi:total:NZ" />,
    );
    expect(singleHtml).toContain("Pinball Loss (kW)");
    expect(singleHtml).toContain('data-mc-metric="pinball"');
  });

  it("handles distributions with nValid === 0 (all null quantiles) gracefully", () => {
    const emptyQuantiles = {
      nValid: 0, mean: null, std: null, min: null, p05: null, p50: null, p95: null, max: null,
    };
    const dist = {
      ...payload.monteCarloDistributions[0],
      slaPassCount: 0,
      slaPassRatePct: 0,
      pinballKw: emptyQuantiles,
      coveragePct: emptyQuantiles,
    };
    const html = renderToStaticMarkup(<MonteCarloChart distributions={[dist]} />);
    expect(html).toContain("n/a");
    expect(html).toContain("0/20");
  });
});
