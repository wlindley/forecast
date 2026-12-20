import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeSampleActiveModelPayload } from "../data/activeModelValidator.test";
import { parseActiveModelPayload } from "../data/validators";
import { ForecastVsActualChart } from "./ForecastVsActualChart";

describe("ForecastVsActualChart", () => {
  const payload = parseActiveModelPayload(makeSampleActiveModelPayload());
  const series = payload.series[0];

  it("renders 30d hourly envelope, switch marker, and untruncated exceedance strip without red dots", () => {
    const html = renderToStaticMarkup(
      <ForecastVsActualChart
        series={series}
        timeline={payload.timeline}
        horizonSeconds={payload.horizonSeconds}
        asOfUtc={payload.asOfUtc}
        timeZone="America/New_York"
      />,
    );
    expect(html).toContain('role="img"');
    expect(html).toContain("Hourly Peak Actual");
    expect(html).toContain("Active Forecaster");
    expect(html).toContain('data-switch-marker="quantile-v2@2"');
    expect(html).not.toContain('data-exceedance-marker="1"');
    expect(html).not.toContain("5m Exceedance (actual &gt; forecast)");
    expect(html).not.toContain("legend-dot--err");
    expect(html).toContain('data-exceedance-strip="1"');
    expect(html).toContain('data-pinball-chart="1"');
    expect(html).toContain('data-pinball-mode="step"');
    expect(html.indexOf(">Hourly</button>")).toBeGreaterThan(-1);
    expect(html.indexOf(">Hourly</button>")).toBeLessThan(html.indexOf(">Cumulative</button>"));
    expect(html.match(/class="[^"]*\bsvg-scroll-wrap\b/g)).toHaveLength(1);
    expect(html.match(/data-aligned-scroll="1"/g)).toHaveLength(1);
    expect(html).toContain('class="aligned-charts-shell"');
    expect(html).toContain('class="aligned-charts-track"');
    expect(html.match(/<svg\b/g)).toHaveLength(3);
    expect(html.match(/class="[^"]*\baligned-charts-sticky\b/g)).toHaveLength(3);
    expect(html.indexOf('data-aligned-scroll="1"')).toBeLessThan(html.indexOf("<svg"));
    expect(html).toContain("Exceedance Strip (untruncated):");
    expect(html).toContain("Axis in local time (America/New_York)");
    expect(html).toContain("EST");
    expect(html).not.toContain("Pacific Time");
    expect(html).not.toContain("Showing top");
  });

  it("renders 24h exact 5-minute view and 7d view cleanly across timezones without exceedance dots", () => {
    const html24 = renderToStaticMarkup(
      <ForecastVsActualChart
        series={series}
        timeline={payload.timeline}
        horizonSeconds={payload.horizonSeconds}
        asOfUtc={payload.asOfUtc}
        initialWindow="24h"
        timeZone="America/Los_Angeles"
      />,
    );
    expect(html24).toContain("Exact 5m Actual");
    expect(html24).toContain("Axis in local time (America/Los_Angeles)");
    expect(html24).toContain("PST");
    expect(html24).not.toContain('data-exceedance-marker="1"');
    expect(html24).toContain('data-exceedance-strip="1"');
    expect(html24).toContain('data-pinball-mode="step"');
    expect(html24.indexOf(">Per-5m</button>")).toBeGreaterThan(-1);
    expect(html24.indexOf(">Per-5m</button>")).toBeLessThan(html24.indexOf(">Cumulative</button>"));

    const html7d = renderToStaticMarkup(
      <ForecastVsActualChart
        series={series}
        timeline={payload.timeline}
        horizonSeconds={payload.horizonSeconds}
        asOfUtc={payload.asOfUtc}
        initialWindow="7d"
        timeZone="America/New_York"
      />,
    );
    expect(html7d).toContain("Hourly Peak Actual");
    expect(html7d).not.toContain('data-exceedance-marker="1"');
    expect(html7d).toContain('data-exceedance-strip="1"');
  });

  it("omits truncation notice even when exceedances30d is capped and handles empty series", () => {
    const truncated = { ...series, totalExceedances30d: 4120, exceedancesTruncated: true };
    const htmlTrunc = renderToStaticMarkup(
      <ForecastVsActualChart
        series={truncated}
        timeline={payload.timeline}
        horizonSeconds={payload.horizonSeconds}
        asOfUtc={payload.asOfUtc}
      />,
    );
    expect(htmlTrunc).not.toContain("Showing top");
    expect(htmlTrunc).toContain("Exceedance Strip (untruncated):");

    const empty = { ...series, detail24h: [], hourly30d: [], exceedances30d: [], totalExceedances30d: 0, exceedancesTruncated: false };
    const htmlEmpty = renderToStaticMarkup(
      <ForecastVsActualChart
        series={empty}
        timeline={[]}
        horizonSeconds={payload.horizonSeconds}
        asOfUtc={payload.asOfUtc}
      />,
    );
    expect(htmlEmpty).toContain("No forecast or actual points");
    expect(htmlEmpty).not.toContain('data-aligned-scroll="1"');
  });

  it("renders Forward Outlook zone and multi-series % peak overlay with side toggle panel", () => {
    const withOutlook = {
      ...series,
      forwardOutlook: {
        startUtc: payload.asOfUtc + 300, endUtc: payload.asOfUtc + 3600, resolutionSeconds: 300,
        slotCount: 2, latestOriginUtc: payload.asOfUtc, maxForecastKw: 865, maxForecastUtc: payload.asOfUtc + 3600, meanForecastKw: 855,
        points: [
          { tsUtc: payload.asOfUtc + 300, forecastKw: 845, forecasterId: "quantile-v2@2", originUtc: payload.asOfUtc },
          { tsUtc: payload.asOfUtc + 3600, forecastKw: 865, forecasterId: "quantile-v2@2", originUtc: payload.asOfUtc },
        ],
        buckets: [],
      },
    };
    const htmlOutlook = renderToStaticMarkup(
      <ForecastVsActualChart
        series={withOutlook} timeline={payload.timeline}
        horizonSeconds={payload.horizonSeconds} asOfUtc={payload.asOfUtc} initialWindow="24h"
      />,
    );
    expect(htmlOutlook).toContain('data-forward-zone="1"');
    expect(htmlOutlook).toContain('data-forward-outlook="1"');
    expect(htmlOutlook).toContain("+1h Outlook");

    const htmlOverlay = renderToStaticMarkup(
      <ForecastVsActualChart
        series={withOutlook}
        allSeries={[withOutlook, payload.series[1]]}
        selectedSeriesIds={[withOutlook.seriesId, payload.series[1].seriesId]}
        onToggleSeries={() => undefined}
        onSoloSeries={() => undefined}
        onSelectAllSeries={() => undefined}
        timeline={payload.timeline}
        horizonSeconds={payload.horizonSeconds}
        asOfUtc={payload.asOfUtc}
      />,
    );
    expect(htmlOverlay).toContain('data-overlay-chart="1"');
    expect(htmlOverlay).toContain("Series on Graph");
    expect(htmlOverlay).toContain("Overlay (% peak)");
    expect(htmlOverlay).toContain("Exceedance Strips (untruncated):");
    expect(htmlOverlay).toContain("Combined wQL");
  });
});
