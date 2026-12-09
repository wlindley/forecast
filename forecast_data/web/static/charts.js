/* Plotly chart renderers for the Electrical Load Explorer. */
(function (global) {
  "use strict";

  const PALETTE = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f87171", "#f472b6"];
  const BASE_LAYOUT = {
    paper_bgcolor: "#1e293b",
    plot_bgcolor: "#0f172a",
    font: { color: "#e2e8f0", size: 12 },
    margin: { t: 24, r: 58, b: 44, l: 64 },
    hovermode: "x unified",
    legend: { orientation: "h", y: -0.2 },
    xaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155" },
    yaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155" },
  };

  function ensurePlotly(el) {
    if (typeof global.Plotly === "undefined") {
      el.textContent = "Plotly.js failed to load (offline?). API endpoints remain active.";
      return false;
    }
    return true;
  }

  function renderEmpty(el, msg) {
    if (typeof global.Plotly !== "undefined") global.Plotly.purge(el);
    el.textContent = "";
    const div = document.createElement("div");
    div.className = "empty-state";
    div.textContent = msg;
    el.appendChild(div);
  }

  function isoTimes(points) {
    return points.map((p) => new Date(p.timestamp_utc * 1000).toISOString());
  }

  function buildRefLines(statsResp, overlays) {
    const shapes = [];
    const annotations = [];
    if (!statsResp || !statsResp.rows) return { shapes, annotations };
    const row7d = statsResp.rows.find((r) => r.window === "7d");
    if (!row7d) return { shapes, annotations };
    const specs = [
      { on: overlays.p50, val: row7d.p50_kw, label: "7d p50", color: "#34d399", dash: "dot" },
      { on: overlays.p95, val: row7d.p95_kw, label: "7d p95", color: "#fbbf24", dash: "dash" },
      { on: overlays.p999, val: row7d.p999_kw, label: "7d p99.9", color: "#f87171", dash: "dashdot" },
    ];
    specs.forEach((s) => {
      if (!s.on || s.val === null || s.val === undefined) return;
      shapes.push({
        type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: s.val, y1: s.val,
        line: { color: s.color, width: 1.5, dash: s.dash },
      });
      annotations.push({
        xref: "paper", x: 1, yref: "y", y: s.val, xanchor: "right", yanchor: "bottom",
        text: `${s.label}: ${s.val.toFixed(1)} kW`, showarrow: false,
        font: { color: s.color, size: 11 }, bgcolor: "rgba(15,23,42,0.75)",
      });
    });
    return { shapes, annotations };
  }

  function buildSeriesTraces(list, seriesResp) {
    const traces = [];
    const singleDownsampled = list.length === 1 && seriesResp.resolution !== "5m";
    list.forEach((s, idx) => {
      const color = PALETTE[idx % PALETTE.length];
      const xs = isoTimes(s.points);
      if (singleDownsampled) {
        traces.push({
          x: xs, y: s.points.map((p) => p.max_kw), type: "scatter", mode: "lines",
          line: { width: 0 }, showlegend: false, hoverinfo: "skip",
        });
        traces.push({
          x: xs, y: s.points.map((p) => p.min_kw), type: "scatter", mode: "lines",
          fill: "tonexty", fillcolor: "rgba(56,189,248,0.18)", line: { width: 0 },
          name: `${s.key} (5m min–max)`, hoverinfo: "skip",
        });
      }
      traces.push({
        x: xs, y: s.points.map((p) => p.load_kw), type: "scatter", mode: "lines",
        name: s.key, line: { color, width: 1.8 }, connectgaps: false,
      });
      if (seriesResp.covariate && idx === 0) {
        traces.push({
          x: xs, y: s.points.map((p) => p.covariate), type: "scatter", mode: "lines",
          name: seriesResp.covariate_label || seriesResp.covariate,
          yaxis: "y2", line: { color: "#fb923c", width: 1.4, dash: "dot" },
        });
      }
    });
    return traces;
  }

  function buildSeriesLayout(seriesResp, statsResp, overlays) {
    const refs = buildRefLines(statsResp, overlays);
    const layout = {
      ...BASE_LAYOUT,
      shapes: refs.shapes,
      annotations: refs.annotations,
      xaxis: { ...BASE_LAYOUT.xaxis, title: "UTC Time" },
      yaxis: { ...BASE_LAYOUT.yaxis, title: "Load (kW)" },
    };
    if (seriesResp && seriesResp.covariate) {
      layout.yaxis2 = {
        title: seriesResp.covariate_label || seriesResp.covariate,
        overlaying: "y", side: "right", showgrid: false,
      };
    }
    return layout;
  }

  function renderSeries(el, seriesResp, statsResp, overlays) {
    if (!ensurePlotly(el)) return;
    const list = (seriesResp && seriesResp.series) || [];
    if (!list.length || list.every((s) => !s.points || !s.points.length)) {
      renderEmpty(el, "No load observations in the selected window.");
      return;
    }
    el.textContent = "";
    const traces = buildSeriesTraces(list, seriesResp);
    const layout = buildSeriesLayout(seriesResp, statsResp, overlays);
    global.Plotly.newPlot(el, traces, layout, { responsive: true });
  }

  function bandTraces(bins, label, color, fillRgba, dash) {
    const xs = bins.map((b) => b.hour);
    return [
      { x: xs, y: bins.map((b) => b.p95_kw), type: "scatter", mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
      { x: xs, y: bins.map((b) => b.p05_kw), type: "scatter", mode: "lines", fill: "tonexty", fillcolor: fillRgba, line: { width: 0 }, name: `${label} p05–p95` },
      { x: xs, y: bins.map((b) => b.p50_kw), type: "scatter", mode: "lines+markers", name: `${label} p50`, line: { color, width: 2, dash }, marker: { size: 4 } },
    ];
  }

  function renderDiurnal(el, profileResp) {
    if (!ensurePlotly(el)) return;
    const wd = (profileResp && profileResp.weekday) || [];
    const we = (profileResp && profileResp.weekend) || [];
    if (!wd.some((b) => b.count > 0) && !we.some((b) => b.count > 0)) {
      renderEmpty(el, "No diurnal data in the selected window.");
      return;
    }
    el.textContent = "";
    const traces = [
      ...bandTraces(wd, "Weekday", "#38bdf8", "rgba(56,189,248,0.18)", "solid"),
      ...bandTraces(we, "Weekend", "#a78bfa", "rgba(167,139,250,0.18)", "dash"),
    ];
    const layout = {
      ...BASE_LAYOUT,
      xaxis: { ...BASE_LAYOUT.xaxis, title: `Hour of Day (${profileResp.timezone || "UTC"})`, dtick: 2 },
      yaxis: { ...BASE_LAYOUT.yaxis, title: "Load (kW)" },
    };
    global.Plotly.newPlot(el, traces, layout, { responsive: true });
  }

  function renderHistogram(el, profileResp) {
    const bins = (profileResp && profileResp.histogram) || [];
    if (!bins.length) { renderEmpty(el, "No distribution data in the selected window."); return; }
    el.textContent = "";
    const trace = {
      x: bins.map((b) => (b.bin_start_kw + b.bin_end_kw) / 2),
      y: bins.map((b) => b.count),
      type: "bar", name: "5m slots", marker: { color: "#38bdf8" },
    };
    const layout = {
      ...BASE_LAYOUT,
      xaxis: { ...BASE_LAYOUT.xaxis, title: "Load (kW)" },
      yaxis: { ...BASE_LAYOUT.yaxis, title: "5-Min Slot Count" },
    };
    global.Plotly.newPlot(el, [trace], layout, { responsive: true });
  }

  function renderDurationCurve(el, profileResp) {
    const curve = (profileResp && profileResp.duration_curve) || [];
    if (!curve.length) { renderEmpty(el, "No distribution data in the selected window."); return; }
    el.textContent = "";
    const trace = {
      x: curve.map((p) => p.exceedance_pct), y: curve.map((p) => p.load_kw),
      type: "scatter", mode: "lines", name: "Load Duration",
      line: { color: "#34d399", width: 2 }, fill: "tozeroy", fillcolor: "rgba(52,211,153,0.15)",
    };
    const layout = {
      ...BASE_LAYOUT,
      xaxis: { ...BASE_LAYOUT.xaxis, title: "Time Exceeded (%)" },
      yaxis: { ...BASE_LAYOUT.yaxis, title: "Load (kW)" },
    };
    global.Plotly.newPlot(el, [trace], layout, { responsive: true });
  }

  function renderDistribution(el, profileResp, tab) {
    if (!ensurePlotly(el)) return;
    if (tab === "histogram") {
      renderHistogram(el, profileResp);
      return;
    }
    renderDurationCurve(el, profileResp);
  }

  global.ForecastCharts = { renderSeries, renderDiurnal, renderDistribution };
})(window);
