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

  function localFormatter(tz) {
    return new Intl.DateTimeFormat("en-CA", {
      timeZone: tz || "UTC", year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
    });
  }

  function formatWallClock(fmt, ts) {
    const parts = {};
    fmt.formatToParts(new Date(ts * 1000)).forEach((p) => { parts[p.type] = p.value; });
    return `${parts.year}-${parts.month}-${parts.day}T${parts.hour}:${parts.minute}:${parts.second}`;
  }

  function medianPositive(points) {
    const vals = points.map((p) => p.load_kw).filter((v) => v !== null && v !== undefined && Number.isFinite(v)).sort((a, b) => a - b);
    if (!vals.length) return null;
    const mid = Math.floor(vals.length / 2);
    const med = vals.length % 2 ? vals[mid] : (vals[mid - 1] + vals[mid]) / 2;
    return med > 0 ? med : null;
  }

  function scaleValues(plot, scale) {
    const raw = (plot.points || []).map((p) => p.load_kw);
    if (scale === "raw") return { ys: raw, note: null };
    if (scale === "zscore") {
      const vals = raw.filter((v) => v !== null && v !== undefined && Number.isFinite(v));
      if (!vals.length) return { ys: raw.map(() => null), note: `${plot.label}: no finite points` };
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const variance = vals.reduce((a, v) => a + (v - mean) * (v - mean), 0) / vals.length;
      const std = Math.sqrt(variance);
      if (std <= 0) return { ys: raw.map(() => null), note: `${plot.label}: constant series (std = 0)` };
      return { ys: raw.map((v) => (v === null || v === undefined ? null : (v - mean) / std)), note: null };
    }
    const denom = (plot.p50Kw !== null && plot.p50Kw !== undefined && plot.p50Kw > 0) ? plot.p50Kw : medianPositive(plot.points || []);
    if (!denom) return { ys: raw.map(() => null), note: `${plot.label}: p50 ≤ 0 (cannot divide by p50)` };
    return { ys: raw.map((v) => (v === null || v === undefined ? null : v / denom)), note: null };
  }

  function alignSeries(points, ys, tz, align) {
    if (align !== "local") return { xs: isoTimes(points), ys };
    const fmt = localFormatter(tz);
    const xs = [];
    const outYs = [];
    let prev = null;
    for (let i = 0; i < points.length; i += 1) {
      const wall = formatWallClock(fmt, points[i].timestamp_utc);
      if (prev !== null && wall <= prev) { xs.push(null); outYs.push(null); }
      xs.push(wall);
      outYs.push(ys[i]);
      prev = wall;
    }
    return { xs, ys: outYs };
  }

  function renderCompareOverlay(el, refPlot, tgtPlot, opts) {
    if (!ensurePlotly(el)) return [];
    const items = [refPlot, tgtPlot].filter((p) => p && p.points && p.points.length);
    if (!items.length) { renderEmpty(el, "No observations in the selected window."); return []; }
    const scale = (opts && opts.scale) || "p50";
    const align = (opts && opts.align) || "utc";
    const notes = [];
    const traces = items.map((plot, idx) => {
      const scaled = scaleValues(plot, scale);
      if (scaled.note) notes.push(scaled.note);
      const aligned = alignSeries(plot.points, scaled.ys, plot.timezone, align);
      const tr = {
        x: aligned.xs, y: aligned.ys, type: "scatter", mode: "lines",
        name: align === "local" ? `${plot.label} (${plot.timezone || "UTC"})` : plot.label,
        line: { color: idx === 0 ? "#38bdf8" : "#f472b6", width: 1.9 }, connectgaps: false,
      };
      if (scale === "raw" && idx === 1) tr.yaxis = "y2";
      return tr;
    });
    const yTitle = scale === "p50" ? "Normalized Load (÷ p50)" : (scale === "zscore" ? "Z-Score ((y − μ) / σ)" : `${items[0].label} (kW)`);
    const layout = {
      ...BASE_LAYOUT,
      xaxis: { ...BASE_LAYOUT.xaxis, title: align === "local" ? "Local Wall-Clock Time (source timezone, non-UTC)" : "UTC Time" },
      yaxis: { ...BASE_LAYOUT.yaxis, title: yTitle },
    };
    if (scale === "raw" && items.length > 1) {
      layout.yaxis2 = { title: `${items[1].label} (kW)`, overlaying: "y", side: "right", showgrid: false };
    }
    el.textContent = "";
    global.Plotly.newPlot(el, traces, layout, { responsive: true });
    return notes;
  }

  global.ForecastCharts = { renderSeries, renderDiurnal, renderDistribution, renderCompareOverlay };
})(window);
