/* UI controller for the Electrical Load Explorer (no build step, pure ES6). */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    range: "7d", distTab: "duration", sources: [], catalog: null,
    lastSeries: null, lastStats: null, lastProfile: null, nodeOptions: [],
  };

  async function apiGet(path, params) {
    const qs = new URLSearchParams();
    Object.entries(params || {}).forEach(([k, v]) => { if (v !== null && v !== undefined && v !== "") qs.set(k, String(v)); });
    const resp = await fetch(qs.toString() ? `${path}?${qs}` : path);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function setStatus(msg, isError) {
    const el = $("status-banner");
    el.textContent = msg || "";
    el.classList.toggle("hidden", !msg);
    el.classList.toggle("error", Boolean(isError));
  }

  function fmtNum(val, digits) {
    return val === null || val === undefined ? "—"
      : Number(val).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
  }

  function fmtLag(sec) {
    if (sec === null || sec === undefined) return "no data";
    if (sec < 3600) return `${Math.round(sec / 60)}m lag`;
    return sec < 86400 ? `${(sec / 3600).toFixed(1)}h lag` : `${(sec / 86400).toFixed(1)}d lag`;
  }

  function renderFreshness(health) {
    const bar = $("freshness-bar");
    bar.textContent = "";
    Object.values(health.sources || {}).forEach((src) => {
      const span = document.createElement("span");
      span.className = "pill";
      const latest = src.latest_utc ? new Date(src.latest_utc * 1000).toISOString().slice(0, 16) + "Z" : "empty";
      span.textContent = `${src.source}: ${latest} (${fmtLag(src.lag_seconds)}, ${src.observation_count.toLocaleString()} pts, ${src.entity_count} entities)`;
      bar.appendChild(span);
    });
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "Refresh";
    btn.addEventListener("click", refreshAll);
    bar.appendChild(btn);
  }

  function fillSelect(selectEl, items, includeNone) {
    selectEl.textContent = "";
    const all = includeNone ? [["", "None"], ...items] : items;
    all.forEach(([value, label]) => {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = label;
      selectEl.appendChild(opt);
    });
  }

  function renderNodeOptions() {
    const query = ($("node-filter").value || "").trim().toLowerCase();
    const sel = $("node-select");
    const prev = new Set(Array.from(sel.selectedOptions).map((o) => o.value));
    const filtered = state.nodeOptions.filter(([v, l]) => !query || v.toLowerCase().includes(query) || l.toLowerCase().includes(query));
    fillSelect(sel, filtered, false);
    let restored = 0;
    Array.from(sel.options).forEach((o) => { if (prev.has(o.value)) { o.selected = true; restored += 1; } });
    if (restored === 0 && sel.options.length > 0) sel.options[0].selected = true;
  }

  function currentLevelMeta() {
    const name = $("level-select").value;
    return ((state.catalog && state.catalog.levels) || []).find((lv) => lv.name === name) || null;
  }

  function syncControlVisibility() {
    const lvl = currentLevelMeta();
    const needCohort = Boolean(lvl && lvl.requires_cohort);
    const needPicker = Boolean(lvl && lvl.requires_keys);
    $("cohort-wrap").classList.toggle("hidden", !needCohort);
    $("node-picker-wrap").classList.toggle("hidden", !needPicker);
    if (!needPicker || !state.catalog || !lvl) return;
    if (lvl.name === "entity") {
      state.nodeOptions = state.catalog.entities.map((e) => [e.entity_id, `${e.entity_id} — ${e.name}`]);
    } else {
      state.nodeOptions = ((state.catalog.groups && state.catalog.groups[lvl.name]) || []).map((v) => [v, v]);
    }
    renderNodeOptions();
  }

  function renderStatsTable(statsResp) {
    const tbody = $("stats-body");
    tbody.textContent = "";
    (statsResp.rows || []).forEach((r) => {
      const tr = document.createElement("tr");
      [
        r.window, fmtNum(r.min_kw, 1), fmtNum(r.p05_kw, 1), fmtNum(r.p50_kw, 1),
        fmtNum(r.mean_kw, 1), fmtNum(r.std_kw, 1), fmtNum(r.p95_kw, 1), fmtNum(r.p99_kw, 1),
        fmtNum(r.p999_kw, 1), fmtNum(r.max_kw, 1), fmtNum(r.peak_to_p50, 2),
        `${fmtNum(r.completeness_pct, 1)}%`, fmtNum(r.active_entities, 1),
      ].forEach((txt) => { const td = document.createElement("td"); td.textContent = txt; tr.appendChild(td); });
      tbody.appendChild(tr);
    });
  }

  function currentOverlays() {
    return { p50: $("ov-p50").checked, p95: $("ov-p95").checked, p999: $("ov-p999").checked };
  }

  function buildQueryParams() {
    const lvl = currentLevelMeta();
    const params = {
      source: $("source-select").value,
      level: $("level-select").value,
      resolution: $("resolution-select").value,
      covariate: $("covariate-select").value,
    };
    if (lvl && lvl.requires_cohort) params.cohort_before = $("cohort-select").value;
    if (!$("node-picker-wrap").classList.contains("hidden")) {
      const keys = Array.from($("node-select").selectedOptions).map((o) => o.value);
      if (keys.length > 0) params.keys = keys.join(",");
    }
    const startVal = $("start-input").value.trim();
    const endVal = $("end-input").value.trim();
    if (startVal || endVal) {
      if (startVal) params.start = startVal;
      if (endVal) params.end = endVal;
    } else {
      params.range = state.range;
    }
    return params;
  }

  async function refreshCharts() {
    setStatus("Loading…", false);
    try {
      const params = buildQueryParams();
      const [series, stats, profile] = await Promise.all([
        apiGet("/api/series", params), apiGet("/api/stats", params), apiGet("/api/profile", params),
      ]);
      state.lastSeries = series;
      state.lastStats = stats;
      state.lastProfile = profile;
      const fmtIso = (ts) => new Date(ts * 1000).toISOString().slice(0, 16) + "Z";
      $("series-meta").textContent = `Resolution: ${series.resolution} · Window: ${fmtIso(series.start_utc)} → ${fmtIso(series.end_utc)}`;
      $("diurnal-meta").textContent = `Series: ${profile.series_key} · TZ: ${profile.timezone}`;
      window.ForecastCharts.renderSeries($("series-chart"), series, stats, currentOverlays());
      renderStatsTable(stats);
      window.ForecastCharts.renderDiurnal($("diurnal-chart"), profile);
      window.ForecastCharts.renderDistribution($("dist-chart"), profile, state.distTab);
      setStatus("", false);
    } catch (err) {
      setStatus(err.message || String(err), true);
    }
  }

  function renderAttribution(sources) {
    const names = sources.map((s) => s.attribution).filter(Boolean);
    $("attribution-bar").textContent = names.length
      ? `Data Attribution (CC BY 4.0): ${names.join(" · ")}.`
      : "Data Attribution (CC BY 4.0)";
  }

  async function loadSources() {
    const resp = await apiGet("/api/sources");
    state.sources = resp.sources || [];
    const prev = $("source-select").value;
    fillSelect($("source-select"), state.sources.map((s) => [s.source_id, s.display_name]), false);
    if (prev && state.sources.some((s) => s.source_id === prev)) $("source-select").value = prev;
    renderAttribution(state.sources);
  }

  async function loadCatalog() {
    state.catalog = await apiGet("/api/entities", { source: $("source-select").value });
    fillSelect($("level-select"), (state.catalog.levels || []).map((lv) => [lv.name, lv.label]), false);
    if (state.catalog.default_level) $("level-select").value = state.catalog.default_level;
    fillSelect($("covariate-select"), (state.catalog.covariates || []).map((c) => [c.name, c.label]), true);
    fillSelect($("cohort-select"), (state.catalog.cohort_presets || []).map(([lbl, ts]) => [String(ts), `Pre-${lbl}`]), false);
    syncControlVisibility();
  }

  async function refreshAll() {
    try {
      if (!state.sources.length) await loadSources();
      renderFreshness(await apiGet("/api/health"));
      await loadCatalog();
      await refreshCharts();
    } catch (err) {
      setStatus(err.message || String(err), true);
    }
  }

  function setDistTab(tab) {
    state.distTab = tab;
    $("tab-duration").classList.toggle("active", tab === "duration");
    $("tab-histogram").classList.toggle("active", tab === "histogram");
    if (state.lastProfile) window.ForecastCharts.renderDistribution($("dist-chart"), state.lastProfile, tab);
  }

  function wireEvents() {
    $("source-select").addEventListener("change", () => loadCatalog().then(refreshCharts));
    $("level-select").addEventListener("change", () => { syncControlVisibility(); refreshCharts(); });
    ["cohort-select", "covariate-select", "resolution-select"].forEach((id) => $(id).addEventListener("change", refreshCharts));
    $("node-filter").addEventListener("input", renderNodeOptions);
    $("apply-btn").addEventListener("click", refreshCharts);
    ["ov-p50", "ov-p95", "ov-p999"].forEach((id) => $(id).addEventListener("change", () => {
      if (state.lastSeries) window.ForecastCharts.renderSeries($("series-chart"), state.lastSeries, state.lastStats, currentOverlays());
    }));
    document.querySelectorAll(".preset-group button").forEach((btn) => btn.addEventListener("click", () => {
      state.range = btn.dataset.range;
      $("start-input").value = "";
      $("end-input").value = "";
      document.querySelectorAll(".preset-group button").forEach((b) => b.classList.toggle("active", b === btn));
      refreshCharts();
    }));
    $("tab-duration").addEventListener("click", () => setDistTab("duration"));
    $("tab-histogram").addEventListener("click", () => setDistTab("histogram"));
  }

  document.addEventListener("DOMContentLoaded", () => { wireEvents(); refreshAll(); });
})();
