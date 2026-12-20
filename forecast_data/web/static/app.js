(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const RANGE_SECONDS = { "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400, "90d": 90 * 86400, "1y": 365 * 86400 };
  const state = {
    range: "7d", customWindow: false, distTab: "duration", sources: [], health: null, catalog: null,
    lastParams: null, lastSeries: null, lastStats: null, lastProfile: null, nodeOptions: [],
    queryController: null, extStatsController: null, querySeq: 0,
  };

  async function apiGet(path, params, signal) {
    const qs = new URLSearchParams();
    Object.entries(params || {}).forEach(([k, v]) => { if (v !== null && v !== undefined && v !== "") qs.set(k, String(v)); });
    const resp = await fetch(qs.toString() ? `${path}?${qs}` : path, signal ? { signal } : undefined);
    const text = await resp.text();
    let data = null;
    try { data = text ? JSON.parse(text) : {}; } catch (_e) { data = null; }
    if (!resp.ok) {
      const detail = (data && data.error) || (text ? text.slice(0, 160).trim() : `HTTP ${resp.status}`);
      throw new Error(detail || `HTTP ${resp.status}`);
    }
    if (data === null) throw new Error(`Invalid JSON from ${path}`);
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

  function fmtIsoMinute(ts) {
    return new Date(ts * 1000).toISOString().slice(0, 16) + "Z";
  }

  function fmtLag(sec) {
    if (sec === null || sec === undefined) return "no data";
    if (sec < 3600) return `${Math.round(sec / 60)}m lag`;
    return sec < 86400 ? `${(sec / 3600).toFixed(1)}h lag` : `${(sec / 86400).toFixed(1)}d lag`;
  }

  function appendRefreshButton(bar) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "Refresh";
    btn.addEventListener("click", refreshAll);
    bar.appendChild(btn);
  }

  function renderFreshness(health) {
    const bar = $("freshness-bar");
    bar.textContent = "";
    Object.values(health.sources || {}).forEach((src) => {
      const span = document.createElement("span");
      span.className = "pill";
      const latest = src.latest_utc ? fmtIsoMinute(src.latest_utc) : "empty";
      span.textContent = `${src.source}: ${latest} (${fmtLag(src.lag_seconds)}, ${src.observation_count.toLocaleString()} pts, ${src.entity_count} entities)`;
      bar.appendChild(span);
    });
    appendRefreshButton(bar);
  }

  function renderFreshnessError(msg) {
    const bar = $("freshness-bar");
    bar.textContent = "";
    const span = document.createElement("span");
    span.className = "pill";
    span.textContent = `Freshness error: ${msg || "unavailable"}`;
    bar.appendChild(span);
    appendRefreshButton(bar);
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
      const sorted = [...state.catalog.entities].sort(
        (a, b) => (b.last_seen_utc ?? -1) - (a.last_seen_utc ?? -1) || a.entity_id.localeCompare(b.entity_id)
      );
      state.nodeOptions = sorted.map((e) => [e.entity_id, `${e.entity_id} — ${e.name}`]);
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

  function computePresetWindow(sourceId, rangeKey) {
    const fresh = state.health && state.health.sources && state.health.sources[sourceId];
    const nowUtc = (state.health && state.health.now_utc) || Math.floor(Date.now() / 1000);
    const endUtc = (fresh && fresh.latest_utc !== null && fresh.latest_utc !== undefined)
      ? fresh.latest_utc + 300
      : Math.max(300, Math.floor(nowUtc / 300) * 300);
    const span = RANGE_SECONDS[rangeKey] || RANGE_SECONDS["7d"];
    let startUtc = (rangeKey === "all" && fresh && fresh.earliest_utc !== null && fresh.earliest_utc !== undefined)
      ? fresh.earliest_utc
      : Math.max(0, endUtc - span);
    if (startUtc >= endUtc) startUtc = Math.max(0, endUtc - 300);
    return { startUtc, endUtc };
  }

  function syncPresetInputs() {
    const sourceId = $("source-select").value;
    if (!sourceId || !state.health) return;
    const { startUtc, endUtc } = computePresetWindow(sourceId, state.range);
    $("start-input").value = fmtIsoMinute(startUtc);
    $("end-input").value = fmtIsoMinute(endUtc);
    state.customWindow = false;
    document.querySelectorAll("#explore-view .preset-group button").forEach((b) =>
      b.classList.toggle("active", b.dataset.range === state.range)
    );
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
    if (!$("start-input").value.trim() && !$("end-input").value.trim()) syncPresetInputs();
    const startVal = $("start-input").value.trim();
    const endVal = $("end-input").value.trim();
    if (startVal) params.start = startVal;
    if (endVal) params.end = endVal;
    if (!startVal && !endVal) params.range = state.range;
    return params;
  }

  function resetExtStatsBtn() {
    const btn = $("load-ext-stats-btn");
    btn.disabled = false;
    btn.textContent = "Load 30d / 90d / 1y";
  }

  function isAbort(err) {
    return Boolean(err && err.name === "AbortError");
  }

  function fetchSeries(params, signal, seq, errors) {
    return apiGet("/api/series", params, signal).then((series) => {
      if (seq !== state.querySeq) return;
      state.lastSeries = series;
      if (!$("start-input").value.trim()) $("start-input").value = fmtIsoMinute(series.start_utc);
      if (!$("end-input").value.trim()) $("end-input").value = fmtIsoMinute(series.end_utc);
      $("series-meta").textContent = `Resolution: ${series.resolution} · Window: ${fmtIsoMinute(series.start_utc)} → ${fmtIsoMinute(series.end_utc)}`;
      window.ForecastCharts.renderSeries($("series-chart"), series, state.lastStats, currentOverlays());
    }).catch((err) => { if (!isAbort(err) && seq === state.querySeq) errors.push(`Series: ${err.message}`); });
  }

  function fetchStats(params, signal, seq, errors) {
    return apiGet("/api/stats", params, signal).then((stats) => {
      if (seq !== state.querySeq) return;
      state.lastStats = stats;
      renderStatsTable(stats);
      if (state.lastSeries) window.ForecastCharts.renderSeries($("series-chart"), state.lastSeries, stats, currentOverlays());
    }).catch((err) => { if (!isAbort(err) && seq === state.querySeq) errors.push(`Stats: ${err.message}`); });
  }

  function fetchProfile(params, signal, seq, errors) {
    return apiGet("/api/profile", params, signal).then((profile) => {
      if (seq !== state.querySeq) return;
      state.lastProfile = profile;
      $("diurnal-meta").textContent = `Series: ${profile.series_key} · TZ: ${profile.timezone}`;
      window.ForecastCharts.renderDiurnal($("diurnal-chart"), profile);
      window.ForecastCharts.renderDistribution($("dist-chart"), profile, state.distTab);
    }).catch((err) => { if (!isAbort(err) && seq === state.querySeq) errors.push(`Profile: ${err.message}`); });
  }

  async function refreshCharts() {
    if (state.queryController) state.queryController.abort();
    if (state.extStatsController) state.extStatsController.abort();
    const ctrl = new AbortController();
    state.queryController = ctrl;
    const seq = ++state.querySeq;
    const params = buildQueryParams();
    state.lastParams = params;
    state.lastSeries = null;
    state.lastStats = null;
    resetExtStatsBtn();
    setStatus("Loading…", false);
    const errors = [];
    await Promise.allSettled([
      fetchSeries(params, ctrl.signal, seq, errors),
      fetchStats(params, ctrl.signal, seq, errors),
      fetchProfile(params, ctrl.signal, seq, errors),
    ]);
    if (seq !== state.querySeq) return;
    setStatus(errors.join(" · "), errors.length > 0);
  }

  async function loadExtendedStats() {
    if (!state.lastParams) return;
    if (state.extStatsController) state.extStatsController.abort();
    const ctrl = new AbortController();
    state.extStatsController = ctrl;
    const btn = $("load-ext-stats-btn");
    btn.disabled = true;
    btn.textContent = "Loading 30d / 90d / 1y…";
    try {
      const stats = await apiGet("/api/stats", { ...state.lastParams, windows: "all" }, ctrl.signal);
      if (ctrl.signal.aborted) return;
      state.lastStats = stats;
      renderStatsTable(stats);
      if (state.lastSeries) window.ForecastCharts.renderSeries($("series-chart"), state.lastSeries, stats, currentOverlays());
      btn.textContent = "30d / 90d / 1y loaded";
    } catch (err) {
      if (isAbort(err)) return;
      resetExtStatsBtn();
      setStatus(`Extended stats: ${err.message}`, true);
    }
  }

  function renderAttribution(sources) {
    const names = sources.map((s) => s.attribution).filter(Boolean);
    $("attribution-bar").textContent = names.length
      ? `Data Attribution (CC BY 4.0): ${names.join(" · ")}.`
      : "Data Attribution (CC BY 4.0)";
  }

  function populateSources(sources, health) {
    state.sources = sources || [];
    const prev = $("source-select").value;
    fillSelect($("source-select"), state.sources.map((s) => [s.source_id, s.display_name]), false);
    if (prev && state.sources.some((s) => s.source_id === prev)) {
      $("source-select").value = prev;
    } else if (health && health.sources) {
      const populated = state.sources.find((s) => (health.sources[s.source_id]?.observation_count || 0) > 0);
      if (populated) $("source-select").value = populated.source_id;
    }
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
      const srcPromise = state.sources.length ? Promise.resolve({ sources: state.sources }) : apiGet("/api/sources");
      const healthPromise = apiGet("/api/health");
      const srcPayload = await srcPromise;
      populateSources(srcPayload.sources, state.health);
      const [healthRes] = await Promise.allSettled([healthPromise]);
      const health = healthRes.status === "fulfilled" ? healthRes.value : null;
      state.health = health;
      populateSources(state.sources, health);
      if (health) {
        renderFreshness(health);
        if (window.ForecastCompare) window.ForecastCompare.updateHealth(health);
      } else {
        renderFreshnessError(healthRes.reason && healthRes.reason.message);
      }
      if (!state.customWindow) syncPresetInputs();
      await loadCatalog();
      if ($("compare-view").classList.contains("hidden")) await refreshCharts();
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

  function setMode(mode) {
    const isCompare = mode === "compare";
    if (isCompare) {
      if (state.queryController) state.queryController.abort();
      if (state.extStatsController) state.extStatsController.abort();
    }
    $("explore-view").classList.toggle("hidden", isCompare);
    $("compare-view").classList.toggle("hidden", !isCompare);
    $("mode-explore-btn").classList.toggle("active", !isCompare);
    $("mode-compare-btn").classList.toggle("active", isCompare);
    $("mode-explore-btn").setAttribute("aria-selected", String(!isCompare));
    $("mode-compare-btn").setAttribute("aria-selected", String(isCompare));
    if (isCompare && window.ForecastCompare) {
      window.ForecastCompare.onActivate({ apiGet, sources: state.sources, health: state.health, fmtIsoMinute });
    } else if (!isCompare && !state.lastSeries) {
      refreshCharts();
    }
  }

  function wireEvents() {
    $("mode-explore-btn").addEventListener("click", () => setMode("explore"));
    $("mode-compare-btn").addEventListener("click", () => setMode("compare"));
    $("source-select").addEventListener("change", () =>
      loadCatalog()
        .then(() => { if (!state.customWindow) syncPresetInputs(); return refreshCharts(); })
        .catch((err) => setStatus(err.message || String(err), true))
    );
    $("level-select").addEventListener("change", () => { syncControlVisibility(); refreshCharts(); });
    ["cohort-select", "covariate-select", "resolution-select"].forEach((id) => $(id).addEventListener("change", refreshCharts));
    $("node-filter").addEventListener("input", renderNodeOptions);
    ["start-input", "end-input"].forEach((id) => {
      $(id).addEventListener("input", () => {
        state.customWindow = true;
        document.querySelectorAll("#explore-view .preset-group button").forEach((b) => b.classList.remove("active"));
      });
      $(id).addEventListener("keydown", (ev) => { if (ev.key === "Enter") refreshCharts(); });
    });
    $("apply-btn").addEventListener("click", refreshCharts);
    $("load-ext-stats-btn").addEventListener("click", loadExtendedStats);
    ["ov-p50", "ov-p95", "ov-p999"].forEach((id) => $(id).addEventListener("change", () => {
      if (state.lastSeries) window.ForecastCharts.renderSeries($("series-chart"), state.lastSeries, state.lastStats, currentOverlays());
    }));
    document.querySelectorAll("#explore-view .preset-group button").forEach((btn) => btn.addEventListener("click", () => {
      state.range = btn.dataset.range;
      syncPresetInputs();
      refreshCharts();
    }));
    $("tab-duration").addEventListener("click", () => setDistTab("duration"));
    $("tab-histogram").addEventListener("click", () => setDistTab("histogram"));
  }

  document.addEventListener("DOMContentLoaded", () => { wireEvents(); refreshAll(); });
})();
