(function (global) {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const RANGE_SEC = { "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400, "90d": 90 * 86400 };

  function fillSelect(el, items) {
    el.textContent = "";
    items.forEach(([v, l]) => {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = l;
      el.appendChild(o);
    });
  }

  function levelMeta(cat, name) {
    return ((cat && cat.levels) || []).find((lv) => lv.name === name) || null;
  }

  function sharedPresetWindow(deps, rangeKey) {
    const h = deps.health;
    const nowUtc = (h && h.now_utc) || Math.floor(Date.now() / 1000);
    const refFresh = h && h.sources && h.sources[$("cmp-ref-source").value];
    const tgtFresh = h && h.sources && h.sources[$("cmp-tgt-source").value];
    const latestVals = [refFresh && refFresh.latest_utc, tgtFresh && tgtFresh.latest_utc]
      .filter((v) => v !== null && v !== undefined);
    const endUtc = latestVals.length ? Math.min(...latestVals) + 300 : Math.max(300, Math.floor(nowUtc / 300) * 300);
    const startUtc = Math.max(0, endUtc - (RANGE_SEC[rangeKey] || RANGE_SEC["7d"]));
    return { startUtc, endUtc };
  }

  function syncWindowInputs(st) {
    const { startUtc, endUtc } = sharedPresetWindow(st.deps, st.range);
    $("cmp-start").value = st.deps.fmtIsoMinute(startUtc);
    $("cmp-end").value = st.deps.fmtIsoMinute(endUtc);
    st.customWin = false;
    document.querySelectorAll("#cmp-presets button").forEach((b) => b.classList.toggle("active", b.dataset.range === st.range));
  }

  function windowParams(st) {
    if (!$("cmp-start").value.trim() && !$("cmp-end").value.trim()) syncWindowInputs(st);
    return { start: $("cmp-start").value.trim(), end: $("cmp-end").value.trim() };
  }

  function windowSpanSeconds(st) {
    const s = Date.parse($("cmp-start").value.trim());
    const e = Date.parse($("cmp-end").value.trim());
    return Number.isFinite(s) && Number.isFinite(e) ? Math.max(0, (e - s) / 1000) : (RANGE_SEC[st.range] || RANGE_SEC["7d"]);
  }

  function keyOptions(cat, levelName) {
    if (!cat) return [];
    if (levelName === "entity") {
      return [...(cat.entities || [])]
        .sort((a, b) => (b.last_seen_utc ?? -1) - (a.last_seen_utc ?? -1) || a.entity_id.localeCompare(b.entity_id))
        .map((e) => [e.entity_id, `${e.entity_id} — ${e.name}`]);
    }
    return ((cat.groups && cat.groups[levelName]) || []).map((g) => [g, g]);
  }

  function renderTgtKeyOptions(st, keepSelected) {
    const q = ($("cmp-tgt-filter").value || "").trim().toLowerCase();
    const sel = $("cmp-tgt-key");
    const prev = keepSelected ? sel.value : "";
    const filtered = st.tgtNodeOpts.filter(([v, l]) => !q || v.toLowerCase().includes(q) || l.toLowerCase().includes(q));
    fillSelect(sel, filtered);
    if (prev && filtered.some(([v]) => v === prev)) sel.value = prev;
  }

  function syncRoleControls(st, role) {
    const sid = $(`cmp-${role}-source`).value;
    const cat = st.catalogs[sid];
    const lvl = levelMeta(cat, $(`cmp-${role}-level`).value);
    const needKey = Boolean(lvl && lvl.requires_keys);
    $(`cmp-${role}-key-wrap`).classList.toggle("hidden", !needKey);
    if (!needKey) return;
    const opts = keyOptions(cat, lvl.name);
    if (role === "tgt") {
      st.tgtNodeOpts = opts;
      renderTgtKeyOptions(st, true);
    } else {
      const sel = $("cmp-ref-key");
      const prev = sel.value;
      fillSelect(sel, opts);
      if (prev && opts.some(([v]) => v === prev)) sel.value = prev;
    }
  }

  async function loadRoleCatalog(st, role) {
    const sid = $(`cmp-${role}-source`).value;
    if (!st.catalogs[sid]) st.catalogs[sid] = await st.deps.apiGet("/api/entities", { source: sid });
    const cat = st.catalogs[sid];
    const levels = (cat.levels || []).filter((lv) => !lv.requires_cohort);
    fillSelect($(`cmp-${role}-level`), levels.map((lv) => [lv.name, lv.label]));
    if (cat.default_level && levels.some((lv) => lv.name === cat.default_level)) $(`cmp-${role}-level`).value = cat.default_level;
    syncRoleControls(st, role);
  }

  function seriesQueryFor(st, role) {
    const params = { source: $(`cmp-${role}-source`).value, level: $(`cmp-${role}-level`).value, ...windowParams(st) };
    if (!$(`cmp-${role}-key-wrap`).classList.contains("hidden") && $(`cmp-${role}-key`).value) {
      params.keys = $(`cmp-${role}-key`).value;
    }
    return params;
  }

  function findRowP50(summary, key) {
    if (!summary || !summary.rows) return null;
    const row = key ? summary.rows.find((r) => r.key === key) : summary.rows[0];
    return row ? row.p50_kw : null;
  }

  function sourceTz(deps, sid) {
    const src = (deps.sources || []).find((s) => s.source_id === sid);
    return (src && src.timezone) || "UTC";
  }

  function buildOverlayInputs(st) {
    const refSrc = $("cmp-ref-source").value;
    const tgtSrc = $("cmp-tgt-source").value;
    const tgtLvl = $("cmp-tgt-level").value;
    const refPt = st.refSeries && st.refSeries.series && st.refSeries.series[0];
    const tgtPt = st.tgtSeries && st.tgtSeries.series && st.tgtSeries.series[0];
    const refPlot = refPt ? {
      label: `${refSrc}/${refPt.key}`, points: refPt.points,
      timezone: sourceTz(st.deps, refSrc), p50Kw: findRowP50(st.refSummary, refPt.key),
    } : null;
    const tgtPlot = tgtPt ? {
      label: `${tgtSrc}/${tgtLvl}/${tgtPt.key}`, points: tgtPt.points,
      timezone: sourceTz(st.deps, tgtSrc), p50Kw: findRowP50(st.tgtSummaries[tgtLvl], tgtPt.key),
    } : null;
    return { refPlot, tgtPlot };
  }

  global.ForecastCompareControls = {
    fillSelect, syncWindowInputs, windowParams, windowSpanSeconds,
    renderTgtKeyOptions, syncRoleControls, loadRoleCatalog, seriesQueryFor, buildOverlayInputs,
  };
})(window);
