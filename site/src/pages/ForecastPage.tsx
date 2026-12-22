import { useEffect, useState, type ReactElement } from "react";
import { ActiveForecastPanel } from "../components/forecast/ActiveForecastPanel";
import { buildForecastViewModel, type ForecastViewModel } from "../components/forecast/forecastDataWiring";
import { ForecastLeaderboard } from "../components/forecast/ForecastLeaderboard";
import { formatHorizonTitle } from "../components/forecast/formatters";
import type { HorizonSlug } from "../components/forecast/forecastState";
import { HorizonDeck } from "../components/forecast/HorizonDeck";
import { ModelComparePanel } from "../components/forecast/ModelComparePanel";
import { ModelDossier } from "../components/forecast/ModelDossier";
import { Tier3Details } from "../components/forecast/Tier3Details";
import "../components/forecast/forecast.css";
import { InspectorShell } from "../components/InspectorShell";
import { DEFAULT_SORT_DIR, type LeaderboardSortKey, type SortDirection } from "../components/modelsLeaderboard";
import { StatusBadge } from "../components/StatusBadge";
import type { ViewPageProps } from "./pageProps";

function SectionStateCard({ title, phase, message }: { readonly title: string; readonly phase: "loading" | "pending" | "error"; readonly message: string | null }): ReactElement {
  return (
    <section className="card card--padded" data-section-state={phase}>
      <div className="card-head"><h2>{title}</h2><StatusBadge status={phase === "error" ? "error" : "pending"} /></div>
      <p className={phase === "error" ? "fc-status-note fc-status-note--err" : "meta"}>{message ?? "Awaiting snapshot data…"}</p>
    </section>
  );
}

function collectPendingCompanions(
  vm: ForecastViewModel,
  sections: ViewPageProps["sections"],
): readonly string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const add = (id: string | null, path: string | null): void => {
    if (!id || !path || sections[id] || seen.has(id)) return;
    seen.add(id);
    out.push(`${id}=${path}`);
  };
  for (const card of vm.cards) add(card.preloadActiveId, card.preloadActivePath);
  add(vm.activeCard.activeCompanionId, vm.activeCard.activeCompanionPath);
  add(vm.activeCard.modelsCompanionId, vm.activeCard.modelsCompanionPath);
  return out;
}

function useForecastSideEffects(
  vm: ForecastViewModel,
  sections: ViewPageProps["sections"],
  onLoadCompanion: ViewPageProps["onLoadCompanion"],
  onLoadTrace: ViewPageProps["onLoadTrace"],
): void {
  const companionKey = collectPendingCompanions(vm, sections).join("|");
  useEffect(() => {
    if (!companionKey) return;
    for (const item of companionKey.split("|")) {
      const eq = item.indexOf("=");
      if (eq > 0) onLoadCompanion(item.slice(0, eq), item.slice(eq + 1));
    }
  }, [companionKey, onLoadCompanion]);
  const traceKey = [...new Set([...vm.pendingActiveTraces, ...vm.pendingSparkTraces, ...vm.pendingCompareTraces])].join("|");
  useEffect(() => {
    if (!traceKey) return;
    for (const tp of traceKey.split("|")) onLoadTrace(tp);
  }, [onLoadTrace, traceKey]);
}

function toggleSeriesId(current: readonly string[], seriesId: string, allCount: number): string {
  const minSel = Math.min(2, allCount);
  if (current.includes(seriesId)) return (current.length > minSel ? current.filter((id) => id !== seriesId) : current).join(",");
  return [...current, seriesId].join(",");
}

function ActivePanelSlot({ vm, timeZone, onQueryChange, onScrubLockChange }: { readonly vm: ForecastViewModel; readonly timeZone?: string; readonly onQueryChange: ViewPageProps["onQueryChange"]; readonly onScrubLockChange?: ViewPageProps["onScrubLockChange"] }): ReactElement {
  if (vm.activeState.phase !== "ready" || !vm.activeState.data || vm.hydratedSeries.length === 0) {
    return <SectionStateCard title={`Active Forecast · ${formatHorizonTitle(vm.horizon)}`} phase={vm.activeState.phase === "ready" ? "pending" : vm.activeState.phase} message={vm.activeState.message} />;
  }
  return (
    <ActiveForecastPanel
      payload={vm.activeState.data} hydratedSeries={vm.hydratedSeries} horizon={vm.horizon} mode={vm.mode} win={vm.win}
      selectedSeriesIds={vm.selectedSeriesIds} singleSeriesId={vm.singleSeriesId} persistenceWqlPct={vm.persistenceWqlPct}
      persistenceByTs={vm.persistenceByTs} loadingTraces={vm.pendingActiveTraces.length > 0} timeZone={timeZone}
      onModeChange={(mode) => onQueryChange({ mode })} onWindowChange={(win) => onQueryChange({ win })}
      onToggleSeries={(id) => onQueryChange({ series: toggleSeriesId(vm.selectedSeriesIds, id, vm.hydratedSeries.length) })}
      onSelectSeriesIds={(ids) => onQueryChange({ series: ids.join(",") })}
      onSelectSingleSeries={(single) => onQueryChange({ single })} onJumpToSingle={(single) => onQueryChange({ mode: "single", single })}
      onScrubLockChange={onScrubLockChange}
    />
  );
}

function ComparePanelSlot({ vm, timeZone, onSetCompareA, onSetCompareB, onQueryChange, onScrubLockChange }: { readonly vm: ForecastViewModel; readonly timeZone?: string; readonly onSetCompareA: (a: string) => void; readonly onSetCompareB: (b: string) => void; readonly onQueryChange: ViewPageProps["onQueryChange"]; readonly onScrubLockChange?: ViewPageProps["onScrubLockChange"] }): ReactElement {
  if (vm.modelsState.phase !== "ready" || !vm.modelsState.data || vm.rows.length === 0) {
    return <SectionStateCard title={`Head-to-Head Model Comparison · ${formatHorizonTitle(vm.horizon)}`} phase={vm.modelsState.phase === "ready" ? "pending" : vm.modelsState.phase} message={vm.modelsState.message} />;
  }
  return (
    <ModelComparePanel
      horizon={vm.horizon} rows={vm.rows} modelA={vm.compareA} modelB={vm.compareB} seriesIds={vm.compareSeriesIds}
      activeSeriesId={vm.compareSeriesId} traceA={vm.traceA} traceB={vm.traceB}
      targetQuantile={vm.activeState.data?.targetQuantile ?? 0.999} loadingTraces={vm.pendingCompareTraces.length > 0}
      timeZone={timeZone} onChangeModelA={onSetCompareA} onChangeModelB={onSetCompareB}
      onChangeSeries={(cmpSeries) => onQueryChange({ cmpSeries })} onScrubLockChange={onScrubLockChange}
    />
  );
}

function ForecastBenchMain({ vm, sortKey, sortDir, timeZone, onSort, onSelectModel, onSetCompareA, onSetCompareB, onQueryChange, onScrubLockChange }: { readonly vm: ForecastViewModel; readonly sortKey: LeaderboardSortKey; readonly sortDir: SortDirection; readonly timeZone?: string; readonly onSort: (k: LeaderboardSortKey) => void; readonly onSelectModel: (a: string) => void; readonly onSetCompareA: (a: string) => void; readonly onSetCompareB: (b: string) => void; readonly onQueryChange: ViewPageProps["onQueryChange"]; readonly onScrubLockChange?: ViewPageProps["onScrubLockChange"] }): ReactElement {
  return (
    <div className="bench-main">
      <div className={`fc-tab-panel${vm.phoneTab === "active" ? " fc-tab-active" : ""}`}>
        <ActivePanelSlot vm={vm} timeZone={timeZone} onQueryChange={onQueryChange} onScrubLockChange={onScrubLockChange} />
      </div>
      <div className={`fc-tab-panel${vm.phoneTab === "leaderboard" ? " fc-tab-active" : ""}`}>
        {vm.modelsState.phase === "ready" && vm.modelsState.data ? (
          <ForecastLeaderboard horizon={vm.horizon} rows={vm.rows} sortKey={sortKey} sortDir={sortDir} selectedModelAlias={vm.inspectedModel?.modelAlias ?? null} compareA={vm.compareA} compareB={vm.compareB} onSort={onSort} onSelectModel={onSelectModel} onSetCompareA={onSetCompareA} onSetCompareB={onSetCompareB} onOpenMobileCompare={() => onQueryChange({ ftab: "compare" })} />
        ) : (
          <SectionStateCard title={`Model Leaderboard · ${formatHorizonTitle(vm.horizon)}`} phase={vm.modelsState.phase === "ready" ? "pending" : vm.modelsState.phase} message={vm.modelsState.message} />
        )}
      </div>
      <div className={`fc-tab-panel${vm.phoneTab === "compare" ? " fc-tab-active" : ""}`}>
        <ComparePanelSlot vm={vm} timeZone={timeZone} onSetCompareA={onSetCompareA} onSetCompareB={onSetCompareB} onQueryChange={onQueryChange} onScrubLockChange={onScrubLockChange} />
      </div>
      <Tier3Details distributions={vm.modelsState.data?.monteCarloDistributions ?? []} timeline={vm.activeState.data?.timeline ?? []} skippedModels={vm.modelsState.data?.skippedModels ?? vm.modelsState.data?.latestRun.skippedModels ?? []} recentRuns={vm.modelsState.data?.recentRuns ?? []} timeZone={timeZone} />
    </div>
  );
}

export function ForecastPage({ sections, traces, query, nowMs, timeZone, onNavigate, onQueryChange, onLoadCompanion, onLoadTrace, onScrubLockChange }: ViewPageProps): ReactElement {
  const [sortKey, setSortKey] = useState<LeaderboardSortKey>("normalizedPinballPct");
  const [sortDir, setSortDir] = useState<SortDirection>("asc");
  const [mobileInspectorOpen, setMobileInspectorOpen] = useState(false);
  const vm = buildForecastViewModel(sections, traces, query, sortKey, sortDir);
  useForecastSideEffects(vm, sections, onLoadCompanion, onLoadTrace);

  const handleSelectHorizon = (slug: HorizonSlug): void => {
    onQueryChange({ horizon: slug });
    const c = vm.cards.find((card) => card.slug === slug);
    if (c?.activeCompanionId && c.activeCompanionPath && !sections[c.activeCompanionId]) onLoadCompanion(c.activeCompanionId, c.activeCompanionPath);
    if (c?.modelsCompanionId && c.modelsCompanionPath && !sections[c.modelsCompanionId]) onLoadCompanion(c.modelsCompanionId, c.modelsCompanionPath);
  };
  const handleSort = (k: LeaderboardSortKey): void => (k === sortKey ? setSortDir((p) => (p === "asc" ? "desc" : "asc")) : (setSortKey(k), setSortDir(DEFAULT_SORT_DIR[k])));
  const handleSetCompareA = (alias: string): void => onQueryChange({ cmpA: alias, cmpB: (alias === vm.compareB ? vm.compareA : vm.compareB) ?? null, cmp: null });
  const handleSetCompareB = (alias: string): void => onQueryChange({ cmpA: (alias === vm.compareA ? vm.compareB : vm.compareA) ?? null, cmpB: alias, cmp: null });
  return (
    <div className="fc-page" data-view-page="forecast">
      <HorizonDeck cards={vm.cards} activeHorizon={vm.horizon} phoneTab={vm.phoneTab} nowMs={nowMs} onSelectHorizon={handleSelectHorizon} onSelectPhoneTab={(ftab) => onQueryChange({ ftab })} />
      <div className="bench-grid">
        <ForecastBenchMain vm={vm} sortKey={sortKey} sortDir={sortDir} timeZone={timeZone} onSort={handleSort} onSelectModel={(a) => { onQueryChange({ inspect: `model:${a}` }); setMobileInspectorOpen(true); }} onSetCompareA={handleSetCompareA} onSetCompareB={handleSetCompareB} onQueryChange={onQueryChange} onScrubLockChange={onScrubLockChange} />
        <InspectorShell title={vm.inspectExplicit ? "Model Dossier" : "Horizon Champion Dossier"} badge={vm.inspectedModel?.isActiveChampion ? <span className="pill pill--accent">{vm.horizon} Active</span> : null} mobileOpen={mobileInspectorOpen || vm.inspectExplicit} onCloseMobile={() => { setMobileInspectorOpen(false); if (query.inspect) onQueryChange({ inspect: null }); }}>
          <ModelDossier model={vm.inspectedModel} horizon={vm.horizon} isCompareA={vm.inspectedModel?.modelAlias === vm.compareA} isCompareB={vm.inspectedModel?.modelAlias === vm.compareB} timeZone={timeZone} onSetCompareA={handleSetCompareA} onSetCompareB={handleSetCompareB} onInspectDataSlas={() => onNavigate("data", { tab: "slas" })} />
        </InspectorShell>
      </div>
    </div>
  );
}
