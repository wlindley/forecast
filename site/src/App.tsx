import { useEffect, useState, type ReactElement } from "react";
import type { BrowserPorts } from "./boundaries/browser";
import { Layout } from "./components/Layout";
import type { PageRegistry } from "./pages/registry";
import type { RefreshController, RefreshState } from "./state/refreshController";
import type { HashRouter, ParsedRoute } from "./state/router";

export interface AppProps {
  readonly router: HashRouter;
  readonly controller: RefreshController;
  readonly registry: PageRegistry;
  readonly ports: BrowserPorts;
}

function renderBody(
  state: RefreshState,
  registry: PageRegistry,
  timeZone: string,
  query: Readonly<Record<string, string>>,
  onNavigate: (sectionId: string) => void,
  onQueryChange: (nextQuery: Readonly<Record<string, string>>) => void,
  onRefresh: () => void,
  onLoadCompanion: (sectionId: string, dataPath: string) => void,
  onLoadTrace: (tracePath: string) => void,
): ReactElement {
  if (!state.manifest) {
    if (state.phase === "error") {
      return (
        <section className="card">
          <h2>Unable to load status manifest</h2>
          <p className="meta">{state.lastError ?? "Check your network connection and retry."}</p>
          <button type="button" className="btn" onClick={onRefresh}>Retry</button>
        </section>
      );
    }
    return <section className="card"><p className="meta">Loading status data…</p></section>;
  }

  const entry = state.manifest.sections.find((s) => s.id === state.activeSectionId);
  if (!entry) {
    return (
      <section className="card">
        <h2>Unknown section: <span className="mono">{state.activeSectionId}</span></h2>
        <p className="meta">This section is not registered in the current status manifest.</p>
        <button type="button" className="btn" onClick={() => onNavigate("overview")}>
          Go to System Overview
        </button>
      </section>
    );
  }

  const Page = registry.resolve(entry.id);
  const snapshot = state.sections[entry.id] ?? null;
  return (
    <Page
      manifest={state.manifest}
      entry={entry}
      snapshot={snapshot}
      onNavigate={onNavigate}
      timeZone={timeZone}
      query={query}
      onQueryChange={onQueryChange}
      sections={state.sections}
      onLoadCompanion={onLoadCompanion}
      traces={state.traces}
      onLoadTrace={onLoadTrace}
    />
  );
}

export function App({ router, controller, registry, ports }: AppProps): ReactElement {
  const [route, setRoute] = useState<ParsedRoute>(() => router.currentRoute());
  const [refreshState, setRefreshState] = useState<RefreshState>(() => controller.getState());
  const [nowMs, setNowMs] = useState<number>(() => ports.clock.nowMs());

  useEffect(() => {
    const unsubState = controller.subscribe((next) => {
      setRefreshState(next);
      setNowMs(ports.clock.nowMs());
    });
    const unsubRoute = router.subscribe((nextRoute) => {
      setRoute(nextRoute);
      void controller.setActiveSection(nextRoute.sectionId);
    });
    const tickId = ports.timers.setInterval(() => setNowMs(ports.clock.nowMs()), 30_000);
    void controller.start(router.currentRoute().sectionId);
    return () => {
      ports.timers.clearInterval(tickId);
      unsubRoute();
      unsubState();
      controller.stop();
    };
  }, [controller, ports, router]);

  const timeZone = ports.clock.timeZone();
  const handleNavigate = (sectionId: string): void => router.navigate(sectionId);
  const handleQueryChange = (nextQuery: Readonly<Record<string, string>>): void => {
    router.navigate(route.sectionId, nextQuery);
  };
  const handleRefresh = (): void => { void controller.refreshNow(); };
  const handleLoadCompanion = (sectionId: string, dataPath: string): void => {
    void controller.loadCompanionSection(sectionId, dataPath);
  };
  const handleLoadTrace = (tracePath: string): void => {
    void controller.loadTraceShard(tracePath);
  };

  return (
    <Layout
      manifest={refreshState.manifest}
      activeSectionId={route.sectionId}
      phase={refreshState.phase}
      offline={refreshState.offline}
      nowMs={nowMs}
      timeZone={timeZone}
      onNavigate={handleNavigate}
      onRefresh={handleRefresh}
    >
      {renderBody(
        refreshState, registry, timeZone, route.query,
        handleNavigate, handleQueryChange, handleRefresh, handleLoadCompanion, handleLoadTrace,
      )}
    </Layout>
  );
}
