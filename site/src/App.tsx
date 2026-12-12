/**
 * Root SPA shell wiring `HashRouter`, `RefreshController`, `PageRegistry`, and `Layout`.
 *
 * User docs:
 *   Mounted by `main.tsx` with production `BrowserPorts`, or instantiated in
 *   tests with injected fake dependencies.
 *
 * Maintainer docs:
 *   Thin coordinator component with zero direct browser global calls. All
 *   timers, network fetches, and hash navigation flow through injected ports.
 */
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
  onNavigate: (sectionId: string) => void,
  onRefresh: () => void,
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
  const handleRefresh = (): void => { void controller.refreshNow(); };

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
      {renderBody(refreshState, registry, timeZone, handleNavigate, handleRefresh)}
    </Layout>
  );
}
