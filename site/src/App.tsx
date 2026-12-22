import { useCallback, useEffect, useMemo, useState, type ReactElement } from "react";
import type { BrowserPorts, ThemeMode } from "./boundaries/browser";
import { KeyboardShortcutsModal } from "./components/KeyboardShortcutsModal";
import { Layout } from "./components/Layout";
import type { ViewRegistry } from "./pages/registry";
import type { RefreshController, RefreshState } from "./state/refreshController";
import type { HashRouter, ParsedRoute } from "./state/router";
import type { ThemeController } from "./state/theme";
import { buildSystemHealthSummary, type SystemHealthSummary } from "./state/triage";
import { VIEW_IDS, VIEW_META, mergeQuery, normalizeRoute, type ViewId } from "./state/viewRoutes";

const HORIZON_SLUGS = ["1h", "1w", "1m"] as const;

export interface AppProps {
  readonly router: HashRouter;
  readonly controller: RefreshController;
  readonly registry: ViewRegistry;
  readonly ports: BrowserPorts;
  readonly themeController?: ThemeController;
}

export function isEditableTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== "object") return false;
  const el = target as { readonly tagName?: string; readonly isContentEditable?: boolean };
  if (el.isContentEditable) return true;
  const tag = (el.tagName ?? "").toUpperCase();
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}

export function cycleHorizonSlug(current: string | undefined, delta: -1 | 1): string {
  const idx = HORIZON_SLUGS.indexOf((current ?? "1h") as (typeof HORIZON_SLUGS)[number]);
  const safeIdx = idx >= 0 ? idx : 0;
  return HORIZON_SLUGS[(safeIdx + delta + HORIZON_SLUGS.length) % HORIZON_SLUGS.length];
}

function renderViewBody(
  state: RefreshState,
  viewId: ViewId,
  query: Readonly<Record<string, string>>,
  health: SystemHealthSummary,
  nowMs: number,
  timeZone: string,
  registry: ViewRegistry,
  onNavigate: (nextView: ViewId, nextQuery?: Readonly<Record<string, string>>) => void,
  onQueryChange: (patch: Readonly<Record<string, string | null>>) => void,
  onRefresh: () => void,
  onLoadCompanion: (sectionId: string, dataPath: string) => void,
  onLoadTrace: (tracePath: string) => void,
  onScrubLockChange: (locked: boolean) => void,
): ReactElement {
  if (!state.manifest) {
    if (state.phase === "error") {
      return (
        <section className="card card--padded">
          <h2>Unable to load status manifest</h2>
          <p className="meta">{state.lastError ?? "Check your network connection and retry."}</p>
          <button type="button" className="btn" onClick={onRefresh}>Retry</button>
        </section>
      );
    }
    return <section className="card card--padded"><p className="meta">Loading status data…</p></section>;
  }
  const ViewPage = registry.resolve(viewId);
  return (
    <ViewPage
      manifest={state.manifest}
      sections={state.sections}
      traces={state.traces}
      health={health}
      query={query}
      nowMs={nowMs}
      timeZone={timeZone}
      onNavigate={onNavigate}
      onQueryChange={onQueryChange}
      onLoadCompanion={onLoadCompanion}
      onLoadTrace={onLoadTrace}
      onScrubLockChange={onScrubLockChange}
    />
  );
}

function useGlobalShortcuts(
  viewId: ViewId,
  horizon: string | undefined,
  onNavigate: (nextView: ViewId) => void,
  onCycleHorizon: (delta: -1 | 1) => void,
  onToggleTheme: () => void,
  onToggleShortcuts: () => void,
  onEscape: () => void,
): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === "Escape") {
        onEscape();
        return;
      }
      if (isEditableTarget(event.target)) return;
      if (event.key === "1" || event.key === "2" || event.key === "3" || event.key === "4") {
        const targetView = VIEW_IDS[Number(event.key) - 1];
        if (targetView) onNavigate(targetView);
      } else if (event.key === "[" && viewId === "forecast") {
        onCycleHorizon(-1);
      } else if (event.key === "]" && viewId === "forecast") {
        onCycleHorizon(1);
      } else if (event.key === "?") {
        event.preventDefault();
        onToggleShortcuts();
      } else if (event.key === "t" || event.key === "T") {
        onToggleTheme();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [horizon, onCycleHorizon, onEscape, onNavigate, onToggleShortcuts, onToggleTheme, viewId]);
}

export function App({ router, controller, registry, ports, themeController }: AppProps): ReactElement {
  const [route, setRoute] = useState<ParsedRoute>(() => router.currentRoute());
  const [refreshState, setRefreshState] = useState<RefreshState>(() => controller.getState());
  const [nowMs, setNowMs] = useState<number>(() => ports.clock.nowMs());
  const [theme, setTheme] = useState<ThemeMode>(() => themeController?.currentTheme() ?? "light");
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [healthSheetOpen, setHealthSheetOpen] = useState(false);

  const normalized = useMemo(() => normalizeRoute(route), [route]);

  useEffect(() => {
    if (normalized.redirected) router.navigate(normalized.viewId, normalized.query);
  }, [normalized, router]);

  useEffect(() => {
    if (!themeController) return;
    themeController.start();
    setTheme(themeController.currentTheme());
    const unsub = themeController.subscribe(setTheme);
    return () => {
      unsub();
      themeController.stop();
    };
  }, [themeController]);

  useEffect(() => {
    const initial = normalizeRoute(router.currentRoute());
    const unsubState = controller.subscribe((next) => {
      setRefreshState(next);
      setNowMs(ports.clock.nowMs());
    });
    const unsubRoute = router.subscribe((nextRoute) => {
      setRoute(nextRoute);
      const norm = normalizeRoute(nextRoute);
      void controller.setActiveSections(VIEW_META[norm.viewId].sectionIds);
    });
    const tickId = ports.timers.setInterval(() => setNowMs(ports.clock.nowMs()), 30_000);
    void controller.start(VIEW_META[initial.viewId].sectionIds);
    return () => {
      ports.timers.clearInterval(tickId);
      unsubRoute();
      unsubState();
      controller.stop();
    };
  }, [controller, ports, router]);

  const handleNavigate = useCallback(
    (nextView: ViewId, nextQuery: Readonly<Record<string, string>> = {}): void => {
      router.navigate(nextView, nextQuery);
    },
    [router],
  );
  const handleQueryChange = useCallback(
    (patch: Readonly<Record<string, string | null>>): void => {
      router.navigate(normalized.viewId, mergeQuery(normalized.query, patch));
    },
    [normalized.query, normalized.viewId, router],
  );
  const handleCycleHorizon = useCallback(
    (delta: -1 | 1): void => {
      handleQueryChange({ horizon: cycleHorizonSlug(normalized.query.horizon, delta) });
    },
    [handleQueryChange, normalized.query.horizon],
  );
  const handleToggleTheme = useCallback((): void => {
    if (themeController) {
      themeController.toggle();
    } else {
      setTheme((prev) => (prev === "dark" ? "light" : "dark"));
    }
  }, [themeController]);
  const handleEscape = useCallback((): void => {
    setShortcutsOpen(false);
    setHealthSheetOpen(false);
  }, []);
  const handleToggleShortcuts = useCallback((): void => {
    setShortcutsOpen((open) => !open);
  }, []);

  useGlobalShortcuts(
    normalized.viewId,
    normalized.query.horizon,
    handleNavigate,
    handleCycleHorizon,
    handleToggleTheme,
    handleToggleShortcuts,
    handleEscape,
  );

  const health = useMemo(
    () => buildSystemHealthSummary(refreshState.manifest, refreshState.sections, nowMs),
    [nowMs, refreshState.manifest, refreshState.sections],
  );
  const timeZone = ports.clock.timeZone();

  return (
    <>
      <Layout
        manifest={refreshState.manifest}
        activeViewId={normalized.viewId}
        health={health}
        phase={refreshState.phase}
        offline={refreshState.offline}
        nowMs={nowMs}
        timeZone={timeZone}
        theme={theme}
        healthSheetOpen={healthSheetOpen}
        onToggleHealthSheet={setHealthSheetOpen}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        onToggleTheme={handleToggleTheme}
        onNavigate={handleNavigate}
        onRefresh={() => void controller.refreshNow()}
      >
        {renderViewBody(
          refreshState,
          normalized.viewId,
          normalized.query,
          health,
          nowMs,
          timeZone,
          registry,
          handleNavigate,
          handleQueryChange,
          () => void controller.refreshNow(),
          (sectionId, dataPath) => void controller.loadCompanionSection(sectionId, dataPath),
          (tracePath) => void controller.loadTraceShard(tracePath),
          (locked) => controller.setInteractionLocked(locked),
        )}
      </Layout>
      <KeyboardShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
    </>
  );
}
