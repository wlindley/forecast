import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { App, cycleHorizonSlug, isEditableTarget } from "../App";
import { DataClient } from "../data/client";
import { DataPage } from "../pages/DataPage";
import { ForecastPage } from "../pages/ForecastPage";
import { OpsPage } from "../pages/OpsPage";
import { QualityPage } from "../pages/QualityPage";
import { DuplicatePageError, ViewRegistry, createDefaultViewRegistry } from "../pages/registry";
import { RefreshController } from "../state/refreshController";
import { HashRouter } from "../state/router";
import { ThemeController } from "../state/theme";
import { buildSystemHealthSummary } from "../state/triage";
import { FakeBrowserEnv } from "../testing/fakes";
import { makeManifest, makeSectionSnapshot } from "../testing/fixtures";
import { FullscreenModal, attachFullscreenModalKeys, type KeyEventTarget } from "./FullscreenModal";
import { InspectorShell } from "./InspectorShell";
import { KeyboardShortcutsModal } from "./KeyboardShortcutsModal";
import { ScrubPlotSurface, computeScrubIndex } from "./ScrubPlotSurface";

function makeFakeKeyTarget(): {
  readonly target: KeyEventTarget;
  readonly dispatch: (key: string) => { readonly prevented: boolean; readonly stopped: boolean };
  readonly listenerCount: () => number;
} {
  const listeners = new Set<(event: KeyboardEvent) => void>();
  const target: KeyEventTarget = {
    addEventListener: (_type, listener) => { listeners.add(listener); },
    removeEventListener: (_type, listener) => { listeners.delete(listener); },
  };
  const dispatch = (key: string): { readonly prevented: boolean; readonly stopped: boolean } => {
    let prevented = false;
    let stopped = false;
    const ev = {
      key,
      preventDefault: () => { prevented = true; },
      stopPropagation: () => { stopped = true; },
    } as unknown as KeyboardEvent;
    for (const fn of listeners) fn(ev);
    return { prevented, stopped };
  };
  return { target, dispatch, listenerCount: () => listeners.size };
}

describe("Frozen shared shell primitives", () => {
  it("renders InspectorShell desktop aside and toggles mobile bottom sheet cleanly", () => {
    const closedHtml = renderToStaticMarkup(
      <InspectorShell title="Model Dossier" badge={<span className="pill">v2</span>} mobileOpen={false} onCloseMobile={() => {}}>
        <p>Dossier body</p>
      </InspectorShell>,
    );
    expect(closedHtml).toContain("split-inspector");
    expect(closedHtml).toContain("Model Dossier");
    expect(closedHtml).toContain("Dossier body");
    expect(closedHtml).not.toContain('data-inspector-backdrop="1"');

    const openHtml = renderToStaticMarkup(
      <InspectorShell title="Model Dossier" mobileOpen={true} onCloseMobile={() => {}}>
        <p>Dossier body</p>
      </InspectorShell>,
    );
    expect(openHtml).toContain('data-inspector-backdrop="1"');
    expect(openHtml).toContain('role="dialog"');
  });

  it("renders FullscreenModal and KeyboardShortcutsModal only when open", () => {
    expect(
      renderToStaticMarkup(
        <FullscreenModal open={false} title="Chart" onClose={() => {}}><p>Hidden</p></FullscreenModal>,
      ),
    ).toBe("");

    const fsHtml = renderToStaticMarkup(
      <FullscreenModal open={true} title="Blended Headroom" subtitle="30d · 1h" onClose={() => {}}>
        <p>Expanded SVG</p>
      </FullscreenModal>,
    );
    expect(fsHtml).toContain('data-fullscreen-modal="1"');
    expect(fsHtml).toContain('tabindex="-1"');
    expect(fsHtml).toContain('class="pill pill--muted desktop-only">Fullscreen</span>');
    expect(fsHtml).toContain('<span class="desktop-only">(Esc)</span>');
    expect(fsHtml).toContain("Blended Headroom");
    expect(fsHtml).toContain("30d · 1h");
    expect(fsHtml).toContain("Expanded SVG");

    expect(renderToStaticMarkup(<KeyboardShortcutsModal open={false} onClose={() => {}} />)).toBe("");
    const kbHtml = renderToStaticMarkup(<KeyboardShortcutsModal open={true} onClose={() => {}} />);
    expect(kbHtml).toContain('data-shortcuts-modal="1"');
    expect(kbHtml).toContain("Switch to Forecast view");
    expect(kbHtml).toContain("Toggle Light / Dark theme");
  });

  it("focuses FullscreenModal on open and closes immediately on window Escape without clicking inside", () => {
    const fakeWin = makeFakeKeyTarget();
    let focused = 0;
    let closed = 0;
    const dispose = attachFullscreenModalKeys(
      fakeWin.target,
      { focus: () => { focused += 1; } },
      () => { closed += 1; },
    );

    expect(focused).toBe(1);
    expect(fakeWin.listenerCount()).toBe(1);
    expect(fakeWin.dispatch("Enter")).toEqual({ prevented: false, stopped: false });
    expect(closed).toBe(0);

    expect(fakeWin.dispatch("Escape")).toEqual({ prevented: true, stopped: true });
    expect(closed).toBe(1);

    dispose();
    expect(fakeWin.listenerCount()).toBe(0);
    fakeWin.dispatch("Escape");
    expect(closed).toBe(1);
  });

  it("maps pointer coordinates to clamped scrub indices and renders ScrubPlotSurface slider", () => {
    expect(computeScrubIndex(50, 0, 500, 50, 50, 500, 11)).toBe(0);
    expect(computeScrubIndex(250, 0, 500, 50, 50, 500, 11)).toBe(5);
    expect(computeScrubIndex(450, 0, 500, 50, 50, 500, 11)).toBe(10);
    expect(computeScrubIndex(-20, 0, 500, 50, 50, 500, 11)).toBe(0);
    expect(computeScrubIndex(999, 0, 500, 50, 50, 500, 11)).toBe(10);
    expect(computeScrubIndex(100, 0, 500, 50, 50, 500, 1)).toBe(0);

    const html = renderToStaticMarkup(
      <ScrubPlotSurface
        pointCount={48}
        padLeft={40}
        padRight={12}
        viewBoxWidth={640}
        activeIndex={12}
        onScrubIndex={() => {}}
        ariaLabel="Headroom scrub"
      >
        <svg viewBox="0 0 640 200" />
      </ScrubPlotSurface>,
    );
    expect(html).toContain('class="plot-area"');
    expect(html).toContain('role="slider"');
    expect(html).toContain('aria-valuenow="12"');
    expect(html).toContain('aria-valuemax="47"');
  });

  it("registers all 4 canonical views, renders view stubs, and supports keyboard helpers", () => {
    const registry = createDefaultViewRegistry();
    expect(registry.registeredIds()).toEqual(["forecast", "data", "quality", "ops"]);
    expect(registry.resolve("forecast")).toBe(ForecastPage);
    expect(registry.resolve("data")).toBe(DataPage);
    expect(registry.resolve("quality")).toBe(QualityPage);
    expect(registry.resolve("ops")).toBe(OpsPage);

    const dup = new ViewRegistry([{ viewId: "forecast", Component: ForecastPage }]);
    expect(() => dup.register({ viewId: "forecast", Component: ForecastPage })).toThrow(DuplicatePageError);

    expect(isEditableTarget({ tagName: "INPUT" } as unknown as EventTarget)).toBe(true);
    expect(isEditableTarget({ tagName: "SELECT" } as unknown as EventTarget)).toBe(true);
    expect(isEditableTarget({ tagName: "TEXTAREA" } as unknown as EventTarget)).toBe(true);
    expect(isEditableTarget({ tagName: "DIV", isContentEditable: true } as unknown as EventTarget)).toBe(true);
    expect(isEditableTarget({ tagName: "BUTTON" } as unknown as EventTarget)).toBe(false);
    expect(isEditableTarget(null)).toBe(false);

    expect(cycleHorizonSlug("1h", 1)).toBe("1w");
    expect(cycleHorizonSlug("1w", 1)).toBe("1m");
    expect(cycleHorizonSlug("1m", 1)).toBe("1h");
    expect(cycleHorizonSlug("1h", -1)).toBe("1m");

    const manifest = makeManifest();
    const health = buildSystemHealthSummary(manifest, {}, Date.parse("2026-12-08T04:15:00Z"));
    const props = {
      manifest,
      sections: { active_model: makeSectionSnapshot({ sectionId: "active_model", summary: "ok" }) },
      traces: {},
      health,
      query: {},
      nowMs: Date.parse("2026-12-08T04:15:00Z"),
      onNavigate: () => {},
      onQueryChange: () => {},
      onLoadCompanion: () => {},
      onLoadTrace: () => {},
    };
    expect(renderToStaticMarkup(<ForecastPage {...props} />)).toContain('data-view-page="forecast"');
    expect(renderToStaticMarkup(<DataPage {...props} />)).toContain('data-view-page="data"');
    expect(renderToStaticMarkup(<QualityPage {...props} />)).toContain('data-view-page="quality"');
    expect(renderToStaticMarkup(<OpsPage {...props} />)).toContain('data-view-page="ops"');

    const env = new FakeBrowserEnv();
    const router = new HashRouter(env.ports.locationHash);
    const controller = new RefreshController(new DataClient(env.ports.fetch), env.ports);
    const themeController = new ThemeController(env.themePort);
    const appHtml = renderToStaticMarkup(
      <App
        router={router}
        controller={controller}
        registry={registry}
        ports={env.ports}
        themeController={themeController}
      />,
    );
    expect(appHtml).toContain("wlindley/forecast");
    expect(appHtml).toContain("Loading status data");
  });
});
