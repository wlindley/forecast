import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ManifestEntry, SectionSnapshot, SiteManifest } from "../data/types";
import { DuplicatePageError, PageRegistry, createDefaultPageRegistry } from "./registry";
import { OverviewPage } from "./OverviewPage";
import { SectionPlaceholderPage } from "./SectionPlaceholderPage";

const HASH = "a".repeat(64);

const OVERVIEW_ENTRY: ManifestEntry = {
  id: "overview",
  category: "overview",
  title: "System Overview",
  status: "ok",
  updatedAt: "2026-12-08T04:00:00Z",
  dataPath: "data/sections/overview.json",
  contentHash: HASH,
  summary: "Build 0123456 (push)",
};

const MODELS_ENTRY: ManifestEntry = {
  id: "models",
  category: "forecasting",
  title: "Model Performance",
  status: "pending",
  updatedAt: "2026-12-08T04:00:00Z",
  dataPath: "data/sections/models.json",
  contentHash: HASH,
  summary: "Awaiting first Model Performance snapshot.",
};

const MANIFEST: SiteManifest = {
  schemaVersion: 1,
  appVersion: "0123456",
  generatedAt: "2026-12-08T04:00:00Z",
  trigger: "push",
  gitSha: "0123456789abcdef0123456789abcdef01234567",
  gitShortSha: "0123456",
  gitCommitTime: "2026-12-08T03:59:00Z",
  sections: [OVERVIEW_ENTRY, MODELS_ENTRY],
};

const OVERVIEW_SNAPSHOT: SectionSnapshot = {
  schemaVersion: 1,
  sectionId: "overview",
  category: "overview",
  title: "System Overview",
  generatedAt: "2026-12-08T04:00:00Z",
  status: "ok",
  freshnessMaxAgeSeconds: 129600,
  summary: "Build 0123456 (push)",
  payload: {
    repository: "wlindley/forecast",
    trigger: "push",
    appVersion: "0123456",
    git: {
      gitSha: MANIFEST.gitSha,
      gitShortSha: MANIFEST.gitShortSha,
      gitCommitTime: MANIFEST.gitCommitTime,
    },
    sections: [
      {
        id: "overview", category: "overview", title: "System Overview",
        description: "Build metadata.", mode: "in_ci", freshnessMaxAgeSeconds: 129600,
      },
      {
        id: "models", category: "forecasting", title: "Model Performance",
        description: "Top-N leaderboard.", mode: "external", freshnessMaxAgeSeconds: 129600,
      },
    ],
  },
  history: [
    {
      pointId: "2026-12-08T04:00:00Z-0123456-push",
      timestamp: "2026-12-08T04:00:00Z",
      metrics: { gitShortSha: "0123456", trigger: "push", appVersion: "0123456" },
    },
  ],
};

describe("PageRegistry and pages", () => {
  it("resolves overview to OverviewPage, unknown IDs to placeholder, and rejects duplicates", () => {
    const registry = createDefaultPageRegistry();
    expect(registry.resolve("overview")).toBe(OverviewPage);
    expect(registry.resolve("models")).toBe(SectionPlaceholderPage);
    expect(registry.registeredIds()).toEqual(["overview"]);

    const custom = new PageRegistry([{ sectionId: "overview", Component: OverviewPage }]);
    expect(() => custom.register({ sectionId: "overview", Component: OverviewPage })).toThrow(DuplicatePageError);
  });

  it("renders OverviewPage with build metadata, section health table, and build history", () => {
    const html = renderToStaticMarkup(
      <OverviewPage manifest={MANIFEST} entry={OVERVIEW_ENTRY} snapshot={OVERVIEW_SNAPSHOT} onNavigate={() => {}} />,
    );
    expect(html).toContain("wlindley/forecast");
    expect(html).toContain("0123456");
    expect(html).toContain("Model Performance");
    expect(html).toContain("Pending");
    expect(html).toContain("Recent Build History");
  });

  it("renders SectionPlaceholderPage for pending and live external snapshots", () => {
    const pendingHtml = renderToStaticMarkup(
      <SectionPlaceholderPage manifest={MANIFEST} entry={MODELS_ENTRY} snapshot={null} onNavigate={() => {}} />,
    );
    expect(pendingHtml).toContain("Model Performance");
    expect(pendingHtml).toContain("Awaiting first Model Performance snapshot.");

    const liveSnap: SectionSnapshot = {
      ...OVERVIEW_SNAPSHOT,
      sectionId: "models",
      category: "forecasting",
      title: "Model Performance",
      payload: { activeCount: 5 },
      history: [],
    };
    const liveHtml = renderToStaticMarkup(
      <SectionPlaceholderPage
        manifest={MANIFEST}
        entry={{ ...MODELS_ENTRY, status: "ok" }}
        snapshot={liveSnap}
        onNavigate={() => {}}
      />,
    );
    expect(liveHtml).toContain("activeCount");
  });
});
