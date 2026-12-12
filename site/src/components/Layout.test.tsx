import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeManifest, makeManifestEntry } from "../testing/fixtures";
import { Layout, formatRelativeAge } from "./Layout";

const NOW_MS = Date.parse("2026-12-08T04:15:00Z");
const MANIFEST = makeManifest({
  sections: [
    makeManifestEntry({ summary: "Build 0123456" }),
    makeManifestEntry({
      id: "code_quality", category: "quality", title: "Code Quality",
      status: "pending", summary: "Awaiting snapshot",
    }),
  ],
});

describe("Layout and formatRelativeAge", () => {
  it("formats relative age across seconds, minutes, hours, and days", () => {
    expect(formatRelativeAge("2026-12-08T04:14:35Z", NOW_MS)).toBe("just now");
    expect(formatRelativeAge("2026-12-08T04:00:00Z", NOW_MS)).toBe("15m ago");
    expect(formatRelativeAge("2026-12-08T01:15:00Z", NOW_MS)).toBe("3h ago");
    expect(formatRelativeAge("2026-12-06T04:15:00Z", NOW_MS)).toBe("2d ago");
  });

  it("renders grouped nav, freshness status badges with local-time tooltip, and children", () => {
    const readyHtml = renderToStaticMarkup(
      <Layout
        manifest={MANIFEST}
        activeSectionId="overview"
        phase="ready"
        offline={false}
        nowMs={NOW_MS}
        timeZone="America/New_York"
        onNavigate={() => {}}
        onRefresh={() => {}}
      >
        <p>Main Body</p>
      </Layout>,
    );
    expect(readyHtml).toContain("Updated 15m ago");
    expect(readyHtml).toContain('title="2026-12-07 23:00 EST"');
    expect(readyHtml).toContain("System Overview");
    expect(readyHtml).toContain("Code Quality");
    expect(readyHtml).toContain("Main Body");

    const pacificHtml = renderToStaticMarkup(
      <Layout
        manifest={MANIFEST}
        activeSectionId="overview"
        phase="ready"
        offline={false}
        nowMs={NOW_MS}
        timeZone="America/Los_Angeles"
        onNavigate={() => {}}
        onRefresh={() => {}}
      >
        <p>Pacific Body</p>
      </Layout>,
    );
    expect(pacificHtml).toContain('title="2026-12-07 20:00 PST"');

    const offlineHtml = renderToStaticMarkup(
      <Layout
        manifest={MANIFEST}
        activeSectionId="overview"
        phase="ready"
        offline={true}
        nowMs={NOW_MS}
        onNavigate={() => {}}
        onRefresh={() => {}}
      >
        <p>Cached Body</p>
      </Layout>,
    );
    expect(offlineHtml).toContain("Offline — retrying");
    expect(offlineHtml).toContain("Cached Body");

    const reloadingHtml = renderToStaticMarkup(
      <Layout
        manifest={MANIFEST}
        activeSectionId="overview"
        phase="reloading"
        offline={false}
        nowMs={NOW_MS}
        onNavigate={() => {}}
        onRefresh={() => {}}
      >
        <p>Updating</p>
      </Layout>,
    );
    expect(reloadingHtml).toContain("Updating app");
  });
});
