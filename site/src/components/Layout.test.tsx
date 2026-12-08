import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { SiteManifest } from "../data/types";
import { Layout, formatRelativeAge } from "./Layout";

const HASH = "c".repeat(64);
const NOW_MS = Date.parse("2026-12-08T04:15:00Z");

const MANIFEST: SiteManifest = {
  schemaVersion: 1,
  appVersion: "abc1234",
  generatedAt: "2026-12-08T04:00:00Z",
  trigger: "push",
  gitSha: "0123456789abcdef0123456789abcdef01234567",
  gitShortSha: "0123456",
  gitCommitTime: "2026-12-08T03:59:00Z",
  sections: [
    {
      id: "overview", category: "overview", title: "System Overview", status: "ok",
      updatedAt: "2026-12-08T04:00:00Z", dataPath: "data/sections/overview.json",
      contentHash: HASH, summary: "Build 0123456",
    },
    {
      id: "code_quality", category: "quality", title: "Code Quality", status: "pending",
      updatedAt: "2026-12-08T04:00:00Z", dataPath: "data/sections/code_quality.json",
      contentHash: HASH, summary: "Awaiting snapshot",
    },
  ],
};

describe("Layout and formatRelativeAge", () => {
  it("formats relative age across seconds, minutes, hours, and days", () => {
    expect(formatRelativeAge("2026-12-08T04:14:35Z", NOW_MS)).toBe("just now");
    expect(formatRelativeAge("2026-12-08T04:00:00Z", NOW_MS)).toBe("15m ago");
    expect(formatRelativeAge("2026-12-08T01:15:00Z", NOW_MS)).toBe("3h ago");
    expect(formatRelativeAge("2026-12-06T04:15:00Z", NOW_MS)).toBe("2d ago");
  });

  it("renders grouped nav, freshness status badges, and children", () => {
    const readyHtml = renderToStaticMarkup(
      <Layout
        manifest={MANIFEST}
        activeSectionId="overview"
        phase="ready"
        offline={false}
        nowMs={NOW_MS}
        onNavigate={() => {}}
        onRefresh={() => {}}
      >
        <p>Main Body</p>
      </Layout>,
    );
    expect(readyHtml).toContain("Updated 15m ago");
    expect(readyHtml).toContain("System Overview");
    expect(readyHtml).toContain("Code Quality");
    expect(readyHtml).toContain("Main Body");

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
