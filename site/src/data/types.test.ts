import { describe, expect, it } from "vitest";
import { SchemaValidationError } from "./types";
import {
  parseManifest,
  parseOverviewPayload,
  parseSectionSnapshot,
} from "./validators";

const VALID_HASH = "a".repeat(64);

function makeRawManifest(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    schemaVersion: 1,
    appVersion: "abc1234",
    generatedAt: "2026-12-08T04:00:00Z",
    trigger: "push",
    gitSha: "0123456789abcdef0123456789abcdef01234567",
    gitShortSha: "0123456",
    gitCommitTime: "2026-12-08T03:59:00Z",
    sections: [
      {
        id: "overview",
        category: "overview",
        title: "System Overview",
        status: "ok",
        updatedAt: "2026-12-08T04:00:00Z",
        dataPath: "data/sections/overview.json",
        contentHash: VALID_HASH,
        summary: "Build 0123456 (push)",
      },
    ],
    ...overrides,
  };
}

function makeRawSnapshot(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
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
      appVersion: "abc1234",
      git: {
        gitSha: "0123456789abcdef0123456789abcdef01234567",
        gitShortSha: "0123456",
        gitCommitTime: "2026-12-08T03:59:00Z",
      },
      sections: [
        {
          id: "overview",
          category: "overview",
          title: "System Overview",
          description: "Build metadata.",
          mode: "in_ci",
          freshnessMaxAgeSeconds: 129600,
        },
      ],
    },
    history: [
      {
        pointId: "2026-12-08T04:00:00Z-0123456-push",
        timestamp: "2026-12-08T04:00:00Z",
        metrics: { gitShortSha: "0123456", trigger: "push", appVersion: "abc1234" },
      },
    ],
    ...overrides,
  };
}

describe("parseManifest", () => {
  it("parses a valid SiteManifest matching status_page output", () => {
    const manifest = parseManifest(makeRawManifest());
    expect(manifest.schemaVersion).toBe(1);
    expect(manifest.sections).toHaveLength(1);
    expect(manifest.sections[0]?.dataPath).toBe("data/sections/overview.json");
  });

  it("rejects malformed fields, bad dataPath, invalid hash, and duplicate section IDs", () => {
    expect(() => parseManifest(null)).toThrow(SchemaValidationError);
    expect(() => parseManifest(makeRawManifest({ schemaVersion: 0 }))).toThrow(SchemaValidationError);
    expect(() => parseManifest(makeRawManifest({ generatedAt: "not-a-date" }))).toThrow(SchemaValidationError);
    const badEntry = { ...(makeRawManifest().sections as Record<string, unknown>[])[0], dataPath: "../escape.json" };
    expect(() => parseManifest(makeRawManifest({ sections: [badEntry] }))).toThrow(SchemaValidationError);
    const badHash = { ...(makeRawManifest().sections as Record<string, unknown>[])[0], contentHash: "short" };
    expect(() => parseManifest(makeRawManifest({ sections: [badHash] }))).toThrow(SchemaValidationError);
    const validEntry = (makeRawManifest().sections as Record<string, unknown>[])[0];
    expect(() => parseManifest(makeRawManifest({ sections: [validEntry, validEntry] }))).toThrow(SchemaValidationError);
  });
});

describe("parseSectionSnapshot and parseOverviewPayload", () => {
  it("parses valid snapshot and overview payload", () => {
    const snap = parseSectionSnapshot(makeRawSnapshot());
    expect(snap.sectionId).toBe("overview");
    expect(snap.history).toHaveLength(1);
    const overview = parseOverviewPayload(snap.payload);
    expect(overview.repository).toBe("wlindley/forecast");
    expect(overview.sections[0]?.mode).toBe("in_ci");
  });

  it("rejects invalid status, non-object payload, bad freshness, and invalid overview descriptors", () => {
    expect(() => parseSectionSnapshot(makeRawSnapshot({ status: "bogus" }))).toThrow(SchemaValidationError);
    expect(() => parseSectionSnapshot(makeRawSnapshot({ payload: ["not-object"] }))).toThrow(SchemaValidationError);
    expect(() => parseSectionSnapshot(makeRawSnapshot({ freshnessMaxAgeSeconds: -5 }))).toThrow(SchemaValidationError);
    expect(() => parseOverviewPayload({ repository: "wlindley/forecast" })).toThrow(SchemaValidationError);
  });
});
