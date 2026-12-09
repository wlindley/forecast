/**
 * Shared typed fixture builders for `SiteManifest`, `ManifestEntry`,
 * `SectionSnapshot`, and `OverviewPayload` in Vitest tests.
 *
 * Maintainer docs:
 *   Depends only on `../data/types`. Keeps test data single-sourced across
 *   validator, client, controller, layout, and page tests.
 */
import type {
  ManifestEntry,
  OverviewPayload,
  OverviewSectionDescriptor,
  SectionSnapshot,
  SiteManifest,
} from "../data/types";

export const DEFAULT_TEST_HASH = "a".repeat(64);
export const DEFAULT_GIT_SHA = "0123456789abcdef0123456789abcdef01234567";
export const DEFAULT_GIT_SHORT_SHA = "0123456";
export const DEFAULT_GENERATED_AT = "2026-12-08T04:00:00Z";
export const DEFAULT_COMMIT_TIME = "2026-12-08T03:59:00Z";

export function makeManifestEntry(overrides: Partial<ManifestEntry> = {}): ManifestEntry {
  const id = overrides.id ?? "overview";
  return {
    id,
    category: "overview",
    title: "System Overview",
    status: "ok",
    updatedAt: DEFAULT_GENERATED_AT,
    dataPath: `data/sections/${id}.json`,
    contentHash: DEFAULT_TEST_HASH,
    summary: `Build ${DEFAULT_GIT_SHORT_SHA} (push)`,
    ...overrides,
  };
}

export function makeManifest(overrides: Partial<SiteManifest> = {}): SiteManifest {
  return {
    schemaVersion: 1,
    appVersion: "abc1234",
    generatedAt: DEFAULT_GENERATED_AT,
    trigger: "push",
    gitSha: DEFAULT_GIT_SHA,
    gitShortSha: DEFAULT_GIT_SHORT_SHA,
    gitCommitTime: DEFAULT_COMMIT_TIME,
    sections: [makeManifestEntry()],
    ...overrides,
  };
}

export function makeOverviewPayload(
  sections: readonly OverviewSectionDescriptor[] = [
    {
      id: "overview",
      category: "overview",
      title: "System Overview",
      description: "Build metadata.",
      mode: "in_ci",
      freshnessMaxAgeSeconds: 129600,
    },
  ],
  overrides: Partial<OverviewPayload> = {},
): OverviewPayload {
  return {
    repository: "wlindley/forecast",
    trigger: "push",
    appVersion: "abc1234",
    git: {
      gitSha: DEFAULT_GIT_SHA,
      gitShortSha: DEFAULT_GIT_SHORT_SHA,
      gitCommitTime: DEFAULT_COMMIT_TIME,
    },
    sections,
    ...overrides,
  };
}

export function makeSectionSnapshot(overrides: Partial<SectionSnapshot> = {}): SectionSnapshot {
  return {
    schemaVersion: 1,
    sectionId: "overview",
    category: "overview",
    title: "System Overview",
    generatedAt: DEFAULT_GENERATED_AT,
    status: "ok",
    freshnessMaxAgeSeconds: 129600,
    summary: `Build ${DEFAULT_GIT_SHORT_SHA} (push)`,
    payload: { ok: true },
    history: [],
    ...overrides,
  };
}
