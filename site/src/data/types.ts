/**
 * Immutable TypeScript data contracts mirroring `status_page/models.py`.
 *
 * User docs:
 *   Import `SiteManifest`, `ManifestEntry`, `SectionSnapshot`, `HistoryPoint`,
 *   and `OverviewPayload` for typed access to published status-page JSON.
 *
 * Maintainer docs:
 *   Leaf module (zero internal imports). Keep field names and enum sets
 *   synchronized with `status_page/models.py` and `status_page/collectors/overview.py`.
 */

export const SECTION_STATUSES = ["ok", "stale", "pending", "error"] as const;
export type SectionStatus = (typeof SECTION_STATUSES)[number];

export const SECTION_CATEGORIES = ["overview", "forecasting", "pipeline", "quality", "ops"] as const;
export type SectionCategory = (typeof SECTION_CATEGORIES)[number];

export const CATEGORY_LABELS: Readonly<Record<SectionCategory, string>> = {
  overview: "Overview",
  forecasting: "Forecasting",
  pipeline: "Data Pipeline",
  quality: "Code Quality",
  ops: "Ops & Harness",
};

export class SchemaValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SchemaValidationError";
  }
}

export interface HistoryPoint {
  readonly pointId: string;
  readonly timestamp: string;
  readonly metrics: Readonly<Record<string, unknown>>;
}

export interface ManifestEntry {
  readonly id: string;
  readonly category: SectionCategory;
  readonly title: string;
  readonly status: SectionStatus;
  readonly updatedAt: string;
  readonly dataPath: string;
  readonly contentHash: string;
  readonly summary: string;
}

export interface SiteManifest {
  readonly schemaVersion: number;
  readonly appVersion: string;
  readonly generatedAt: string;
  readonly trigger: string;
  readonly gitSha: string;
  readonly gitShortSha: string;
  readonly gitCommitTime: string;
  readonly sections: readonly ManifestEntry[];
}

export interface SectionSnapshot {
  readonly schemaVersion: number;
  readonly sectionId: string;
  readonly category: SectionCategory;
  readonly title: string;
  readonly generatedAt: string;
  readonly status: SectionStatus;
  readonly freshnessMaxAgeSeconds: number | null;
  readonly summary: string;
  readonly payload: Readonly<Record<string, unknown>>;
  readonly history: readonly HistoryPoint[];
}

export interface OverviewSectionDescriptor {
  readonly id: string;
  readonly category: SectionCategory;
  readonly title: string;
  readonly description: string;
  readonly mode: "in_ci" | "external";
  readonly freshnessMaxAgeSeconds: number | null;
}

export interface OverviewPayload {
  readonly repository: string;
  readonly trigger: string;
  readonly appVersion: string;
  readonly git: {
    readonly gitSha: string;
    readonly gitShortSha: string;
    readonly gitCommitTime: string;
  };
  readonly sections: readonly OverviewSectionDescriptor[];
}
