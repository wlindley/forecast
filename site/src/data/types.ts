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

/** Canonical section-slug pattern mirrored from `status_page/codecs.py`. */
export const SECTION_ID_SOURCE = "[a-z0-9][a-z0-9_-]{0,63}";
export const SECTION_ID_RE = new RegExp(`^${SECTION_ID_SOURCE}$`);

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

export interface ToolVersions {
  readonly qualitySchemaVersion: number;
  readonly layersConfigHash: string;
  readonly pythonVersion: string;
  readonly coverageVersion: string | null;
  readonly versionTag: string;
}

export interface FunctionOffender {
  readonly path: string;
  readonly symbol: string;
  readonly line: number;
  readonly sloc: number;
}

export interface PackageExportMetric {
  readonly package: string;
  readonly publicExportCount: number;
  readonly hasExplicitAll: boolean;
}

export interface ConformanceSummary {
  readonly passed: boolean;
  readonly violationCounts: Readonly<Record<string, number>>;
  readonly allowlistSize: number;
  readonly newViolationCount: number;
  readonly staleAllowlistCount: number;
  readonly maxSlocLimit: number;
  readonly totalFunctions: number;
  readonly overLimitFunctionCount: number;
  readonly topOffenders: readonly FunctionOffender[];
  readonly moduleDepth: {
    readonly passThroughCount: number;
    readonly medianDepthRatio: number;
    readonly packageExports: readonly PackageExportMetric[];
  };
  readonly testHygiene: {
    readonly testFileCount: number;
    readonly testMethodCount: number;
    readonly mockUsageCount: number;
    readonly strayFakeCount: number;
    readonly fakeMissingBoundaryCount: number;
    readonly zeroAssertionTestCount: number;
    readonly privateAttrAccessCount: number;
  };
  readonly docs: {
    readonly moduleCount: number;
    readonly documentedCount: number;
    readonly missingUserCount: number;
    readonly missingMaintainerCount: number;
  };
}

export interface DagPackageSummary {
  readonly name: string;
  readonly layerBand: number;
  readonly moduleCount: number;
  readonly allowedDependencies: readonly string[];
}

export interface DagNode {
  readonly module: string;
  readonly path: string;
  readonly package: string;
  readonly layerBand: number;
  readonly isPackage: boolean;
  readonly isEntrypoint: boolean;
}

export interface DagEdge {
  readonly source: string;
  readonly target: string;
  readonly sourcePackage: string;
  readonly targetPackage: string;
  readonly crossPackage: boolean;
  readonly violationKinds: readonly string[];
}

export interface ModuleDagSummary {
  readonly packages: readonly DagPackageSummary[];
  readonly nodes: readonly DagNode[];
  readonly edges: readonly DagEdge[];
}

export interface PackageCoverageSummary {
  readonly package: string;
  readonly branchCoveragePct: number;
  readonly coveredLines: number;
  readonly totalLines: number;
  readonly coveredBranches: number;
  readonly totalBranches: number;
}

export interface DiffCoverageSummary {
  readonly available: boolean;
  readonly reason: string | null;
  readonly commitSha: string | null;
  readonly commitShortSha: string | null;
  readonly commitSubject: string | null;
  readonly isMergeCommit: boolean;
  readonly changedExecutableLines: number;
  readonly coveredChangedLines: number;
  readonly changedBranches: number;
  readonly coveredChangedBranches: number;
  readonly diffBranchCoveragePct: number | null;
}

export interface CoverageSummary {
  readonly available: boolean;
  readonly reason: string | null;
  readonly overallBranchCoveragePct: number | null;
  readonly totalStatements: number;
  readonly coveredStatements: number;
  readonly totalBranches: number;
  readonly coveredBranches: number;
  readonly packages: readonly PackageCoverageSummary[];
  readonly diffCoverage: DiffCoverageSummary;
}

export interface SuiteTiming {
  readonly startDir: string;
  readonly testsRun: number;
  readonly durationSeconds: number;
  readonly passed: boolean;
}

export interface TestSpeedSummary {
  readonly available: boolean;
  readonly reason: string | null;
  readonly totalTests: number;
  readonly totalDurationSeconds: number;
  readonly allPassed: boolean;
  readonly suites: readonly SuiteTiming[];
}

export interface CommitHygieneSummary {
  readonly windowDays: number;
  readonly availableHistoryDays: number;
  readonly isShallow: boolean;
  readonly commitCount: number;
  readonly underLimitCount: number;
  readonly pctUnderLimit: number | null;
  readonly limitLoc: number;
  readonly p90Loc: number | null;
  readonly maxLoc: number | null;
}

export interface HotspotEntry {
  readonly path: string;
  readonly package: string;
  readonly sloc: number;
  readonly revisions: number;
  readonly weightedRevisions: number;
  readonly addedLines: number;
  readonly deletedLines: number;
  readonly relativeChurn: number;
  readonly hotspotRank: number;
  readonly branchCoveragePct: number | null;
  readonly weaklyTested: boolean;
}

export interface HotspotsSummary {
  readonly windowDays: number;
  readonly maxWindowDays: number;
  readonly halfLifeDays: number;
  readonly isShallow: boolean;
  readonly totalFilesAnalyzed: number;
  readonly entries: readonly HotspotEntry[];
}

export interface CodeQualityPayload {
  readonly repository: string;
  readonly evaluatedSha: string;
  readonly toolVersions: ToolVersions;
  readonly conformance: ConformanceSummary;
  readonly moduleDag: ModuleDagSummary;
  readonly coverage: CoverageSummary;
  readonly testSpeed: TestSpeedSummary;
  readonly commitHygiene: CommitHygieneSummary;
  readonly hotspots: HotspotsSummary;
}
