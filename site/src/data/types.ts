export const SECTION_STATUSES = ["ok", "stale", "pending", "error"] as const;
export type SectionStatus = (typeof SECTION_STATUSES)[number];

export const SECTION_ID_SOURCE = "[a-z0-9][a-z0-9_-]{0,63}";
export const SECTION_ID_RE = new RegExp(`^${SECTION_ID_SOURCE}$`);

export const SECTION_CATEGORIES = ["overview", "forecasting", "data", "pipeline", "quality", "ops"] as const;
export type SectionCategory = (typeof SECTION_CATEGORIES)[number];

export const CATEGORY_LABELS: Readonly<Record<SectionCategory, string>> = {
  overview: "Overview",
  forecasting: "Forecasting",
  data: "Data Explorer",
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
  readonly mutationScorePct?: number | null;
  readonly survivedCount?: number | null;
  readonly mutationEvaluatedAt?: string | null;
}

export interface HotspotsSummary {
  readonly windowDays: number;
  readonly maxWindowDays: number;
  readonly halfLifeDays: number;
  readonly isShallow: boolean;
  readonly totalFilesAnalyzed: number;
  readonly entries: readonly HotspotEntry[];
}

export const MUTATION_STATUSES = ["ok", "stale", "pending", "unavailable"] as const;
export type MutationStatus = (typeof MUTATION_STATUSES)[number];

export interface SurvivingMutantSummary {
  readonly line: number;
  readonly operator: string;
  readonly summary: string;
}

export interface MutationModuleSummary {
  readonly path: string;
  readonly package: string;
  readonly evaluatedSha: string;
  readonly evaluatedAt: string;
  readonly killed: number;
  readonly survived: number;
  readonly timeout: number;
  readonly total: number;
  readonly mutationScorePct: number | null;
  readonly survivors: readonly SurvivingMutantSummary[];
}

export interface MutationSummary {
  readonly available: boolean;
  readonly status: MutationStatus;
  readonly reason: string | null;
  readonly asOf: string | null;
  readonly snapshotGeneratedAt: string | null;
  readonly toolName: string | null;
  readonly toolVersion: string | null;
  readonly eligibleModuleCount: number;
  readonly measuredModuleCount: number;
  readonly coveragePct: number | null;
  readonly modulesEvaluatedNow: number;
  readonly elapsedSeconds: number | null;
  readonly timeBudgetReached: boolean;
  readonly totalKilled: number;
  readonly totalSurvived: number;
  readonly totalTimeout: number;
  readonly totalMutants: number;
  readonly overallMutationScorePct: number | null;
  readonly modules: readonly MutationModuleSummary[];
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
  readonly mutation?: MutationSummary;
}

export type CodeReviewDimensionId =
  | "d1_module_depth"
  | "d2_cohesion_stamina"
  | "d3_test_discipline"
  | "d4_interface_ergonomics";

export interface CodeReviewFinding {
  readonly path: string;
  readonly startLine: number;
  readonly endLine: number;
  readonly quote: string;
  readonly claim: string;
  readonly polarity: "strength" | "concern";
}

export interface CodeReviewDimensionScore {
  readonly level: number | null;
  readonly anchorLabel: string;
  readonly findings: readonly CodeReviewFinding[];
}

export interface CodeReviewProxies {
  readonly d1: {
    readonly depthRatio: number;
    readonly publicSymbolCount: number;
    readonly passThroughCount: number;
    readonly boundaryViolationCount: number;
  };
  readonly d2: {
    readonly sloc: number;
    readonly hotspotRank: number;
    readonly weightedRevisions: number;
    readonly relativeChurn: number;
    readonly overLimitFunctionCount: number;
  };
  readonly d3: {
    readonly testPath: string | null;
    readonly testMethodCount: number;
    readonly branchCoveragePct: number | null;
    readonly testHygieneViolationCount: number;
    readonly zeroAssertionTestCount: number;
    readonly privateAttrAccessCount: number;
  };
  readonly d4: {
    readonly publicSignatureWeight: number;
    readonly frozenDataclassCount: number;
    readonly enumCount: number;
    readonly typedPublicRatio: number;
    readonly hasExplicitAll: boolean;
  };
}

export interface CodeReviewModule {
  readonly path: string;
  readonly package: string;
  readonly evaluatedSha: string;
  readonly evaluatedAt: string;
  readonly modelId: string;
  readonly rubricVersion: string;
  readonly hotspotRank: number;
  readonly sloc: number;
  readonly scores: Readonly<Record<CodeReviewDimensionId, CodeReviewDimensionScore>>;
  readonly proxies: CodeReviewProxies;
}

export interface CodeReviewDimensionSummary {
  readonly id: CodeReviewDimensionId;
  readonly shortLabel: string;
  readonly title: string;
  readonly authority: string;
  readonly anchorLabels: Readonly<Record<string, string>>;
  readonly anchorDescriptions: Readonly<Record<string, string>>;
  readonly distribution: Readonly<Record<string, number>>;
  readonly distributionDelta30d: Readonly<Record<string, number>> | null;
  readonly medianLevel: number | null;
  readonly medianLabel: string;
  readonly medianDelta30d: number | null;
}

export interface CodeReviewJudgeHealth {
  readonly activeModelId: string;
  readonly rubricVersion: string;
  readonly rubricHash: string;
  readonly citationGroundingPct: number | null;
  readonly groundedCitations: number;
  readonly totalCitations: number;
  readonly flipRate30dPct: number | null;
  readonly auditComparisons30d: number;
  readonly cacheHitRatePct: number | null;
  readonly cacheHits: number;
  readonly cacheMisses: number;
  readonly claudeWeeklyUsedPct: number | null;
  readonly claudeFiveHourUsedPct: number | null;
  readonly maxClaudeQuotaPct: number;
  readonly quotaCapped: boolean;
  readonly quotaUnavailable?: boolean;
  readonly monthlySpendUsd: number;
  readonly monthlyBudgetUsd?: number;
  readonly budgetCapped?: boolean;
  readonly attemptedNow?: number;
  readonly failedNow?: number;
  readonly lastEvaluatedAt?: string | null;
}

export interface CodeReviewPayload {
  readonly repository: string;
  readonly evaluatedSha: string;
  readonly rubricVersion: string;
  readonly rubricHash: string;
  readonly activeModelId: string;
  readonly versionTag: string;
  readonly coverage: {
    readonly eligibleModuleCount: number;
    readonly evaluatedModuleCount: number;
    readonly pendingModuleCount: number;
  };
  readonly dimensions: readonly CodeReviewDimensionSummary[];
  readonly modules: readonly CodeReviewModule[];
  readonly judgeHealth: CodeReviewJudgeHealth;
}

export const ACTIVE_MODEL_WINDOW_KEYS = ["1h", "24h", "30d"] as const;
export type ActiveModelWindowKey = (typeof ACTIVE_MODEL_WINDOW_KEYS)[number];

export interface ActiveModelObjective {
  readonly name: string;
  readonly quantile: number;
  readonly shortfallWeight: number;
  readonly excessWeight: number;
  readonly ratioLabel: string;
  readonly unit: string;
  readonly lowerIsBetter: boolean;
}

export interface ActiveForecasterTimelineEntry {
  readonly forecasterId: string;
  readonly modelName: string;
  readonly modelVersion: string;
  readonly effectiveFromUtc: number;
  readonly effectiveFromPacific: string;
  readonly recordedAtUtc: number;
  readonly artifactId: string | null;
  readonly reason: string;
}

export interface ActiveModelWindowSummary {
  readonly windowKey: ActiveModelWindowKey;
  readonly windowSeconds: number;
  readonly startUtc: number;
  readonly endUtc: number;
  readonly totalSlots: number;
  readonly scoredSlots: number;
  readonly evaluatedSlots: number;
  readonly abstainedSlots: number;
  readonly missingActualSlots: number;
  readonly coveredSlots: number;
  readonly exceedanceCount: number;
  readonly coveragePct: number | null;
  readonly abstentionRatePct: number | null;
  readonly meanPinballKw: number | null;
  readonly normalizedPinballPct: number | null;
  readonly meanExcessKw: number | null;
  readonly meanExcessPct: number | null;
  readonly maxShortfallKw: number | null;
  readonly meanActualKw: number | null;
}

export interface ActiveModelDetailPoint {
  readonly tsUtc: number;
  readonly actualKw: number | null;
  readonly forecastKw: number | null;
  readonly forecasterId: string | null;
  readonly isExceedance: boolean;
}

export interface ActiveModelHourlyBucket {
  readonly bucketStartUtc: number;
  readonly actualMinKw: number | null;
  readonly actualMeanKw: number | null;
  readonly actualMaxKw: number | null;
  readonly forecastAtMaxActualKw: number | null;
  readonly forecastMeanKw: number | null;
  readonly forecasterId: string | null;
  readonly exceedanceCount: number;
  readonly abstainedCount: number;
  readonly slotCount: number;
  readonly evaluatedSlots?: number;
  readonly shortfallSumKw?: number;
  readonly excessSumKw?: number;
  readonly maxShortfallKw?: number | null;
  readonly pinballSumKw?: number;
}

export interface ActiveModelExceedance {
  readonly tsUtc: number;
  readonly actualKw: number;
  readonly forecastKw: number;
  readonly shortfallKw: number;
  readonly forecasterId: string | null;
}

export interface ActiveModelForwardPoint {
  readonly tsUtc: number;
  readonly forecastKw: number;
  readonly forecasterId: string | null;
  readonly originUtc: number;
}

export interface ActiveModelForwardBucket {
  readonly bucketStartUtc: number;
  readonly forecastMinKw: number;
  readonly forecastMeanKw: number;
  readonly forecastMaxKw: number;
  readonly slotCount: number;
  readonly forecasterId: string | null;
}

export interface ActiveModelForwardOutlook {
  readonly startUtc: number;
  readonly endUtc: number;
  readonly resolutionSeconds: number;
  readonly slotCount: number;
  readonly latestOriginUtc: number | null;
  readonly maxForecastKw: number | null;
  readonly maxForecastUtc: number | null;
  readonly meanForecastKw: number | null;
  readonly points: readonly ActiveModelForwardPoint[];
  readonly buckets: readonly ActiveModelForwardBucket[];
}

export interface ActiveModelBlendedWindow {
  readonly windowKey: ActiveModelWindowKey;
  readonly seriesCount: number;
  readonly coveragePct: number | null;
  readonly normalizedPinballPct: number | null;
  readonly meanPinballKw: number | null;
  readonly abstentionRatePct: number | null;
  readonly exceedanceCount: number;
  readonly evaluatedSlots: number;
  readonly scoredSlots: number;
  readonly maxShortfallKw: number | null;
}

export interface ActiveModelHeadroomPoint {
  readonly bucketStartUtc: number;
  readonly minMarginPct: number;
  readonly medianMarginPct: number;
  readonly maxMarginPct: number;
  readonly exceedanceCount: number;
  readonly seriesCount: number;
}

export interface ActiveModelHorizonSummary {
  readonly slug: string;
  readonly horizonSeconds: number;
  readonly label: string;
  readonly sectionId: string;
  readonly dataPath: string;
  readonly status: SectionStatus;
  readonly generatedAt: string;
  readonly summary: string;
  readonly activeForecasterId: string | null;
  readonly coverage30dPct: number | null;
  readonly normalizedPinball30dPct: number | null;
  readonly exceedances30d: number | null;
  readonly evaluatedSlots30d?: number | null;
  readonly scoredSlots30d?: number | null;
  readonly headroomSpark30d?: readonly number[];
}

export interface ActiveModelTraceShard {
  readonly seriesId: string;
  readonly bucketSeconds?: number;
  readonly detail24h: readonly ActiveModelDetailPoint[];
  readonly hourly30d: readonly ActiveModelHourlyBucket[];
  readonly exceedances30d: readonly ActiveModelExceedance[];
  readonly totalExceedances30d: number;
  readonly exceedancesTruncated: boolean;
  readonly forwardOutlook?: ActiveModelForwardOutlook | null;
}

export interface ActiveModelSeriesPayload {
  readonly seriesId: string;
  readonly source: string;
  readonly level: string;
  readonly key: string | null;
  readonly label: string;
  readonly shortLabel: string;
  readonly latestActualUtc: number | null;
  readonly referenceMeanActualKw: number | null;
  readonly referenceMeanAbsActualKw?: number | null;
  readonly bucketSeconds?: number;
  readonly tracePath?: string;
  readonly windows: Readonly<Record<ActiveModelWindowKey, ActiveModelWindowSummary>>;
  readonly detail24h: readonly ActiveModelDetailPoint[];
  readonly hourly30d: readonly ActiveModelHourlyBucket[];
  readonly exceedances30d: readonly ActiveModelExceedance[];
  readonly totalExceedances30d: number;
  readonly exceedancesTruncated: boolean;
  readonly forwardOutlook?: ActiveModelForwardOutlook | null;
}

export interface ActiveModelPayload {
  readonly schemaVersion: number;
  readonly timezone: string;
  readonly horizonSeconds: number;
  readonly horizonSlug?: string;
  readonly targetQuantile: number;
  readonly windowDays: number;
  readonly asOfUtc: number;
  readonly objective: ActiveModelObjective;
  readonly activeForecaster: ActiveForecasterTimelineEntry | null;
  readonly timeline: readonly ActiveForecasterTimelineEntry[];
  readonly blendedWindows?: Readonly<Record<ActiveModelWindowKey, ActiveModelBlendedWindow>>;
  readonly horizons?: readonly ActiveModelHorizonSummary[];
  readonly headroom30d?: readonly ActiveModelHeadroomPoint[];
  readonly series: readonly ActiveModelSeriesPayload[];
}

export const MODELS_RUN_MODES = ["verify", "train_and_verify", "monte_carlo"] as const;
export type ModelsRunMode = (typeof MODELS_RUN_MODES)[number];

export const MODELS_KINDS = ["direct", "trainable", "artifact"] as const;
export type ModelsKind = (typeof MODELS_KINDS)[number];

export interface ModelsSavedArtifact {
  readonly modelAlias: string;
  readonly seriesId: string;
  readonly horizonSeconds: number;
  readonly targetQuantile: number;
  readonly artifactId: string;
  readonly trainedAsOfUtc: number;
  readonly trainedAsOfPacific: string;
}

export interface ModelsMetricQuantiles {
  readonly nValid: number;
  readonly mean: number | null;
  readonly std: number | null;
  readonly min: number | null;
  readonly p05: number | null;
  readonly p50: number | null;
  readonly p95: number | null;
  readonly max: number | null;
}

export interface ModelsMonteCarloSummary {
  readonly trialCount: number;
  readonly slaTargetCoveragePct: number;
  readonly slaPassCount: number;
  readonly slaPassRatePct: number;
  readonly pinballP50Kw: number | null;
  readonly pinballP95Kw: number | null;
  readonly coverageP05Pct: number | null;
  readonly coverageP50Pct: number | null;
}

export interface ModelsMonteCarloDistribution {
  readonly modelAlias: string;
  readonly seriesId: string;
  readonly horizonSeconds: number;
  readonly targetQuantile: number;
  readonly trialCount: number;
  readonly slaTargetCoveragePct: number;
  readonly slaPassCount: number;
  readonly slaPassRatePct: number;
  readonly pinballKw: ModelsMetricQuantiles;
  readonly normalizedPinballPct: ModelsMetricQuantiles;
  readonly pinballSkillScore: ModelsMetricQuantiles;
  readonly coveragePct: ModelsMetricQuantiles;
  readonly meanExcessKw: ModelsMetricQuantiles;
  readonly maxShortfallKw: ModelsMetricQuantiles;
  readonly abstentionRatePct: ModelsMetricQuantiles;
  readonly maeKw: ModelsMetricQuantiles;
  readonly rmseKw: ModelsMetricQuantiles;
}

export interface ModelsLeaderboardEntry {
  readonly modelAlias: string;
  readonly modelName: string;
  readonly modelVersion: string;
  readonly modelKind: ModelsKind;
  readonly seriesId: string;
  readonly horizonSeconds: number;
  readonly targetQuantile: number;
  readonly meanPinballKw: number | null;
  readonly normalizedPinballPct: number | null;
  readonly pinballSkillScore: number | null;
  readonly fallbackPinballKw: number | null;
  readonly coveragePct: number | null;
  readonly exceedanceCount: number;
  readonly exceedanceRatePct: number | null;
  readonly meanExcessKw: number | null;
  readonly meanShortfallKw: number | null;
  readonly maxShortfallKw: number | null;
  readonly abstentionRatePct: number | null;
  readonly maeKw: number | null;
  readonly rmseKw: number | null;
  readonly meanBiasKw: number | null;
  readonly evaluatedSlots: number;
  readonly abstainedSlots: number;
  readonly totalSlots: number;
  readonly fitSeconds: number;
  readonly predictSeconds: number;
  readonly peakRssMb: number | null;
  readonly foldCount: number;
  readonly runId?: string | null;
  readonly evaluatedUtc?: number | null;
  readonly subsetStartUtc?: number | null;
  readonly subsetEndUtc?: number | null;
  readonly savedArtifact: ModelsSavedArtifact | null;
  readonly monteCarlo: ModelsMonteCarloSummary | null;
}

export interface ModelsTraceDetailPoint {
  readonly tsUtc: number;
  readonly actualKw: number | null;
  readonly forecastKw: number | null;
  readonly baselineKw: number | null;
  readonly isExceedance: boolean;
}

export interface ModelsTraceHourlyBucket {
  readonly bucketStartUtc: number;
  readonly actualMinKw: number | null;
  readonly actualMeanKw: number | null;
  readonly actualMaxKw: number | null;
  readonly forecastAtMaxActualKw: number | null;
  readonly forecastMeanKw: number | null;
  readonly exceedanceCount: number;
  readonly abstainedCount: number;
  readonly slotCount: number;
  readonly evaluatedSlots?: number;
  readonly shortfallSumKw?: number;
  readonly excessSumKw?: number;
  readonly maxShortfallKw?: number | null;
}

export interface ModelsTraceExceedance {
  readonly tsUtc: number;
  readonly actualKw: number;
  readonly forecastKw: number;
  readonly shortfallKw: number;
}

export interface ModelsTrace {
  readonly seriesId: string;
  readonly modelAlias: string;
  readonly horizonSeconds: number;
  readonly targetQuantile: number;
  readonly bucketSeconds?: number;
  readonly tracePath?: string;
  readonly detailTail: readonly ModelsTraceDetailPoint[];
  readonly hourly: readonly ModelsTraceHourlyBucket[];
  readonly exceedances: readonly ModelsTraceExceedance[];
  readonly totalExceedances: number;
  readonly exceedancesTruncated: boolean;
}

export interface ModelsSkippedModel {
  readonly modelAlias: string;
  readonly modelName: string;
  readonly modelKind: ModelsKind;
  readonly horizonSeconds: number;
  readonly reason: string;
}

export interface ModelsHorizonSummary {
  readonly slug: string;
  readonly horizonSeconds: number;
  readonly label: string;
  readonly sectionId: string;
  readonly dataPath: string;
  readonly status: SectionStatus;
  readonly generatedAt: string;
  readonly summary: string;
  readonly modelCount: number;
  readonly skippedCount: number;
  readonly bestModelAlias: string | null;
}

export interface ModelsLatestRun {
  readonly runId: string;
  readonly specName: string;
  readonly specSha256: string;
  readonly mode: ModelsRunMode;
  readonly startedUtc: number;
  readonly completedUtc: number;
  readonly startedPacific: string;
  readonly completedPacific: string;
  readonly subsetStartUtc?: number | null;
  readonly subsetEndUtc?: number | null;
  readonly seriesIds: readonly string[];
  readonly horizonsSeconds: readonly number[];
  readonly targetQuantiles: readonly number[];
  readonly includePersistenceBaseline: boolean;
  readonly failedModels?: readonly string[];
  readonly skippedModels?: readonly ModelsSkippedModel[];
}

export interface ModelsRecentRun {
  readonly runId: string;
  readonly specName: string;
  readonly mode: ModelsRunMode;
  readonly startedUtc: number;
  readonly completedUtc: number;
  readonly completedPacific: string;
  readonly seriesCount: number;
  readonly modelCount: number;
  readonly resultCount: number;
  readonly bestModelAlias: string | null;
  readonly bestSeriesId: string | null;
  readonly bestMeanPinballKw: number | null;
  readonly bestCoveragePct: number | null;
}

export interface ModelsPayload {
  readonly schemaVersion: number;
  readonly timezone: string;
  readonly horizonSeconds?: number;
  readonly horizonSlug?: string;
  readonly latestRun: ModelsLatestRun;
  readonly leaderboard: readonly ModelsLeaderboardEntry[];
  readonly traces: readonly ModelsTrace[];
  readonly skippedModels?: readonly ModelsSkippedModel[];
  readonly horizons?: readonly ModelsHorizonSummary[];
  readonly monteCarloDistributions: readonly ModelsMonteCarloDistribution[];
  readonly recentRuns: readonly ModelsRecentRun[];
}

export * from "./opsHarnessTypes";
export * from "./pipelineHealthTypes";
