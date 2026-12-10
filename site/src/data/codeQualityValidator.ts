/**
 * Runtime JSON schema validator for `CodeQualityPayload`.
 *
 * User docs:
 *   Call `parseCodeQualityPayload(raw)` (also re-exported from `./validators`)
 *   to validate `data/sections/code_quality.json` payloads before rendering.
 *
 * Maintainer docs:
 *   Depends only on `./types`. Mirrors `status_page/collectors/code_quality.py`
 *   and `status_page/code_quality_models.py` field names and numeric invariants.
 */
import {
  MUTATION_STATUSES, SchemaValidationError, type CodeQualityPayload, type CommitHygieneSummary,
  type ConformanceSummary, type CoverageSummary, type DiffCoverageSummary,
  type HotspotEntry, type HotspotsSummary, type ModuleDagSummary,
  type MutationModuleSummary, type MutationStatus, type MutationSummary,
  type SurvivingMutantSummary, type TestSpeedSummary, type ToolVersions,
} from "./types";

const HEX_SHA_RE = /^[0-9a-f]{7,40}$/;
const obj = (raw: unknown, label: string): Record<string, unknown> => {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) throw new SchemaValidationError(`${label} must be object`);
  return raw as Record<string, unknown>;
};
const arr = (raw: unknown, label: string): readonly unknown[] => {
  if (!Array.isArray(raw)) throw new SchemaValidationError(`${label} must be array`);
  return raw;
};
const str = (o: Record<string, unknown>, k: string): string => {
  if (typeof o[k] !== "string" || (o[k] as string).trim() === "") throw new SchemaValidationError(`${k} must be non-empty string`);
  return o[k] as string;
};
const optStr = (o: Record<string, unknown>, k: string): string | null => {
  if (o[k] === null || o[k] === undefined) return null;
  if (typeof o[k] !== "string") throw new SchemaValidationError(`${k} must be string or null`);
  return o[k] as string;
};
const bool = (o: Record<string, unknown>, k: string): boolean => {
  if (typeof o[k] !== "boolean") throw new SchemaValidationError(`${k} must be boolean`);
  return o[k] as boolean;
};
const num = (o: Record<string, unknown>, k: string): number => {
  const v = o[k];
  if (typeof v !== "number" || !Number.isFinite(v) || v < 0) throw new SchemaValidationError(`${k} must be >= 0`);
  return v;
};
const optNum = (o: Record<string, unknown>, k: string): number | null => {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "number" || !Number.isFinite(v) || v < 0) throw new SchemaValidationError(`${k} must be >= 0 or null`);
  return v;
};
const strArr = (raw: unknown, label: string): readonly string[] =>
  arr(raw, label).map((x) => {
    if (typeof x !== "string") throw new SchemaValidationError(`${label} must contain strings`);
    return x;
  });

function parseToolVersions(raw: unknown): ToolVersions {
  const o = obj(raw, "toolVersions");
  return {
    qualitySchemaVersion: num(o, "qualitySchemaVersion"), layersConfigHash: str(o, "layersConfigHash"),
    pythonVersion: str(o, "pythonVersion"), coverageVersion: optStr(o, "coverageVersion"), versionTag: str(o, "versionTag"),
  };
}

function parseConformance(raw: unknown): ConformanceSummary {
  const o = obj(raw, "conformance");
  const vcRaw = obj(o.violationCounts, "violationCounts");
  const violationCounts: Record<string, number> = {};
  for (const [k, v] of Object.entries(vcRaw)) {
    if (typeof v !== "number" || !Number.isInteger(v) || v < 0) throw new SchemaValidationError(`violationCounts.${k}`);
    violationCounts[k] = v;
  }
  const md = obj(o.moduleDepth, "moduleDepth");
  const th = obj(o.testHygiene, "testHygiene");
  const docs = obj(o.docs, "docs");
  return {
    passed: bool(o, "passed"), violationCounts, allowlistSize: num(o, "allowlistSize"),
    newViolationCount: num(o, "newViolationCount"), staleAllowlistCount: num(o, "staleAllowlistCount"),
    maxSlocLimit: num(o, "maxSlocLimit"), totalFunctions: num(o, "totalFunctions"),
    overLimitFunctionCount: num(o, "overLimitFunctionCount"),
    topOffenders: arr(o.topOffenders, "topOffenders").map((x) => {
      const i = obj(x, "offender");
      return { path: str(i, "path"), symbol: str(i, "symbol"), line: num(i, "line"), sloc: num(i, "sloc") };
    }),
    moduleDepth: {
      passThroughCount: num(md, "passThroughCount"), medianDepthRatio: num(md, "medianDepthRatio"),
      packageExports: arr(md.packageExports, "packageExports").map((x) => {
        const i = obj(x, "packageExport");
        return { package: str(i, "package"), publicExportCount: num(i, "publicExportCount"), hasExplicitAll: bool(i, "hasExplicitAll") };
      }),
    },
    testHygiene: {
      testFileCount: num(th, "testFileCount"), testMethodCount: num(th, "testMethodCount"),
      mockUsageCount: num(th, "mockUsageCount"), strayFakeCount: num(th, "strayFakeCount"),
      fakeMissingBoundaryCount: num(th, "fakeMissingBoundaryCount"),
      zeroAssertionTestCount: num(th, "zeroAssertionTestCount"), privateAttrAccessCount: num(th, "privateAttrAccessCount"),
    },
    docs: {
      moduleCount: num(docs, "moduleCount"), documentedCount: num(docs, "documentedCount"),
      missingUserCount: num(docs, "missingUserCount"), missingMaintainerCount: num(docs, "missingMaintainerCount"),
    },
  };
}

function parseModuleDag(raw: unknown): ModuleDagSummary {
  const o = obj(raw, "moduleDag");
  return {
    packages: arr(o.packages, "moduleDag.packages").map((x) => {
      const i = obj(x, "dagPackage");
      return { name: str(i, "name"), layerBand: num(i, "layerBand"), moduleCount: num(i, "moduleCount"), allowedDependencies: strArr(i.allowedDependencies, "allowedDependencies") };
    }),
    nodes: arr(o.nodes, "moduleDag.nodes").map((x) => {
      const i = obj(x, "dagNode");
      return { module: str(i, "module"), path: str(i, "path"), package: str(i, "package"), layerBand: num(i, "layerBand"), isPackage: bool(i, "isPackage"), isEntrypoint: bool(i, "isEntrypoint") };
    }),
    edges: arr(o.edges, "moduleDag.edges").map((x) => {
      const i = obj(x, "dagEdge");
      return { source: str(i, "source"), target: str(i, "target"), sourcePackage: str(i, "sourcePackage"), targetPackage: str(i, "targetPackage"), crossPackage: bool(i, "crossPackage"), violationKinds: strArr(i.violationKinds, "violationKinds") };
    }),
  };
}

function parseDiffCoverage(raw: unknown): DiffCoverageSummary {
  const o = obj(raw, "diffCoverage");
  return {
    available: bool(o, "available"), reason: optStr(o, "reason"), commitSha: optStr(o, "commitSha"),
    commitShortSha: optStr(o, "commitShortSha"), commitSubject: optStr(o, "commitSubject"),
    isMergeCommit: bool(o, "isMergeCommit"), changedExecutableLines: num(o, "changedExecutableLines"),
    coveredChangedLines: num(o, "coveredChangedLines"), changedBranches: num(o, "changedBranches"),
    coveredChangedBranches: num(o, "coveredChangedBranches"), diffBranchCoveragePct: optNum(o, "diffBranchCoveragePct"),
  };
}

function parseCoverage(raw: unknown): CoverageSummary {
  const o = obj(raw, "coverage");
  return {
    available: bool(o, "available"), reason: optStr(o, "reason"), overallBranchCoveragePct: optNum(o, "overallBranchCoveragePct"),
    totalStatements: num(o, "totalStatements"), coveredStatements: num(o, "coveredStatements"),
    totalBranches: num(o, "totalBranches"), coveredBranches: num(o, "coveredBranches"),
    packages: arr(o.packages, "coverage.packages").map((x) => {
      const i = obj(x, "packageCoverage");
      return { package: str(i, "package"), branchCoveragePct: num(i, "branchCoveragePct"), coveredLines: num(i, "coveredLines"), totalLines: num(i, "totalLines"), coveredBranches: num(i, "coveredBranches"), totalBranches: num(i, "totalBranches") };
    }),
    diffCoverage: parseDiffCoverage(o.diffCoverage),
  };
}

function parseTestSpeed(raw: unknown): TestSpeedSummary {
  const o = obj(raw, "testSpeed");
  return {
    available: bool(o, "available"), reason: optStr(o, "reason"), totalTests: num(o, "totalTests"),
    totalDurationSeconds: num(o, "totalDurationSeconds"), allPassed: bool(o, "allPassed"),
    suites: arr(o.suites, "testSpeed.suites").map((x) => {
      const i = obj(x, "suiteTiming");
      return { startDir: str(i, "startDir"), testsRun: num(i, "testsRun"), durationSeconds: num(i, "durationSeconds"), passed: bool(i, "passed") };
    }),
  };
}

function parseCommitHygiene(raw: unknown): CommitHygieneSummary {
  const o = obj(raw, "commitHygiene");
  return {
    windowDays: num(o, "windowDays"), availableHistoryDays: num(o, "availableHistoryDays"),
    isShallow: bool(o, "isShallow"), commitCount: num(o, "commitCount"), underLimitCount: num(o, "underLimitCount"),
    pctUnderLimit: optNum(o, "pctUnderLimit"), limitLoc: num(o, "limitLoc"), p90Loc: optNum(o, "p90Loc"), maxLoc: optNum(o, "maxLoc"),
  };
}
const optPct = (o: Record<string, unknown>, k: string): number | null => {
  const v = optNum(o, k);
  if (v !== null && v > 100) throw new SchemaValidationError(`${k} must be <= 100`);
  return v;
};
function parseHotspot(raw: unknown): HotspotEntry {
  const o = obj(raw, "hotspot");
  return {
    path: str(o, "path"), package: str(o, "package"), sloc: num(o, "sloc"), revisions: num(o, "revisions"),
    weightedRevisions: num(o, "weightedRevisions"), addedLines: num(o, "addedLines"), deletedLines: num(o, "deletedLines"),
    relativeChurn: num(o, "relativeChurn"), hotspotRank: num(o, "hotspotRank"),
    branchCoveragePct: optNum(o, "branchCoveragePct"), weaklyTested: bool(o, "weaklyTested"),
    mutationScorePct: optPct(o, "mutationScorePct"), survivedCount: optNum(o, "survivedCount"),
    mutationEvaluatedAt: optStr(o, "mutationEvaluatedAt"),
  };
}
function parseHotspots(raw: unknown): HotspotsSummary {
  const o = obj(raw, "hotspots");
  return {
    windowDays: num(o, "windowDays"), maxWindowDays: num(o, "maxWindowDays"), halfLifeDays: num(o, "halfLifeDays"),
    isShallow: bool(o, "isShallow"), totalFilesAnalyzed: num(o, "totalFilesAnalyzed"),
    entries: arr(o.entries, "hotspots.entries").map(parseHotspot),
  };
}
function parseSurvivor(raw: unknown): SurvivingMutantSummary {
  const o = obj(raw, "survivor");
  const line = num(o, "line");
  if (!Number.isInteger(line) || line < 1) throw new SchemaValidationError("survivor.line must be positive integer");
  return { line, operator: str(o, "operator"), summary: str(o, "summary") };
}
function parseMutationModule(raw: unknown): MutationModuleSummary {
  const o = obj(raw, "mutation.module");
  const evaluatedSha = str(o, "evaluatedSha");
  if (!HEX_SHA_RE.test(evaluatedSha)) throw new SchemaValidationError("mutation module evaluatedSha invalid");
  return {
    path: str(o, "path"), package: str(o, "package"), evaluatedSha, evaluatedAt: str(o, "evaluatedAt"),
    killed: num(o, "killed"), survived: num(o, "survived"), timeout: num(o, "timeout"), total: num(o, "total"),
    mutationScorePct: optPct(o, "mutationScorePct"),
    survivors: arr(o.survivors, "mutation.module.survivors").map(parseSurvivor),
  };
}
function parseMutationSummary(raw: unknown): MutationSummary {
  const o = obj(raw, "mutation");
  const status = str(o, "status") as MutationStatus;
  if (!(MUTATION_STATUSES as readonly string[]).includes(status)) throw new SchemaValidationError(`invalid mutation status: ${status}`);
  return {
    available: bool(o, "available"), status, reason: optStr(o, "reason"),
    asOf: optStr(o, "asOf"), snapshotGeneratedAt: optStr(o, "snapshotGeneratedAt"),
    toolName: optStr(o, "toolName"), toolVersion: optStr(o, "toolVersion"),
    eligibleModuleCount: num(o, "eligibleModuleCount"), measuredModuleCount: num(o, "measuredModuleCount"),
    coveragePct: optPct(o, "coveragePct"), modulesEvaluatedNow: num(o, "modulesEvaluatedNow"),
    elapsedSeconds: optNum(o, "elapsedSeconds"), timeBudgetReached: bool(o, "timeBudgetReached"),
    totalKilled: num(o, "totalKilled"), totalSurvived: num(o, "totalSurvived"),
    totalTimeout: num(o, "totalTimeout"), totalMutants: num(o, "totalMutants"),
    overallMutationScorePct: optPct(o, "overallMutationScorePct"),
    modules: arr(o.modules, "mutation.modules").map(parseMutationModule),
  };
}
export function parseCodeQualityPayload(raw: unknown): CodeQualityPayload {
  const o = obj(raw, "code_quality payload");
  const evaluatedSha = str(o, "evaluatedSha");
  if (!HEX_SHA_RE.test(evaluatedSha)) throw new SchemaValidationError("evaluatedSha is not a valid git SHA");
  return {
    repository: str(o, "repository"), evaluatedSha,
    toolVersions: parseToolVersions(o.toolVersions), conformance: parseConformance(o.conformance),
    moduleDag: parseModuleDag(o.moduleDag), coverage: parseCoverage(o.coverage),
    testSpeed: parseTestSpeed(o.testSpeed), commitHygiene: parseCommitHygiene(o.commitHygiene),
    hotspots: parseHotspots(o.hotspots),
    mutation: o.mutation !== undefined ? parseMutationSummary(o.mutation) : undefined,
  };
}
