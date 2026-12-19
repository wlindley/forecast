import {
  SchemaValidationError,
  type CodeReviewDimensionId,
  type CodeReviewDimensionScore,
  type CodeReviewDimensionSummary,
  type CodeReviewFinding,
  type CodeReviewJudgeHealth,
  type CodeReviewModule,
  type CodeReviewPayload,
  type CodeReviewProxies,
} from "./types";

const HEX_SHA_RE = /^[0-9a-f]{7,40}$/;
const LEVEL_KEYS = ["1", "2", "3", "4", "5"] as const;
const DIM_IDS: readonly CodeReviewDimensionId[] = [
  "d1_module_depth", "d2_cohesion_stamina", "d3_test_discipline", "d4_interface_ergonomics",
];

const asObj = (v: unknown, label: string): Record<string, unknown> => {
  if (typeof v !== "object" || v === null || Array.isArray(v)) throw new SchemaValidationError(`${label} must be a JSON object`);
  return v as Record<string, unknown>;
};
const asArr = (v: unknown, label: string): unknown[] => {
  if (!Array.isArray(v)) throw new SchemaValidationError(`${label} must be an array`);
  return v;
};
const reqStr = (o: Record<string, unknown>, k: string): string => {
  const v = o[k];
  if (typeof v !== "string" || v.trim() === "") throw new SchemaValidationError(`${k} must be a non-empty string`);
  return v;
};
const optStr = (o: Record<string, unknown>, k: string): string | null => {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "string" || v.trim() === "") throw new SchemaValidationError(`${k} must be a non-empty string or null`);
  return v;
};
const reqNum = (o: Record<string, unknown>, k: string, min = 0): number => {
  const v = o[k];
  if (typeof v !== "number" || !Number.isFinite(v) || v < min) throw new SchemaValidationError(`${k} must be a finite number >= ${min}`);
  return v;
};
const optNum = (o: Record<string, unknown>, k: string, min = 0): number | null => {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "number" || !Number.isFinite(v) || v < min) throw new SchemaValidationError(`${k} must be a finite number >= ${min} or null`);
  return v;
};
const reqBool = (o: Record<string, unknown>, k: string): boolean => {
  const v = o[k];
  if (typeof v !== "boolean") throw new SchemaValidationError(`${k} must be a boolean`);
  return v;
};
const reqLevelOrNull = (o: Record<string, unknown>, k: string): number | null => {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "number" || !Number.isInteger(v) || v < 1 || v > 5) throw new SchemaValidationError(`${k} must be integer 1..5 or null`);
  return v;
};
const reqLevelMap = (raw: unknown, label: string, min = -10000): Record<string, number> => {
  const o = asObj(raw, label);
  const out: Record<string, number> = {};
  for (const k of LEVEL_KEYS) out[k] = reqNum(o, k, min);
  return out;
};
const reqStrMap = (raw: unknown, label: string, keys: readonly string[]): Record<string, string> => {
  const o = asObj(raw, label);
  const out: Record<string, string> = {};
  for (const k of keys) out[k] = reqStr(o, k);
  return out;
};

function parseFinding(raw: unknown): CodeReviewFinding {
  const o = asObj(raw, "finding");
  const startLine = reqNum(o, "startLine", 1);
  const endLine = reqNum(o, "endLine", startLine);
  const pol = reqStr(o, "polarity");
  if (pol !== "strength" && pol !== "concern") throw new SchemaValidationError(`Invalid polarity: ${pol}`);
  return { path: reqStr(o, "path"), startLine, endLine, quote: reqStr(o, "quote"), claim: reqStr(o, "claim"), polarity: pol };
}

function parseDimScore(raw: unknown): CodeReviewDimensionScore {
  const o = asObj(raw, "dimensionScore");
  const findings = asArr(o.findings, "findings").map(parseFinding);
  if (findings.length > 3) throw new SchemaValidationError("findings cannot exceed 3 items");
  return { level: reqLevelOrNull(o, "level"), anchorLabel: reqStr(o, "anchorLabel"), findings };
}

function parseProxies(raw: unknown): CodeReviewProxies {
  const o = asObj(raw, "proxies");
  const d1 = asObj(o.d1, "proxies.d1");
  const d2 = asObj(o.d2, "proxies.d2");
  const d3 = asObj(o.d3, "proxies.d3");
  const d4 = asObj(o.d4, "proxies.d4");
  return {
    d1: { depthRatio: reqNum(d1, "depthRatio"), publicSymbolCount: reqNum(d1, "publicSymbolCount"), passThroughCount: reqNum(d1, "passThroughCount"), boundaryViolationCount: reqNum(d1, "boundaryViolationCount") },
    d2: { sloc: reqNum(d2, "sloc"), hotspotRank: reqNum(d2, "hotspotRank"), weightedRevisions: reqNum(d2, "weightedRevisions"), relativeChurn: reqNum(d2, "relativeChurn"), overLimitFunctionCount: reqNum(d2, "overLimitFunctionCount") },
    d3: { testPath: optStr(d3, "testPath"), testMethodCount: reqNum(d3, "testMethodCount"), branchCoveragePct: optNum(d3, "branchCoveragePct"), testHygieneViolationCount: reqNum(d3, "testHygieneViolationCount"), zeroAssertionTestCount: reqNum(d3, "zeroAssertionTestCount"), privateAttrAccessCount: reqNum(d3, "privateAttrAccessCount") },
    d4: { publicSignatureWeight: reqNum(d4, "publicSignatureWeight"), frozenDataclassCount: reqNum(d4, "frozenDataclassCount"), enumCount: reqNum(d4, "enumCount"), typedPublicRatio: reqNum(d4, "typedPublicRatio"), hasExplicitAll: reqBool(d4, "hasExplicitAll") },
  };
}

function parseModule(raw: unknown): CodeReviewModule {
  const o = asObj(raw, "module");
  const sha = reqStr(o, "evaluatedSha");
  if (!HEX_SHA_RE.test(sha)) throw new SchemaValidationError("module.evaluatedSha must be a git SHA");
  const sObj = asObj(o.scores, "module.scores");
  const scores = {} as Record<CodeReviewDimensionId, CodeReviewDimensionScore>;
  for (const id of DIM_IDS) scores[id] = parseDimScore(sObj[id]);
  return {
    path: reqStr(o, "path"), package: reqStr(o, "package"), evaluatedSha: sha, evaluatedAt: reqStr(o, "evaluatedAt"),
    modelId: reqStr(o, "modelId"), rubricVersion: reqStr(o, "rubricVersion"),
    hotspotRank: reqNum(o, "hotspotRank"), sloc: reqNum(o, "sloc", 1), scores, proxies: parseProxies(o.proxies),
  };
}

function parseDimensionSummary(raw: unknown): CodeReviewDimensionSummary {
  const o = asObj(raw, "dimension");
  const id = reqStr(o, "id") as CodeReviewDimensionId;
  if (!DIM_IDS.includes(id)) throw new SchemaValidationError(`Unknown dimension id: ${id}`);
  const d30 = o.distributionDelta30d === null || o.distributionDelta30d === undefined ? null : reqLevelMap(o.distributionDelta30d, "distributionDelta30d");
  return {
    id, shortLabel: reqStr(o, "shortLabel"), title: reqStr(o, "title"), authority: reqStr(o, "authority"),
    anchorLabels: reqStrMap(o.anchorLabels, "anchorLabels", LEVEL_KEYS),
    anchorDescriptions: reqStrMap(o.anchorDescriptions, "anchorDescriptions", ["1", "3", "5"]),
    distribution: reqLevelMap(o.distribution, "distribution", 0), distributionDelta30d: d30,
    medianLevel: reqLevelOrNull(o, "medianLevel"), medianLabel: reqStr(o, "medianLabel"),
    medianDelta30d: optNum(o, "medianDelta30d", -4),
  };
}

function optBool(o: Record<string, unknown>, k: string, fallback = false): boolean {
  const v = o[k];
  if (v === undefined || v === null) return fallback;
  if (typeof v !== "boolean") throw new SchemaValidationError(`${k} must be a boolean`);
  return v;
}

function parseJudgeHealth(raw: unknown): CodeReviewJudgeHealth {
  const o = asObj(raw, "judgeHealth");
  return {
    activeModelId: reqStr(o, "activeModelId"), rubricVersion: reqStr(o, "rubricVersion"), rubricHash: reqStr(o, "rubricHash"),
    citationGroundingPct: optNum(o, "citationGroundingPct"), groundedCitations: reqNum(o, "groundedCitations"), totalCitations: reqNum(o, "totalCitations"),
    flipRate30dPct: optNum(o, "flipRate30dPct"), auditComparisons30d: reqNum(o, "auditComparisons30d"),
    cacheHitRatePct: optNum(o, "cacheHitRatePct"), cacheHits: reqNum(o, "cacheHits"), cacheMisses: reqNum(o, "cacheMisses"),
    claudeWeeklyUsedPct: optNum(o, "claudeWeeklyUsedPct"), claudeFiveHourUsedPct: optNum(o, "claudeFiveHourUsedPct"),
    maxClaudeQuotaPct: reqNum(o, "maxClaudeQuotaPct"), quotaCapped: reqBool(o, "quotaCapped"),
    quotaUnavailable: optBool(o, "quotaUnavailable", false),
    monthlySpendUsd: reqNum(o, "monthlySpendUsd"),
    monthlyBudgetUsd: optNum(o, "monthlyBudgetUsd") ?? 0,
    budgetCapped: optBool(o, "budgetCapped", false),
    attemptedNow: optNum(o, "attemptedNow") ?? 0,
    failedNow: optNum(o, "failedNow") ?? 0,
    lastEvaluatedAt: optStr(o, "lastEvaluatedAt"),
  };
}

export function parseCodeReviewPayload(raw: unknown): CodeReviewPayload {
  const o = asObj(raw, "code_review payload");
  const sha = reqStr(o, "evaluatedSha");
  if (!HEX_SHA_RE.test(sha)) throw new SchemaValidationError("evaluatedSha must be a git SHA");
  const cov = asObj(o.coverage, "coverage");
  return {
    repository: reqStr(o, "repository"), evaluatedSha: sha, rubricVersion: reqStr(o, "rubricVersion"),
    rubricHash: reqStr(o, "rubricHash"), activeModelId: reqStr(o, "activeModelId"), versionTag: reqStr(o, "versionTag"),
    coverage: {
      eligibleModuleCount: reqNum(cov, "eligibleModuleCount"),
      evaluatedModuleCount: reqNum(cov, "evaluatedModuleCount"),
      pendingModuleCount: reqNum(cov, "pendingModuleCount"),
    },
    dimensions: asArr(o.dimensions, "dimensions").map(parseDimensionSummary),
    modules: asArr(o.modules, "modules").map(parseModule),
    judgeHealth: parseJudgeHealth(o.judgeHealth),
  };
}
