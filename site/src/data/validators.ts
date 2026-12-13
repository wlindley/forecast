/**
 * Runtime JSON schema validators for status-page manifests and snapshots.
 *
 * User docs:
 *   Call `parseManifest`, `parseSectionSnapshot`, or `parseOverviewPayload`
 *   on untrusted JSON. Invalid inputs throw `SchemaValidationError`.
 *
 * Maintainer docs:
 *   Depends only on `./types`. Regexes mirror `status_page/codecs.py` so
 *   malformed IDs, path traversal, or non-UTC dates fail at the fetch boundary.
 */
import {
  SECTION_CATEGORIES,
  SECTION_ID_RE,
  SECTION_STATUSES,
  SchemaValidationError,
  type HistoryPoint,
  type ManifestEntry,
  type OverviewPayload,
  type OverviewSectionDescriptor,
  type SectionSnapshot,
  type SiteManifest,
} from "./types";

const SHA256_RE = /^[0-9a-f]{64}$/;
const HEX_SHA_RE = /^[0-9a-f]{7,40}$/;

function asObject(value: unknown, label: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new SchemaValidationError(`${label} must be a JSON object`);
  }
  return value as Record<string, unknown>;
}

function reqString(obj: Record<string, unknown>, key: string, allowEmpty = false): string {
  const val = obj[key];
  if (typeof val !== "string" || (!allowEmpty && val.trim() === "")) {
    throw new SchemaValidationError(`${key} must be a ${allowEmpty ? "string" : "non-empty string"}`);
  }
  return val;
}

function reqPositiveInt(obj: Record<string, unknown>, key: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isInteger(val) || val <= 0) {
    throw new SchemaValidationError(`${key} must be a positive integer`);
  }
  return val;
}

function reqIsoTimestamp(obj: Record<string, unknown>, key: string): string {
  const raw = reqString(obj, key);
  if (Number.isNaN(Date.parse(raw))) {
    throw new SchemaValidationError(`${key} must be a valid ISO timestamp`);
  }
  return raw;
}

function reqRegex(obj: Record<string, unknown>, key: string, pattern: RegExp, label: string): string {
  const raw = reqString(obj, key);
  if (!pattern.test(raw)) {
    throw new SchemaValidationError(`${key} is not a valid ${label}`);
  }
  return raw;
}

function reqEnum<T extends string>(obj: Record<string, unknown>, key: string, allowed: readonly T[]): T {
  const raw = reqString(obj, key);
  if (!(allowed as readonly string[]).includes(raw)) {
    throw new SchemaValidationError(`${key} must be one of ${allowed.join(", ")}`);
  }
  return raw as T;
}

function reqOptionalFreshness(obj: Record<string, unknown>): number | null {
  const raw = obj.freshnessMaxAgeSeconds;
  if (raw === null || raw === undefined) return null;
  if (typeof raw !== "number" || !Number.isInteger(raw) || raw <= 0) {
    throw new SchemaValidationError("freshnessMaxAgeSeconds must be a positive integer or null");
  }
  return raw;
}

function parseHistoryPoint(raw: unknown): HistoryPoint {
  const obj = asObject(raw, "history point");
  return {
    pointId: reqString(obj, "pointId"),
    timestamp: reqIsoTimestamp(obj, "timestamp"),
    metrics: asObject(obj.metrics, "history.metrics"),
  };
}

function parseManifestEntry(raw: unknown): ManifestEntry {
  const obj = asObject(raw, "manifest entry");
  const id = reqRegex(obj, "id", SECTION_ID_RE, "section id");
  const dataPath = reqString(obj, "dataPath");
  const expectedPath = `data/sections/${id}.json`;
  if (dataPath !== expectedPath) {
    throw new SchemaValidationError(`dataPath must equal ${expectedPath}`);
  }
  return {
    id,
    category: reqEnum(obj, "category", SECTION_CATEGORIES),
    title: reqString(obj, "title"),
    status: reqEnum(obj, "status", SECTION_STATUSES),
    updatedAt: reqIsoTimestamp(obj, "updatedAt"),
    dataPath,
    contentHash: reqRegex(obj, "contentHash", SHA256_RE, "SHA-256 hex digest"),
    summary: reqString(obj, "summary", true),
  };
}

export function parseManifest(raw: unknown): SiteManifest {
  const obj = asObject(raw, "manifest");
  if (!Array.isArray(obj.sections)) throw new SchemaValidationError("sections must be an array");
  const sections = obj.sections.map(parseManifestEntry);
  const seen = new Set<string>();
  for (const entry of sections) {
    if (seen.has(entry.id)) throw new SchemaValidationError(`Duplicate section id: ${entry.id}`);
    seen.add(entry.id);
  }
  return {
    schemaVersion: reqPositiveInt(obj, "schemaVersion"),
    appVersion: reqString(obj, "appVersion"),
    generatedAt: reqIsoTimestamp(obj, "generatedAt"),
    trigger: reqString(obj, "trigger"),
    gitSha: reqRegex(obj, "gitSha", HEX_SHA_RE, "git SHA"),
    gitShortSha: reqRegex(obj, "gitShortSha", HEX_SHA_RE, "git short SHA"),
    gitCommitTime: reqIsoTimestamp(obj, "gitCommitTime"),
    sections,
  };
}

export function parseSectionSnapshot(raw: unknown): SectionSnapshot {
  const obj = asObject(raw, "section snapshot");
  if (!Array.isArray(obj.history)) throw new SchemaValidationError("history must be an array");
  return {
    schemaVersion: reqPositiveInt(obj, "schemaVersion"),
    sectionId: reqRegex(obj, "sectionId", SECTION_ID_RE, "section id"),
    category: reqEnum(obj, "category", SECTION_CATEGORIES),
    title: reqString(obj, "title"),
    generatedAt: reqIsoTimestamp(obj, "generatedAt"),
    status: reqEnum(obj, "status", SECTION_STATUSES),
    freshnessMaxAgeSeconds: reqOptionalFreshness(obj),
    summary: reqString(obj, "summary", true),
    payload: asObject(obj.payload, "payload"),
    history: obj.history.map(parseHistoryPoint),
  };
}

function parseOverviewDescriptor(item: unknown): OverviewSectionDescriptor {
  const desc = asObject(item, "overview section descriptor");
  return {
    id: reqRegex(desc, "id", SECTION_ID_RE, "section id"),
    category: reqEnum(desc, "category", SECTION_CATEGORIES),
    title: reqString(desc, "title"),
    description: reqString(desc, "description"),
    mode: reqEnum(desc, "mode", ["in_ci", "external"] as const),
    freshnessMaxAgeSeconds: reqOptionalFreshness(desc),
  };
}

export { parseActiveModelPayload } from "./activeModelValidator";
export { parseCodeQualityPayload } from "./codeQualityValidator";
export { parseCodeReviewPayload } from "./codeReviewValidator";
export { parseModelsPayload } from "./modelsValidator";
export { parseOpsHarnessPayload } from "./opsHarnessValidator";
export { parsePipelineHealthPayload } from "./pipelineHealthValidator";

export function parseOverviewPayload(raw: unknown): OverviewPayload {
  const obj = asObject(raw, "overview payload");
  const gitObj = asObject(obj.git, "overview.git");
  if (!Array.isArray(obj.sections)) throw new SchemaValidationError("overview.sections must be an array");
  return {
    repository: reqString(obj, "repository"),
    trigger: reqString(obj, "trigger"),
    appVersion: reqString(obj, "appVersion"),
    git: {
      gitSha: reqRegex(gitObj, "gitSha", HEX_SHA_RE, "git SHA"),
      gitShortSha: reqRegex(gitObj, "gitShortSha", HEX_SHA_RE, "git short SHA"),
      gitCommitTime: reqIsoTimestamp(gitObj, "gitCommitTime"),
    },
    sections: obj.sections.map(parseOverviewDescriptor),
  };
}
