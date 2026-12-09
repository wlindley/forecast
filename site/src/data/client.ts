/**
 * Typed HTTP client for fetching `data/manifest.json` and section payloads.
 *
 * User docs:
 *   Use `new DataClient(ports.fetch)` (or `fetchManifest` / `fetchSection`) to
 *   retrieve validated `SiteManifest` and `SectionSnapshot` payloads with
 *   `cache: "no-store"` so CDN/browser caches never serve stale status data.
 *
 * Maintainer docs:
 *   Depends only on `../boundaries/browser`, `./types`, and `./validators`.
 *   Rejects non-canonical section paths before issuing network requests.
 */
import type { FetchPort } from "../boundaries/browser";
import { SECTION_ID_SOURCE, type SectionSnapshot, type SiteManifest } from "./types";
import { parseManifest, parseSectionSnapshot } from "./validators";

export const MANIFEST_PATH = "data/manifest.json";
const SAFE_SECTION_PATH_RE = new RegExp(`^data/sections/${SECTION_ID_SOURCE}\\.json$`);

export class DataFetchError extends Error {
  readonly url: string;
  readonly status?: number;

  constructor(message: string, url: string, status?: number) {
    super(message);
    this.name = "DataFetchError";
    this.url = url;
    this.status = status;
  }
}

async function fetchJson(fetchPort: FetchPort, url: string): Promise<unknown> {
  let response;
  try {
    response = await fetchPort(url, { cache: "no-store" });
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new DataFetchError(`Network error fetching ${url}: ${detail}`, url);
  }
  if (!response.ok) {
    throw new DataFetchError(`HTTP ${response.status} fetching ${url}`, url, response.status);
  }
  try {
    return await response.json();
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new DataFetchError(`Invalid JSON from ${url}: ${detail}`, url, response.status);
  }
}

export async function fetchManifest(fetchPort: FetchPort, manifestPath = MANIFEST_PATH): Promise<SiteManifest> {
  return parseManifest(await fetchJson(fetchPort, manifestPath));
}

export async function fetchSection(fetchPort: FetchPort, dataPath: string): Promise<SectionSnapshot> {
  if (!SAFE_SECTION_PATH_RE.test(dataPath)) {
    throw new DataFetchError(`Unsafe section dataPath: ${dataPath}`, dataPath);
  }
  return parseSectionSnapshot(await fetchJson(fetchPort, dataPath));
}

export class DataClient {
  private readonly fetchPort: FetchPort;
  private readonly manifestPath: string;

  constructor(fetchPort: FetchPort, manifestPath = MANIFEST_PATH) {
    this.fetchPort = fetchPort;
    this.manifestPath = manifestPath;
  }

  fetchManifest(): Promise<SiteManifest> {
    return fetchManifest(this.fetchPort, this.manifestPath);
  }

  fetchSection(dataPath: string): Promise<SectionSnapshot> {
    return fetchSection(this.fetchPort, dataPath);
  }
}
