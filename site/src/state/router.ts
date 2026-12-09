/**
 * Hash-based client router (`#/`, `#/<section>?key=val`) for GitHub Pages.
 *
 * User docs:
 *   Use `parseHashRoute` / `formatHashRoute` for pure route manipulation, or
 *   `new HashRouter(ports.locationHash)` to navigate and subscribe to changes.
 *   Hash routing keeps deep links working on GitHub Pages subpaths without 404
 *   workarounds and survives future custom-domain changes unchanged.
 *
 * Maintainer docs:
 *   Depends only on `../boundaries/browser` and `../data/types`. Unsafe or empty
 *   slugs normalize to `DEFAULT_SECTION_ID` (`"overview"`).
 */
import type { LocationHashPort } from "../boundaries/browser";
import { SECTION_ID_RE } from "../data/types";

export const DEFAULT_SECTION_ID = "overview";

export interface ParsedRoute {
  readonly sectionId: string;
  readonly query: Readonly<Record<string, string>>;
}

function parseQueryString(rawQuery: string): Readonly<Record<string, string>> {
  const result: Record<string, string> = {};
  if (!rawQuery) return result;
  const params = new URLSearchParams(rawQuery);
  for (const [key, value] of params.entries()) {
    result[key] = value;
  }
  return result;
}

export function parseHashRoute(rawHash: string): ParsedRoute {
  const stripped = rawHash.replace(/^#/, "");
  const queryIdx = stripped.indexOf("?");
  const rawPath = (queryIdx >= 0 ? stripped.slice(0, queryIdx) : stripped).replace(/^\/+/, "").replace(/\/+$/, "");
  const rawQuery = queryIdx >= 0 ? stripped.slice(queryIdx + 1) : "";
  const sectionId = SECTION_ID_RE.test(rawPath) ? rawPath : DEFAULT_SECTION_ID;
  return { sectionId, query: parseQueryString(rawQuery) };
}

export function formatHashRoute(route: ParsedRoute): string {
  const slug = SECTION_ID_RE.test(route.sectionId) ? route.sectionId : DEFAULT_SECTION_ID;
  const base = slug === DEFAULT_SECTION_ID ? "#/" : `#/${slug}`;
  const keys = Object.keys(route.query).sort();
  if (keys.length === 0) return base;
  const params = new URLSearchParams();
  for (const key of keys) {
    params.set(key, route.query[key] ?? "");
  }
  return `${base}?${params.toString()}`;
}

export class HashRouter {
  private readonly port: LocationHashPort;

  constructor(port: LocationHashPort) {
    this.port = port;
  }

  currentRoute(): ParsedRoute {
    return parseHashRoute(this.port.getHash());
  }

  navigate(sectionId: string, query: Readonly<Record<string, string>> = {}): void {
    this.port.setHash(formatHashRoute({ sectionId, query }));
  }

  subscribe(listener: (route: ParsedRoute) => void): () => void {
    return this.port.subscribe((nextHash) => listener(parseHashRoute(nextHash)));
  }
}
