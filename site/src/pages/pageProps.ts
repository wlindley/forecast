/**
 * Shared immutable prop contract for every pluggable status page.
 *
 * User docs:
 *   Implement `(props: PageProps) => ReactElement` and register it with
 *   `PageRegistry` in `pages/registry.ts` to add a new section view.
 *
 * Maintainer docs:
 *   Depends only on `../data/types`. Extracted from `registry.ts` to keep the
 *   module graph strictly acyclic (`registry -> pages -> pageProps`).
 */
import type { ReactElement } from "react";
import type { ManifestEntry, SectionSnapshot, SiteManifest } from "../data/types";

export interface PageProps {
  readonly manifest: SiteManifest;
  readonly entry: ManifestEntry;
  readonly snapshot: SectionSnapshot | null;
  readonly onNavigate: (sectionId: string) => void;
  readonly timeZone?: string;
}

export type PageComponent = (props: PageProps) => ReactElement;

export interface PageDefinition {
  readonly sectionId: string;
  readonly Component: PageComponent;
}
