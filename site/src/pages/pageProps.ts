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
