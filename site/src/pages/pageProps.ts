import type { ReactElement } from "react";
import type { ManifestEntry, SectionSnapshot, SiteManifest } from "../data/types";

export interface PageProps {
  readonly manifest: SiteManifest;
  readonly entry: ManifestEntry;
  readonly snapshot: SectionSnapshot | null;
  readonly onNavigate: (sectionId: string) => void;
  readonly timeZone?: string;
  readonly query?: Readonly<Record<string, string>>;
  readonly onQueryChange?: (nextQuery: Readonly<Record<string, string>>) => void;
  readonly sections?: Readonly<Record<string, SectionSnapshot>>;
  readonly onLoadCompanion?: (sectionId: string, dataPath: string) => void;
  readonly traces?: Readonly<Record<string, Readonly<Record<string, unknown>>>>;
  readonly onLoadTrace?: (tracePath: string) => void;
}

export type PageComponent = (props: PageProps) => ReactElement;

export interface PageDefinition {
  readonly sectionId: string;
  readonly Component: PageComponent;
}
