import type { ReactElement } from "react";
import type { SectionSnapshot, SiteManifest } from "../data/types";
import type { SystemHealthSummary } from "../state/triage";
import type { ViewId } from "../state/viewRoutes";

export interface ViewPageProps {
  readonly manifest: SiteManifest;
  readonly sections: Readonly<Record<string, SectionSnapshot>>;
  readonly traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>;
  readonly health: SystemHealthSummary;
  readonly query: Readonly<Record<string, string>>;
  readonly nowMs: number;
  readonly timeZone?: string;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
  readonly onQueryChange: (patch: Readonly<Record<string, string | null>>) => void;
  readonly onLoadCompanion: (sectionId: string, dataPath: string) => void;
  readonly onLoadTrace: (tracePath: string) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
}

export type ViewPageComponent = (props: ViewPageProps) => ReactElement;

export interface ViewPageDefinition {
  readonly viewId: ViewId;
  readonly Component: ViewPageComponent;
}
