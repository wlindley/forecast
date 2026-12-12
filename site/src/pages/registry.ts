/**
 * Pluggable page registry mapping `sectionId` slugs to React page components.
 *
 * User docs:
 *   Future issues add one `register({ sectionId, Component })` call inside
 *   `createDefaultPageRegistry()` to plug in a dedicated dashboard view.
 *   Unregistered sections fall back gracefully to `SectionPlaceholderPage`.
 *
 * Maintainer docs:
 *   Depends on `./pageProps`, `./OverviewPage`, and `./SectionPlaceholderPage`.
 */
import { ActiveModelPage } from "./ActiveModelPage";
import { CodeQualityPage } from "./CodeQualityPage";
import { CodeReviewPage } from "./CodeReviewPage";
import { ModelsPage } from "./ModelsPage";
import { OpsHarnessPage } from "./OpsHarnessPage";
import { OverviewPage } from "./OverviewPage";
import { PipelineHealthPage } from "./PipelineHealthPage";
import type { PageComponent, PageDefinition } from "./pageProps";
import { SectionPlaceholderPage } from "./SectionPlaceholderPage";

export class DuplicatePageError extends Error {
  constructor(sectionId: string) {
    super(`Duplicate page registration for sectionId: ${sectionId}`);
    this.name = "DuplicatePageError";
  }
}

export class PageRegistry {
  private readonly pages = new Map<string, PageComponent>();
  private readonly fallback: PageComponent;

  constructor(
    definitions: readonly PageDefinition[] = [],
    fallback: PageComponent = SectionPlaceholderPage,
  ) {
    this.fallback = fallback;
    for (const def of definitions) this.register(def);
  }

  register(definition: PageDefinition): void {
    if (this.pages.has(definition.sectionId)) {
      throw new DuplicatePageError(definition.sectionId);
    }
    this.pages.set(definition.sectionId, definition.Component);
  }

  resolve(sectionId: string): PageComponent {
    return this.pages.get(sectionId) ?? this.fallback;
  }

  registeredIds(): readonly string[] {
    return [...this.pages.keys()];
  }
}

export function createDefaultPageRegistry(): PageRegistry {
  return new PageRegistry([
    { sectionId: "overview", Component: OverviewPage },
    { sectionId: "active_model", Component: ActiveModelPage },
    { sectionId: "models", Component: ModelsPage },
    { sectionId: "pipeline_health", Component: PipelineHealthPage },
    { sectionId: "code_quality", Component: CodeQualityPage },
    { sectionId: "code_review", Component: CodeReviewPage },
    { sectionId: "ops_harness", Component: OpsHarnessPage },
  ]);
}
