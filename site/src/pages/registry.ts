import { DataPage } from "./DataPage";
import { ForecastPage } from "./ForecastPage";
import { OpsPage } from "./OpsPage";
import { QualityPage } from "./QualityPage";
import type { ViewPageComponent, ViewPageDefinition } from "./pageProps";
import { DEFAULT_VIEW_ID, type ViewId } from "../state/viewRoutes";

export class DuplicatePageError extends Error {
  constructor(sectionId: string) {
    super(`Duplicate page registration for sectionId: ${sectionId}`);
    this.name = "DuplicatePageError";
  }
}

export class ViewRegistry {
  private readonly views = new Map<ViewId, ViewPageComponent>();
  private readonly fallback: ViewPageComponent;

  constructor(
    definitions: readonly ViewPageDefinition[] = [],
    fallback: ViewPageComponent = ForecastPage,
  ) {
    this.fallback = fallback;
    for (const def of definitions) this.register(def);
  }

  register(definition: ViewPageDefinition): void {
    if (this.views.has(definition.viewId)) {
      throw new DuplicatePageError(definition.viewId);
    }
    this.views.set(definition.viewId, definition.Component);
  }

  resolve(viewId: ViewId): ViewPageComponent {
    return this.views.get(viewId) ?? this.views.get(DEFAULT_VIEW_ID) ?? this.fallback;
  }

  registeredIds(): readonly ViewId[] {
    return [...this.views.keys()];
  }
}

export function createDefaultViewRegistry(): ViewRegistry {
  return new ViewRegistry([
    { viewId: "forecast", Component: ForecastPage },
    { viewId: "data", Component: DataPage },
    { viewId: "quality", Component: QualityPage },
    { viewId: "ops", Component: OpsPage },
  ]);
}
