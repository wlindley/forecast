import { useEffect, type ReactElement, type ReactNode } from "react";

export interface InspectorShellProps {
  readonly title: string;
  readonly badge?: ReactElement | null;
  readonly mobileOpen: boolean;
  readonly onCloseMobile: () => void;
  readonly children: ReactNode;
}

export function InspectorShell({
  title,
  badge = null,
  mobileOpen,
  onCloseMobile,
  children,
}: InspectorShellProps): ReactElement {
  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") onCloseMobile();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen, onCloseMobile]);

  return (
    <>
      <aside className="split-inspector" aria-label={title}>
        <div className="card-header">
          <div className="card-title">{title}</div>
          {badge}
        </div>
        <div className="sheet-body">{children}</div>
      </aside>
      {mobileOpen && (
        <div
          className="overlay-backdrop open inspector-mobile-backdrop"
          data-inspector-backdrop="1"
          onClick={(e) => {
            if (e.target === e.currentTarget) onCloseMobile();
          }}
        >
          <div className="sheet-panel" role="dialog" aria-modal="true" aria-label={title}>
            <div className="sheet-handle" aria-hidden="true" />
            <div className="sheet-header">
              <div className="sheet-title">
                <span>{title}</span>
                {badge}
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={onCloseMobile}
                aria-label={`Close ${title}`}
              >
                ✕
              </button>
            </div>
            <div className="sheet-body">{children}</div>
          </div>
        </div>
      )}
    </>
  );
}
