import { useEffect, type ReactElement, type ReactNode } from "react";

export interface FullscreenModalProps {
  readonly open: boolean;
  readonly title: string;
  readonly subtitle?: string;
  readonly onClose: () => void;
  readonly children: ReactNode;
}

export function FullscreenModal({
  open,
  title,
  subtitle,
  onClose,
  children,
}: FullscreenModalProps): ReactElement | null {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="fullscreen-modal open" role="dialog" aria-modal="true" aria-label={title} data-fullscreen-modal="1">
      <div className="fs-header">
        <div className="fs-title-wrap">
          <span className="pill pill--accent">Fullscreen</span>
          <strong className="fs-title">{title}</strong>
          {subtitle && <span className="fs-subtitle">{subtitle}</span>}
        </div>
        <button type="button" className="expand-btn" onClick={onClose} aria-label="Exit fullscreen">
          ✕ Close (Esc)
        </button>
      </div>
      <div className="fs-body">{children}</div>
    </div>
  );
}
