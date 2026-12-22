import { useEffect, useRef, type ReactElement, type ReactNode } from "react";

export interface FullscreenModalProps {
  readonly open: boolean;
  readonly title: string;
  readonly subtitle?: string;
  readonly onClose: () => void;
  readonly children: ReactNode;
}

export interface KeyEventTarget {
  addEventListener(type: "keydown", listener: (event: KeyboardEvent) => void, capture?: boolean): void;
  removeEventListener(type: "keydown", listener: (event: KeyboardEvent) => void, capture?: boolean): void;
}

export interface FocusableElement {
  focus(): void;
}

export function attachFullscreenModalKeys(
  target: KeyEventTarget,
  container: FocusableElement | null,
  onClose: () => void,
): () => void {
  container?.focus();
  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.key !== "Escape" && event.key !== "Esc") return;
    event.preventDefault();
    event.stopPropagation();
    onClose();
  };
  target.addEventListener("keydown", onKeyDown, true);
  return () => target.removeEventListener("keydown", onKeyDown, true);
}

function FullscreenHeader({
  title,
  subtitle,
  onClose,
}: Pick<FullscreenModalProps, "title" | "subtitle" | "onClose">): ReactElement {
  return (
    <div className="fs-header">
      <span className="pill pill--muted desktop-only">Fullscreen</span>
      <div className="fs-title-wrap">
        <strong className="fs-title">{title}</strong>
        {subtitle && <span className="fs-subtitle">{subtitle}</span>}
      </div>
      <button type="button" className="expand-btn" onClick={onClose} aria-label="Exit fullscreen">
        ✕ Close <span className="desktop-only">(Esc)</span>
      </button>
    </div>
  );
}

export function FullscreenModal({
  open,
  title,
  subtitle,
  onClose,
  children,
}: FullscreenModalProps): ReactElement | null {
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    return attachFullscreenModalKeys(window, dialogRef.current, () => onCloseRef.current());
  }, [open]);

  if (!open) return null;
  return (
    <div ref={dialogRef} tabIndex={-1} className="fullscreen-modal open" role="dialog" aria-modal="true" aria-label={title} data-fullscreen-modal="1">
      <FullscreenHeader title={title} subtitle={subtitle} onClose={onClose} />
      <div className="fs-body">{children}</div>
    </div>
  );
}
