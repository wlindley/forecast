import {
  useEffect,
  useRef,
  type KeyboardEvent,
  type PointerEvent,
  type ReactElement,
  type ReactNode,
} from "react";

export interface ScrubPlotSurfaceProps {
  readonly pointCount: number;
  readonly padLeft: number;
  readonly padRight: number;
  readonly viewBoxWidth: number;
  readonly activeIndex: number;
  readonly onScrubIndex: (index: number) => void;
  readonly onScrubLockChange?: (locked: boolean) => void;
  readonly ariaLabel?: string;
  readonly children: ReactNode;
}

export function computeScrubIndex(
  clientX: number,
  rectLeft: number,
  rectWidth: number,
  padLeft: number,
  padRight: number,
  viewBoxWidth: number,
  pointCount: number,
): number {
  if (pointCount <= 1 || rectWidth <= 0 || viewBoxWidth <= 0) return 0;
  const vbX = ((clientX - rectLeft) / rectWidth) * viewBoxWidth;
  const plotW = Math.max(1, viewBoxWidth - padLeft - padRight);
  const clamped = Math.max(0, Math.min(1, (vbX - padLeft) / plotW));
  return Math.round(clamped * (pointCount - 1));
}

export function ScrubPlotSurface({
  pointCount,
  padLeft,
  padRight,
  viewBoxWidth,
  activeIndex,
  onScrubIndex,
  onScrubLockChange,
  ariaLabel = "Interactive chart scrub surface",
  children,
}: ScrubPlotSurfaceProps): ReactElement {
  const lockedRef = useRef(false);
  const maxIndex = Math.max(0, pointCount - 1);
  const clampedIndex = Math.max(0, Math.min(maxIndex, activeIndex));

  useEffect(() => {
    return () => {
      if (lockedRef.current) {
        lockedRef.current = false;
        onScrubLockChange?.(false);
      }
    };
  }, [onScrubLockChange]);

  const emitIndex = (event: PointerEvent<HTMLDivElement>): void => {
    const rect = event.currentTarget.getBoundingClientRect();
    const next = computeScrubIndex(
      event.clientX,
      rect.left,
      rect.width,
      padLeft,
      padRight,
      viewBoxWidth,
      pointCount,
    );
    onScrubIndex(next);
  };

  const setLocked = (next: boolean): void => {
    if (lockedRef.current === next) return;
    lockedRef.current = next;
    onScrubLockChange?.(next);
  };

  const handlePointerDown = (event: PointerEvent<HTMLDivElement>): void => {
    event.currentTarget.setPointerCapture?.(event.pointerId);
    setLocked(true);
    emitIndex(event);
  };

  const handlePointerMove = (event: PointerEvent<HTMLDivElement>): void => {
    if (event.pointerType === "mouse" || lockedRef.current) emitIndex(event);
  };

  const handlePointerEnd = (event: PointerEvent<HTMLDivElement>): void => {
    if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
      event.currentTarget.releasePointerCapture?.(event.pointerId);
    }
    setLocked(false);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (pointCount <= 1) return;
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      onScrubIndex(Math.max(0, clampedIndex - 1));
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      onScrubIndex(Math.min(maxIndex, clampedIndex + 1));
    } else if (event.key === "Home") {
      event.preventDefault();
      onScrubIndex(0);
    } else if (event.key === "End") {
      event.preventDefault();
      onScrubIndex(maxIndex);
    }
  };

  return (
    <div
      className="plot-area"
      role="slider"
      tabIndex={0}
      aria-label={ariaLabel}
      aria-valuemin={0}
      aria-valuemax={maxIndex}
      aria-valuenow={clampedIndex}
      data-scrub-surface="1"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerEnd}
      onPointerCancel={handlePointerEnd}
      onKeyDown={handleKeyDown}
    >
      {children}
    </div>
  );
}
