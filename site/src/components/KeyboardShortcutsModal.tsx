import { useEffect, type ReactElement } from "react";

export interface KeyboardShortcutsModalProps {
  readonly open: boolean;
  readonly onClose: () => void;
}

const SHORTCUT_ITEMS: readonly (readonly [string, string])[] = [
  ["1", "Switch to Forecast view"],
  ["2", "Switch to Data view"],
  ["3", "Switch to Quality view"],
  ["4", "Switch to Ops view"],
  ["[ / ]", "Cycle Forecast horizon (1h / 1w / 1m)"],
  ["t", "Toggle Light / Dark theme"],
  ["?", "Open or close keyboard shortcuts"],
  ["Esc", "Close open modal, sheet, or inspector"],
];

export function KeyboardShortcutsModal({ open, onClose }: KeyboardShortcutsModalProps): ReactElement | null {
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
    <div
      className="overlay-backdrop open popover-mode"
      data-shortcuts-modal="1"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="sheet-panel" role="dialog" aria-modal="true" aria-label="Keyboard Shortcuts">
        <div className="sheet-handle" aria-hidden="true" />
        <div className="sheet-header">
          <div className="sheet-title">Keyboard Shortcuts</div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close shortcuts">
            ✕
          </button>
        </div>
        <div className="sheet-body">
          <div className="shortcuts-list">
            {SHORTCUT_ITEMS.map(([keyCombo, desc]) => (
              <div key={keyCombo} className="shortcut-row">
                <span>{desc}</span>
                <kbd className="kbd">{keyCombo}</kbd>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
