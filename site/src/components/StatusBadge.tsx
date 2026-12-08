/**
 * Reusable status indicator pill for `ok | stale | pending | error`.
 *
 * User docs:
 *   Render `<StatusBadge status={entry.status} />` anywhere a section health
 *   state is displayed.
 *
 * Maintainer docs:
 *   Depends only on `../data/types`. Visual styles are defined in `styles.css`
 *   under `.badge` and `.badge--<status>`.
 */
import type { ReactElement } from "react";
import type { SectionStatus } from "../data/types";

const STATUS_LABELS: Readonly<Record<SectionStatus, string>> = {
  ok: "OK",
  stale: "Stale",
  pending: "Pending",
  error: "Error",
};

export function StatusBadge({ status }: { readonly status: SectionStatus }): ReactElement {
  return <span className={`badge badge--${status}`}>{STATUS_LABELS[status]}</span>;
}
