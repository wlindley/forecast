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
