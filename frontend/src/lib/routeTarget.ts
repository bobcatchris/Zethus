import type { ActiveJobLink } from "@/lib/gateway";

/**
 * Which shot a routing decision (route_selected) belongs to while a job runs. The decision names its job; it belongs to the
 * shot dispatched for that job. A decision for another job (a stale tail, a second tab, the previous job's late event) is
 * dropped: it is never given to whichever shot happens to be generating. A decision with no job id (an older gateway) goes
 * to the active job's shot, or to the first generating shot when no job is linked. Pure: App.tsx's route effect calls it,
 * and tools/ops/probe_route_target_guard.mjs pins it.
 */
export function routeTargetId(
  announcedJobId: string,
  link: ActiveJobLink | null,
  items: readonly { id: string; status: string }[]
): string | null {
  if (announcedJobId !== "" && (link === null || announcedJobId !== link.jobId)) return null;
  if (link !== null) return link.itemId;
  return items.find((i) => i.status === "generating")?.id ?? null;
}
