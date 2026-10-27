// Stopping a render.
//
// The gateway already knows how to stop a job (`POST /api/v1/cancel`, and `{"cmd": "cancel"}` on the
// live socket); what was missing was the studio's side of it: which shot to stop, what the shot looks
// like once it is stopped, and what to say when the gateway does not take the request. That is here, so
// the inspector's primary button and the Stop chip on the stage behave the same way and the rules can
// be probed without a browser (tools/ops/probe_stop.mjs).
//
// A stopped shot keeps its id and prompt, so Regenerate runs it again, and it keeps the picture it had
// before (a Regenerate cut short leaves the previous render in place).
import { clearActiveJobLink, dispatchCancel, getActiveJobLink } from "@/lib/gateway";
import { useStudioStore, type StudioItem } from "@/store/useStudioStore";

/** The gateway did not take the stop request: the job is still running and the shot says so. */
export const STOP_REFUSED_NOTE = "The engine did not take the stop request. This shot is still rendering.";

/** What the primary button of the inspector says while a render runs. */
export const STOP_LABEL = "Stop Generation";

/** What the stage's corner chip says while a render runs. */
export const STOP_CHIP_LABEL = "Stop";

/** A shot can be stopped while it is rendering and the gateway holds a job for it. */
export function isStoppable(item: StudioItem | null | undefined): boolean {
  return !!item && item.status === "generating";
}

/**
 * The shot a stop request belongs to. The job the gateway accepted comes first (its render may have
 * been started in a session that is no longer on the stage); with no link the first shot still
 * rendering on the stage is stopped. Null when nothing is rendering.
 */
export function stopTarget(
  items: readonly StudioItem[],
  linkedItemId: string | null | undefined
): StudioItem | null {
  if (linkedItemId) {
    const linked = items.find((item) => item.id === linkedItemId);
    if (isStoppable(linked)) return linked ?? null;
  }
  return items.find(isStoppable) ?? null;
}

/** The item id a Stop control acts on, or null when the control should not be shown. */
export function stopTargetId(
  items: readonly StudioItem[],
  linkedItemId: string | null | undefined
): string | null {
  return stopTarget(items, linkedItemId)?.id ?? null;
}

/** The patch that stops a shot: no more progress on it, its previous picture kept, no error face. */
export function cancelledPatch(item: StudioItem): Partial<StudioItem> {
  return {
    status: "cancelled",
    failure: undefined,
    step: undefined,
    totalSteps: undefined,
    // a Regenerate stops on the picture it was replacing, not on an empty card
    url: item.url,
    thumbnailUrl: item.thumbnailUrl,
  };
}

/**
 * Stop one shot: flag it at once (the develop animation stops with the status), ask the gateway to
 * stop its job, and put the shot back to rendering with an explanation when the gateway refuses.
 * Returns whether the job was stopped. Never throws: a gateway that is gone is a refusal.
 */
export async function stopGeneration(itemId?: string): Promise<boolean> {
  const store = useStudioStore.getState();
  const link = getActiveJobLink();
  const target = itemId ? store.itemById(itemId) : stopTarget(store.items, link?.itemId ?? null);
  if (!isStoppable(target)) return false;
  const shot = target as StudioItem;
  const before = { status: shot.status, step: shot.step, totalSteps: shot.totalSteps };
  store.updateItem(shot.id, cancelledPatch(shot));

  // the job id belongs to the shot that was dispatched; a shot with no link has no job to name
  const jobId = link !== null && link.itemId === shot.id ? link.jobId : null;
  const ok = jobId === null ? true : await dispatchCancel(jobId).then((taken) => {
    if (taken) clearActiveJobLink();
    return taken;
  });

  if (!ok) {
    useStudioStore.getState().updateItem(shot.id, {
      ...before,
      status: "generating",
      failure: STOP_REFUSED_NOTE,
    });
  }
  return ok;
}
