// The two reads and the write that make up a re-attach (Z-043, Z-300), in one place so the page-load sweep and
// the stage's "Ask again" cannot drift apart.
//
// `lib/reattach.ts` is the decision and touches nothing; this module is the only place that asks the gateway and
// writes the answer onto a shot. It re-reads and never re-dispatches: a shot whose fate is unknown may still be
// rendering on the core, and sending it again would be the one action that can make two jobs out of one.
import { readActiveJob, readJobRecord, setActiveJobLink } from "@/lib/gateway";
import { interruptedShots, planReattach, type ActiveJobRead, type ReattachPlan } from "@/lib/reattach";
import { useStudioStore, type StudioItem } from "@/store/useStudioStore";
import { useZethusStore } from "@/store/useZethusStore";

/** The shots a page load should ask the gateway about: the open session's and every saved one's. */
export function reattachCandidates(): StudioItem[] {
  const store = useStudioStore.getState();
  // a render can outlive "+ New", so the shots of the saved sessions are candidates too
  return [
    ...interruptedShots(store.items),
    ...store.sessions.flatMap((session) => interruptedShots(session.items)),
  ];
}

/**
 * Ask the gateway about one interrupted shot and apply what it says.
 *
 * `active` is the health read the page-load sweep has already made: the single-job lock is one fact for every
 * shot, so a sweep passes it in and a single retry lets the read happen here. Returns the plan, so a caller can
 * report what happened - and so a probe can read it without a browser.
 */
export async function reattachShot(item: StudioItem, active?: ActiveJobRead): Promise<ReattachPlan> {
  const activeRead = active ?? (await readActiveJob());
  const record = await readJobRecord(typeof item.jobId === "string" ? item.jobId : "");
  const plan = planReattach(item, { active: activeRead, record });
  if (plan.action === "leave") return plan;
  useStudioStore.getState().updateItem(plan.itemId, plan.patch);
  // the link tells the socket's telemetry and the terminal outcome which shot they belong to
  if (plan.action === "resume") setActiveJobLink({ jobId: plan.jobId, itemId: plan.itemId });
  // Z-346: the elapsed clock is pointed at this job, with no start yet - the first packet after the re-attach
  // stamps it. The page that submitted this job is gone, and the gateway keeps no start time for a running job
  // (`job_records.py` records terminal jobs only), so a re-attached clock cannot claim the job's whole duration;
  // it says "WATCHING" from the first packet it sees, which is the truth it has.
  if (plan.action === "resume") useZethusStore.getState().reattachJobClock(plan.jobId);
  return plan;
}
