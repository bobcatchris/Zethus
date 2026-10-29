/**
 * Re-attaching to a render that outlived the page (Z-043).
 *
 * A reload used to be the end of a shot: `lib/sessions.ts` writes anything still rendering as failed with
 * `INTERRUPTED_NOTE`, and the next page load had no way to tell a job that really died from one the worker was
 * still running. The file then appeared in All Media while the stage said it never finished.
 *
 * A shot now carries the gateway job id it was dispatched under (`StudioItem.jobId`), so a page load can ask
 * the gateway what became of it: `/api/v1/system/health` says which job holds the single-job lock, and
 * `/api/v1/jobs/<id>` says how a job ended even after the lock is released. This module is the decision alone
 * (no store, no fetch) so the rules can be probed without a browser.
 */
import { INTERRUPTED_NOTE } from "@/lib/sessions";
import { readProvenance } from "@/lib/engineProvenance";
import type { StudioItem } from "@/store/useStudioStore";

/** How a gateway job record reads. "unknown" means the gateway does not know this job (or did not answer). */
export type JobState = "running" | "completed" | "cancelled" | "failed" | "rejected" | "unknown";

/**
 * What `GET /api/v1/jobs/<id>` returns (backend/app/ws/telemetry.py `_record`): the lifecycle status, and for a
 * finished job its result — the artifact fields are lifted to the top level as well as kept under `result`.
 */
export interface JobRecord {
  job_id?: string;
  status?: string;
  event?: string;
  error?: string;
  reason?: string;
  video_url?: string;
  image_url?: string;
  codec?: string;
  width?: number;
  height?: number;
  result?: Record<string, unknown>;
}

const STATUS_STATES: Record<string, JobState> = {
  running: "running",
  queued: "running",
  started: "running",
  completed: "completed",
  complete: "completed",
  done: "completed",
  cancelled: "cancelled",
  canceled: "cancelled",
  failed: "failed",
  rejected: "rejected",
};

const EVENT_STATES: Record<string, JobState> = {
  job_started: "running",
  step_progress: "running",
  job_completed: "completed",
  job_cancelled: "cancelled",
  job_failed: "failed",
  job_rejected: "rejected",
};

/** How a job record reads; "unknown" for a record the gateway does not have. */
export function jobStateOf(job: JobRecord | null | undefined): JobState {
  if (!job) return "unknown";
  const status = typeof job.status === "string" ? job.status.toLowerCase() : "";
  const byStatus = STATUS_STATES[status];
  if (byStatus !== undefined) return byStatus;
  const event = typeof job.event === "string" ? job.event : "";
  return EVENT_STATES[event] ?? "unknown";
}

/**
 * A shot the page left behind: it reads as failed only because the page went away (the note `sessions.ts`
 * writes), and it knows the job it was waiting for. A shot that failed for a real reason, or one stored before
 * job ids were kept, is left alone — there is nothing to re-attach to.
 */
export function isInterrupted(item: StudioItem): boolean {
  return (
    item.status === "error" &&
    item.failure === INTERRUPTED_NOTE &&
    typeof item.jobId === "string" &&
    item.jobId.length > 0
  );
}

/** The shots of these sessions a page load should ask the gateway about. */
export function interruptedShots(items: readonly StudioItem[]): StudioItem[] {
  return items.filter(isInterrupted);
}

export type ReattachAction = "resume" | "complete" | "cancel" | "fail" | "leave";

export interface ReattachPlan {
  itemId: string;
  jobId: string;
  action: ReattachAction;
  /** What to write on the shot; empty for "leave". */
  patch: Partial<StudioItem>;
  /** One line for the receipt: what the gateway said and what was done about it. */
  note: string;
}

function artifactOf(job: JobRecord): { url: string | null; image: boolean; width?: number; height?: number } {
  const result = (job.result ?? {}) as Record<string, unknown>;
  const text = (value: unknown): string | null =>
    typeof value === "string" && value.length > 0 ? value : null;
  const video = text(job.video_url) ?? text(result.video_url);
  const image = text(job.image_url) ?? text(result.image_url);
  const codec = (text(job.codec) ?? text(result.codec) ?? "").toLowerCase();
  const width = typeof result.width === "number" ? result.width : job.width;
  const height = typeof result.height === "number" ? result.height : job.height;
  return {
    url: video ?? image,
    image: codec === "png" || (video === null && image !== null),
    ...(typeof width === "number" && typeof height === "number" ? { width, height } : {}),
  };
}

/**
 * What a page load should do with one interrupted shot, given the gateway's active job and that job's record.
 *
 * The record is the better witness (it still answers after the single-job lock is released), so it decides
 * whenever it has an opinion; `/api/v1/system/health`'s `active_job_id` is the fallback for a gateway that has
 * the job running but no record yet. Nothing is guessed: an unreachable gateway or an unknown job leaves the
 * shot exactly as the reload found it.
 */
export function planReattach(
  item: StudioItem,
  gateway: { activeJobId: string | null; job: JobRecord | null }
): ReattachPlan {
  const jobId = typeof item.jobId === "string" ? item.jobId : "";
  const base = { itemId: item.id, jobId };
  if (!isInterrupted(item)) {
    return { ...base, action: "leave", patch: {}, note: "not a shot the page left behind" };
  }

  const fromRecord = jobStateOf(gateway.job);
  const holdsTheLock = gateway.activeJobId !== null && gateway.activeJobId === jobId;
  const state: JobState = fromRecord !== "unknown" ? fromRecord : holdsTheLock ? "running" : "unknown";
  const source = fromRecord !== "unknown" ? "the job record" : holdsTheLock ? "active_job_id" : "nothing";

  switch (state) {
    case "running":
      return {
        ...base,
        action: "resume",
        // `failure` goes: the shot is not a failure any more, it is the render this page came back to
        patch: { status: "generating", failure: undefined },
        note: `still running per ${source}: re-attached`,
      };
    case "completed": {
      const artifact = artifactOf(gateway.job ?? {});
      if (artifact.url === null) {
        return { ...base, action: "leave", patch: {}, note: "completed, but the record carries no file" };
      }
      // The job's own report of how it ran survives in the record even when the page never saw the socket
      // (Z-119 / Z-122): a shot that finished while the tab was away still reopens with its receipt.
      const provenance = readProvenance(gateway.job);
      return {
        ...base,
        action: "complete",
        patch: {
          status: "completed",
          url: artifact.url,
          thumbnailUrl: artifact.url,
          ...(artifact.image ? { type: "image" as const } : {}),
          ...(artifact.width !== undefined && artifact.height !== undefined
            ? { width: artifact.width, height: artifact.height }
            : {}),
          failure: undefined,
          ...(provenance ?? {}),
        },
        note: `finished while the page was away per ${source}: completed`,
      };
    }
    case "cancelled":
      return { ...base, action: "cancel", patch: { status: "cancelled", failure: undefined }, note: "was stopped" };
    case "failed":
    case "rejected":
      return {
        ...base,
        action: "fail",
        patch: {
          status: "error",
          failure:
            (typeof gateway.job?.error === "string" && gateway.job.error.trim()) ||
            (typeof gateway.job?.reason === "string" && gateway.job.reason.trim()) ||
            (state === "rejected" ? "The gateway refused this job." : "The render failed."),
        },
        note: `ended as ${state} per ${source}`,
      };
    default:
      return { ...base, action: "leave", patch: {}, note: `the gateway knows nothing about this job (${source})` };
  }
}
