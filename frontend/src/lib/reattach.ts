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
import { readCoreDisconnect } from "@/lib/coreDisconnect";
import type { StudioItem } from "@/store/useStudioStore";

/** How a gateway job record reads. "unknown" means the gateway does not know this job. */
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
  /** The gateway's code for a failed job (`NATIVE_CORE_DISCONNECTED` when the core dropped it); absent otherwise. */
  code?: string;
  video_url?: string;
  image_url?: string;
  codec?: string;
  width?: number;
  height?: number;
  result?: Record<string, unknown>;
}

/**
 * What a bounded read of the gateway can say (Z-300, Argon msg-128 section 3).
 *
 * Three outcomes a caller can tell apart: an answer that names a job, an answer that says there is none, and no
 * answer at all. The third is **not** the second. A gateway that accepts and never answers has told us nothing,
 * and a bound that maps that silence to `null` - which is what this read did when Z-300 first bounded it - turns
 * "nobody knows" into "there is no interrupted render": the shot keeps the sentence the page wrote when it closed
 * and the user is told their render is gone by a read that never happened. An unanswered read is not an answer.
 */
export type ActiveJobRead =
  | { kind: "job"; jobId: string }
  | { kind: "none" }
  | { kind: "unknown"; why: string };

/** The same three outcomes for one job's record: a record, no such job, or no answer. */
export type JobRecordRead =
  | { kind: "record"; record: JobRecord }
  | { kind: "none" }
  | { kind: "unknown"; why: string };

/** The two reads a re-attach needs, kept together so a plan cannot be made from half an answer by accident. */
export interface GatewayAnswer {
  /** `GET /api/v1/system/health` - which job holds the single-job lock. */
  active: ActiveJobRead;
  /** `GET /api/v1/jobs/<id>` - how this shot's job ended, or that the gateway has no record of it. */
  record: JobRecordRead;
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
 *
 * A shot whose re-attach went unanswered counts too (Z-300): its fate is still unknown, so the next page load -
 * and the shot's own "Ask again" - must ask rather than treat the sentence as a verdict.
 */
export function isInterrupted(item: StudioItem): boolean {
  return (
    item.status === "error" &&
    (item.failure === INTERRUPTED_NOTE || item.failureKind === "reattach_unknown") &&
    typeof item.jobId === "string" &&
    item.jobId.length > 0
  );
}

/** The shots of these sessions a page load should ask the gateway about. */
export function interruptedShots(items: readonly StudioItem[]): StudioItem[] {
  return items.filter(isInterrupted);
}

export type ReattachAction = "resume" | "complete" | "cancel" | "fail" | "unanswered" | "leave";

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

/** What the two reads establish about one job, and where that came from. */
interface Resolution {
  state: Exclude<JobState, "unknown"> | "unanswered" | "absent";
  /** Which read decided, for the receipt line. */
  source: string;
  /** The sentence for the fourth state; empty for every other one. */
  why: string;
}

/**
 * What became of this job, from the two answers - and the one place where "no answer" is kept apart from "no
 * such job" (Z-300). The record decides first because it outlives the single-job lock; `active_job_id` is the
 * fallback for a job the gateway is running but has no record of yet.
 */
function resolveAnswer(answer: GatewayAnswer, jobId: string): Resolution {
  if (answer.record.kind === "record") {
    const state = jobStateOf(answer.record.record);
    if (state !== "unknown") return { state, source: "the job record", why: "" };
    // A record in a status this build does not know decides nothing by itself: the lock below still may.
  }
  if (answer.active.kind === "job" && answer.active.jobId === jobId) {
    return { state: "running", source: "active_job_id", why: "" };
  }
  if (answer.record.kind === "record") {
    // An unrecognised status, and the lock is not this job's: there is nothing to act on, and nothing to claim either.
    return { state: "absent", source: "a job record whose status this build does not know", why: "" };
  }
  // Neither read established anything. The record is asked first: it is the better witness, so its silence is
  // the more informative one.
  if (answer.record.kind === "unknown") {
    return { state: "unanswered", source: "the job record", why: answer.record.why };
  }
  if (answer.active.kind === "unknown") {
    return { state: "unanswered", source: "health", why: answer.active.why };
  }
  // Both answered, and neither answer concerns this shot: no record, and no job of ours holding the lock.
  return { state: "absent", source: "the gateway", why: "" };
}

/**
 * What a page load should do with one interrupted shot, given what the gateway answered about the active job and
 * about this job's record.
 *
 * The record is the better witness (it still answers after the single-job lock is released), so it decides
 * whenever it has an opinion; `/api/v1/system/health`'s `active_job_id` is the fallback for a gateway that has
 * the job running but no record yet. Nothing is guessed.
 *
 * The fourth state (Z-300, Argon msg-128 section 3). "The gateway answered that it has no record of this job" and
 * "the gateway did not answer" used to be the same `null`, so a hung read wrote nothing and the shot kept the
 * sentence the closed page had left on it - which reads as a verdict. They are now separate outcomes: an answered
 * nothing leaves the shot alone with its note, and an unanswered read puts the criterion-6 sentence on the shot
 * (`action: "unanswered"`), which the stage answers with a re-read and never with a re-dispatch.
 */
export function planReattach(item: StudioItem, answer: GatewayAnswer): ReattachPlan {
  const jobId = typeof item.jobId === "string" ? item.jobId : "";
  const base = { itemId: item.id, jobId };
  if (!isInterrupted(item)) {
    return { ...base, action: "leave", patch: {}, note: "not a shot the page left behind" };
  }

  const { state, source, why } = resolveAnswer(answer, jobId);
  const record = answer.record.kind === "record" ? answer.record.record : null;
  // Z-812: a failed record the gateway coded as a dropped core (or whose words say so) comes back as one, the way the
  // live event reads it, so the banner and Retry Shot survive a reload. A refusal is never read for it.
  const disconnect = state === "failed" ? readCoreDisconnect(record) : null;

  switch (state) {
    case "running":
      return {
        ...base,
        action: "resume",
        // `failure` goes: the shot is not a failure any more, it is the render this page came back to
        patch: { status: "generating", failure: undefined, failureKind: undefined },
        note: `still running per ${source}: re-attached`,
      };
    case "completed": {
      const artifact = artifactOf(record ?? {});
      if (artifact.url === null) {
        return { ...base, action: "leave", patch: {}, note: "completed, but the record carries no file" };
      }
      // The job's own report of how it ran survives in the record even when the page never saw the socket
      // (Z-119 / Z-122): a shot that finished while the tab was away still reopens with its receipt.
      const provenance = readProvenance(record);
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
          failureKind: undefined,
          ...(provenance ?? {}),
        },
        note: `finished while the page was away per ${source}: completed`,
      };
    }
    case "cancelled":
      return {
        ...base,
        action: "cancel",
        patch: { status: "cancelled", failure: undefined, failureKind: undefined },
        note: "was stopped",
      };
    case "failed":
    case "rejected":
      return {
        ...base,
        action: "fail",
        patch: {
          status: "error",
          failure:
            (typeof record?.error === "string" && record.error.trim()) ||
            (typeof record?.reason === "string" && record.reason.trim()) ||
            (disconnect !== null ? disconnect.message : "") ||
            (state === "rejected" ? "The gateway refused this job." : "The render failed."),
          failureKind: disconnect !== null ? "core_disconnect" : undefined,
        },
        note: `ended as ${state} per ${source}`,
      };
    case "unanswered":
      // Nothing is known, so nothing is claimed: the shot keeps its job id and says which read failed and after
      // how long. `failureKind` is what makes the next page load ask again instead of reading the sentence as an
      // outcome, and what the stage's "Ask again" hangs off - a re-read, never a re-dispatch.
      return {
        ...base,
        action: "unanswered",
        patch: {
          status: "error",
          failure: `${why} Whether this shot finished is unknown, so nothing here was changed.`,
          failureKind: "reattach_unknown",
        },
        note: `the gateway did not answer about this job (${source}): nothing changed`,
      };
    default:
      return {
        ...base,
        action: "leave",
        patch: {},
        note:
          source === "a job record whose status this build does not know"
            ? "the gateway's record is in a state this build does not know: nothing changed"
            : `the gateway answered that it has no record of this job (${source})`,
      };
  }
}
