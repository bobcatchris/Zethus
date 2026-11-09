// What the engine takes of a model on this card (M1-038), in one sentence under the Length row.
//
// The Length row's chips and box follow the family's RATING (clipLength.ts: what the model was trained for), and that is not what a
// card can hold: a 16 GB card runs out of memory at a length that depends on the model, the clip's size, a LoRA and a last picture.
// The gateway already works that out the way it routes a job (`/api/v1/limits`, the `native` block: `routing.native_clip_limit`), so
// the hint is that answer in words: it never removes a chip, never clamps the box below the rating and never refuses a run. A clip
// longer than the answer still runs, on the older and slower route. Where the answer is LONGER than the rating the row reaches it
// (`nativeLimitSeconds` below, `extendEnvelope` in clipLength.ts): the 4-bit H3 checkpoints are rated 5 s and the engine takes 9 to 13 s.
//
// The answer is null (and the hint is absent) when no worker reports a card yet, the model renders a still, or the table has no entry
// for this machine, and it carries no number when the route sets no limit: a number beside a size reads as a ceiling.
import { boundedFetch, SMALL_READ_TIMEOUT_MS } from "@/lib/boundedFetch";
import { lengthLabel } from "@/lib/clipLength";

export interface NativeLimit {
  /** The longest count of the model's grid the engine takes, or null when it takes none or the route sets no limit. */
  max_frames: number | null;
  max_seconds: number | null;
  /** What stopped the next length: the range the receipts qualify, this card's memory, a LoRA the route does not take, or nothing. */
  limited_by: string;
  next_refusal?: string | null;
  /** The memory the engine was given for a run, MB, and where that figure came from: `live` (what the card has free now) or `rule` (a fixed cap). */
  cap_mb?: number | null;
  cap_source?: string | null;
  /** The longest clip the model's receipts reach, in seconds, when the card's free memory (not that range) is what sets the limit. */
  judged_seconds?: number | null;
}

/** What the answer is asked about: the size the run will have, the LoRAs it names and whether it has a last picture. */
export interface NativeLimitAsk {
  modelId: string;
  width: number;
  height: number;
  loras: number;
  lastFrame: boolean;
}

export function nativeLimitPath(ask: NativeLimitAsk): string {
  const query = new URLSearchParams({
    model_id: ask.modelId,
    width: String(Math.round(ask.width)),
    height: String(Math.round(ask.height)),
    adapters: String(Math.max(0, Math.floor(ask.loras))),
    last_frame: ask.lastFrame ? "1" : "0",
  });
  return `/api/v1/limits?${query.toString()}`;
}

/** The `native` block of a limits answer, or null when it is absent or is not what this reader knows. */
export function parseNativeLimit(body: unknown): NativeLimit | null {
  if (typeof body !== "object" || body === null) return null;
  const native = (body as { native?: unknown }).native;
  if (typeof native !== "object" || native === null) return null;
  const block = native as Record<string, unknown>;
  const frames = typeof block.max_frames === "number" && Number.isFinite(block.max_frames) ? block.max_frames : null;
  const seconds = typeof block.max_seconds === "number" && Number.isFinite(block.max_seconds) ? block.max_seconds : null;
  if (typeof block.limited_by !== "string") return null;
  const number = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);
  return {
    max_frames: frames,
    max_seconds: seconds,
    limited_by: block.limited_by,
    next_refusal: typeof block.next_refusal === "string" ? block.next_refusal : null,
    cap_mb: number(block.cap_mb),
    cap_source: typeof block.cap_source === "string" ? block.cap_source : null,
    judged_seconds: number(block.judged_seconds),
  };
}

/** One bounded read of the answer. Never throws; anything but a good answer is null (no hint). */
export async function readNativeLimit(ask: NativeLimitAsk): Promise<NativeLimit | null> {
  const read = await boundedFetch(nativeLimitPath(ask), { headers: { Accept: "application/json" } }, SMALL_READ_TIMEOUT_MS);
  if (read.kind !== "ok" || !read.res.ok) return null;
  try {
    return parseNativeLimit(await read.res.json());
  } catch {
    return null;
  }
}

/**
 * The longest clip the engine takes of this model at this size on this card, in seconds, when that is a real limit: the range the receipts qualify
 * (`ceiling`) or this card's memory (`card`). No answer, a route that sets no limit (`none`: `max_frames` is then only where the search stopped),
 * a route that takes no clip with these inputs (`adapters`) and a limit of no frames all give null, and the family's rating stands. It is the
 * count the engine takes over the grid's rate, not the rounded `max_seconds`, so the longest chip names the very count the engine takes (M1-038,
 * and owner msg-54: the Length row stopped at the rating, 5 s, where the engine takes 9 to 13 s of an H3 checkpoint).
 */
export function nativeLimitSeconds(limit: NativeLimit | null, fps: number): number | null {
  if (limit === null || !Number.isFinite(fps) || fps <= 0) return null;
  if (limit.limited_by !== "ceiling" && limit.limited_by !== "card") return null;
  if (limit.max_frames === null || limit.max_frames <= 0) return null;
  return limit.max_frames / fps;
}

/**
 * True when the clip the page is about to ask for runs on the older, slower route. This is the one line about length that stays on
 * the page (owner msg-60: a note stays only where it changes what a run costs; the sentence behind it sits under a "?"). It is the three
 * cases `describeNativeLimit` words: a LoRA or a last picture the route does not take (`adapters`), no clip of this model at this size
 * (a limit with no frames), and a length past the longest the engine takes. A route that sets no limit, and no answer yet, say nothing.
 */
export function lengthMovesToWorker(limit: NativeLimit | null, frames: number | null): boolean {
  if (limit === null || limit.limited_by === "none") return false;
  if (limit.limited_by === "adapters") return true;
  if (limit.max_frames === null || limit.max_seconds === null) return true;
  return frames !== null && frames > limit.max_frames;
}

function describeJob(ask: NativeLimitAsk): string {
  const parts = [`${Math.round(ask.width)} × ${Math.round(ask.height)}`];
  if (ask.loras > 0) parts.push(ask.loras === 1 ? "with a LoRA" : `with ${ask.loras} LoRAs`);
  if (ask.lastFrame) parts.push("and a last picture");
  return parts.join(" ");
}

/**
 * The hint in words, or null when there is nothing to say (no answer, or the route sets no limit). `ask` is what the answer was asked
 * about, so the sentence names the size it is for.
 */
export function describeNativeLimit(limit: NativeLimit | null, ask: NativeLimitAsk): string | null {
  if (limit === null) return null;
  const job = describeJob(ask);
  if (limit.limited_by === "adapters") {
    return `On this card a clip at ${job} runs on the older, slower route: ${limit.next_refusal ?? "the engine does not take this combination"}.`;
  }
  if (limit.limited_by === "none") return null;
  if (limit.max_frames === null || limit.max_seconds === null) {
    return `On this card the engine takes no clip of this model at ${job}; it runs on the older, slower route.`;
  }
  const live = limit.limited_by === "card" && limit.cap_source === "live" && limit.cap_mb != null && limit.cap_mb > 0;
  const because = live
    ? `the card has ${gbLabel(limit.cap_mb as number)} GB free for the engine right now, and the next length needs more`
    : limit.limited_by === "card"
      ? "the card's memory stops the next length"
      : limit.limited_by === "ceiling"
        ? "it is the longest clip checked so far"
        : "the next length is not taken";
  // a length past the receipts is an estimate from measured peaks: say so, so a number is never read as a tested one
  const estimated =
    live && limit.judged_seconds != null && limit.judged_seconds > 0 && limit.max_seconds > limit.judged_seconds
      ? ` Lengths over ${lengthLabel(limit.judged_seconds)} s are estimated from measured peaks and not yet tested.`
      : "";
  return (
    `On this card the engine takes up to ${lengthLabel(limit.max_seconds)} s (${limit.max_frames} frames) at ${job}: ${because}.${estimated} ` +
    "A longer clip still runs, on the older, slower route."
  );
}

/** "14.0": memory in GB with one decimal, the way the pill prints it. */
function gbLabel(mb: number): string {
  return (mb / 1024).toFixed(1);
}
