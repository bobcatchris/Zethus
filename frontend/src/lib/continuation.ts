// Z-646 Studio half (M458): the continue fields the Studio may send, and the refusals the gateway would give, decided
// here first so the Studio never sends a continuation the gateway refuses (a silent drop is refused, not hidden).
//
// The gateway's rules are `check_continuation` in backend/app/main.py (Z-646, landed at 0b058950): one source at a time; a video family on the wired set; H3 takes a continuation only without a start image,
// because its engine drops the continuation when a first frame is set; truncate needs a source; a path must name a
// file under the outputs folder. The wired set below mirrors `CONTINUE_WIRED_FAMILIES` (`("h3_", "ltx", "sulphur", "wan22")`,
// main.py:1738, the fold's widening). The list moves with the backend constant; probe_continuation_studio pins the equality.

/** The family-name prefixes that have a continuation leg (mirrors CONTINUE_WIRED_FAMILIES in the gateway). */
export const CONTINUE_WIRED_PREFIXES: readonly string[] = ["h3_", "ltx", "sulphur", "wan22"];

/**
 * What the Animate deck asks for: none, an uploaded video (base64 or data URL), a chosen video path under the outputs
 * folder (a reel clip's URL counts), or the newest video there. The gateway takes one source at a time (Z-646).
 */
export type ContinuationSource = "none" | "upload" | "path" | "last";

export interface ContinuationChoice {
  source: ContinuationSource;
  /** The uploaded video as a data URL; read only when `source` is "upload". */
  uploadData?: string | null;
  /** The chosen video's outputs path or `/outputs/...` URL; read only when `source` is "path". */
  videoPath?: string | null;
  /** Keep the first N frames (N above 0) or drop the last |N| (N below 0); 0 keeps all. Read only with a source. */
  truncate?: number;
}

/** The fields the gateway body carries. A field is present only when it differs from the gateway's default. */
export interface ContinuationFields {
  continue_video_b64?: string;
  continue_video_path?: string;
  continue_last_video?: boolean;
  continue_truncate?: number;
}

/** True when the family has a continuation leg on the gateway. */
export function continueWired(family: string | null | undefined): boolean {
  return family !== null && family !== undefined && CONTINUE_WIRED_PREFIXES.some((p) => family.startsWith(p));
}

/**
 * The gateway's refusal for this choice, in its own words, or null when the request may be sent.
 * `hasStartImage` is the run's first frame (the rack's or the stage's still): H3 refuses a continuation beside one.
 */
export function continuationRefusal(
  choice: ContinuationChoice,
  family: string | null | undefined,
  hasStartImage: boolean,
): string | null {
  const truncate = choice.truncate ?? 0;
  if (choice.source === "none") {
    return truncate !== 0 ? "continue_truncate needs a continuation source" : null;
  }
  if (choice.source === "upload" && !(choice.uploadData && choice.uploadData.trim())) {
    return "upload the video to continue";
  }
  if (choice.source === "path" && !(choice.videoPath && choice.videoPath.trim())) {
    return "pick the video to continue";
  }
  if (!continueWired(family)) {
    return "this family has no continuation leg yet; Continue Video runs on the H3, LTX, sulphur and wan22 families";
  }
  if ((family ?? "").startsWith("h3_") && hasStartImage) {
    return "the H3 engine drops the continuation when a first frame is set: clear the first frame to continue a video";
  }
  return null;
}

/** The body fields for this choice. Empty when there is no source and no truncate: the gateway sees nothing new. */
export function continuationFields(choice: ContinuationChoice): ContinuationFields {
  const fields: ContinuationFields = {};
  if (choice.source === "upload" && choice.uploadData && choice.uploadData.trim()) {
    fields.continue_video_b64 = choice.uploadData.trim();
  }
  if (choice.source === "last") fields.continue_last_video = true;
  if (choice.source === "path" && choice.videoPath && choice.videoPath.trim()) {
    fields.continue_video_path = choice.videoPath.trim();
  }
  if (choice.source !== "none" && choice.truncate && choice.truncate !== 0) {
    fields.continue_truncate = Math.trunc(choice.truncate);
  }
  return fields;
}
