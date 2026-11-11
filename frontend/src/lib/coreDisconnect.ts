/**
 * When the native core drops a job, and what the Studio can honestly offer afterwards (Z-125).
 *
 * Z-100 proved the shape of the failure: a forced-native dispatch runs, the core dies mid-denoise, and the worker
 * lands a terminal `job_failed` naming the disconnect —
 * `"ProtocolError: native core protocol: peer closed the channel mid-frame"` — with no silent fallback to the
 * Python generator. A route that names the core with no reachable core raises `NativeCoreUnavailable`, which lands
 * the same way.
 *
 * The gateway stamps `code: "NATIVE_CORE_DISCONNECTED"` on the `job_failed` event and on the job record when the
 * failure text names a closed channel or a core that is not there (`failure_code` in backend/app/ws/telemetry.py).
 * The Studio reads that code first and the worker's own words second, on both roads a failure arrives by: the live
 * socket event (the store keeps the code on the job outcome and `failurePatchOfOutcome` reads it) and the job
 * record a reload fetches (`planReattach`). Everything about the classification is in this module, so the banner,
 * the retry gate and the probe cannot disagree about what a disconnect is.
 *
 * The retry rule is the other half: a retry is only offered once it can work. While the gateway reports the core
 * still down, the button waits; when the health poll reports it connected, the button arms itself. That is what
 * "1-click Retry Shot once core reconnects" means in practice - no dead button, no silent second failure.
 */

/** The code this Studio classifies a dropped core under, and the spelling to use when the gateway publishes one. */
export const CORE_DISCONNECT_CODE = "NATIVE_CORE_DISCONNECTED";

export interface CoreDisconnect {
  /** Always `CORE_DISCONNECT_CODE` for now: the gateway's own code when it sends one, ours when it does not. */
  code: string;
  /** The worker's words, exactly as they arrived, for the banner's detail line. */
  message: string;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null;
}

function text(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

/**
 * The phrases the worker and the bridge use when the core is gone. They are matched against the failure text only
 * when the event or the record carries no code: an explicit `code` (`NATIVE_CORE_DISCONNECTED`, stamped by
 * `failure_code` in `backend/app/ws/telemetry.py` on the narrow word set) decides first, and this wider list is
 * the fallback for an older gateway or an uncoded record. A refusal from a live core can also name the native
 * core ("native core refused the decode: ..."), which is why the gateway's narrow list is the coding authority
 * and this list must never be read as one.
 */
const DISCONNECT_PATTERNS: ReadonlyArray<RegExp> = [
  /native[\s_-]?core/i,
  /zethus[\s_-]?core/i,
  /NativeCoreUnavailable/,
  /peer closed the channel/i,
  /core (?:disconnected|unavailable|not connected|is down)/i,
];

/**
 * The core disconnect a failed job carries, or null when the failure is something else (a VRAM refusal, a cancel,
 * a bad prompt). Reads a terminal event (`{event, error, code?}`) or a job record; never throws.
 */
export function readCoreDisconnect(raw: unknown): CoreDisconnect | null {
  const wire = asRecord(raw);
  if (wire === null) return null;
  const code = text(wire.code) || text(wire.error_code) || text(wire.kind);
  const message = text(wire.error) || text(wire.message) || text(wire.detail);
  if (code === CORE_DISCONNECT_CODE) {
    return { code, message: message || "The native core disconnected." };
  }
  if (message !== "" && DISCONNECT_PATTERNS.some((pattern) => pattern.test(message))) {
    return { code: CORE_DISCONNECT_CODE, message };
  }
  return null;
}

/**
 * The patch a terminal `job_failed` puts on its shot. A core disconnect keeps the worker's words and marks the
 * shot's `failureKind`, which is what makes the banner appear.
 *
 * Z-353: every other failure keeps the engine's own sentence too, tagged `engine_failure`, and the face prints it
 * as the **detail line** under the heading and sentence this stage has always shown. Before this, the patch threw
 * the message away - only a disconnect kept its words - so a core refusal at 721 frames ("a latent of 91 x 32 x 52
 * needs a tensor of 2457075712 elements ... decode it in tiles") reached the owner as "Render failed / Adjust the
 * prompt and regenerate" with `detail: null`, after 10 to 35 minutes of denoise, and the one sentence that said
 * what to change was gone.
 */
export function failurePatchOf(raw: unknown): {
  status: "error";
  failure?: string;
  failureKind?: "core_disconnect" | "engine_failure";
} {
  const disconnect = readCoreDisconnect(raw);
  if (disconnect !== null) return { status: "error", failure: disconnect.message, failureKind: "core_disconnect" };
  const wire = asRecord(raw);
  const message = wire === null ? "" : text(wire.error) || text(wire.message) || text(wire.detail);
  // No words is no failure line: a `job_failed` that carries nothing keeps the face it had, and an empty string
  // would render as a blank detail line under "Render failed".
  if (message === "") return { status: "error" };
  return { status: "error", failure: message, failureKind: "engine_failure" };
}

/**
 * The patch a recorded job outcome puts on its shot: `failurePatchOf` over what the outcome kept of the terminal
 * event, the worker's words and the code the gateway stamped on it (Z-812). The code is what lets a failure the
 * gateway coded as a dropped core read as one even when its words are not in this module's list; without it the
 * same words are an ordinary engine failure.
 */
export function failurePatchOfOutcome(outcome: {
  error: string | null;
  code: string | null;
}): ReturnType<typeof failurePatchOf> {
  return failurePatchOf({ error: outcome.error, code: outcome.code });
}

export interface RetryReadiness {
  /** True when pressing Retry Shot can do something. */
  enabled: boolean;
  /** What the button reads. */
  label: string;
  /** Why, in one line: the banner shows it under the button. */
  reason: string;
}

/**
 * Whether Retry Shot may be pressed, from the shot's failure and what the gateway says about the core.
 *
 * `coreConnected` is `undefined` when the gateway publishes nothing about a core (an older build, or one with no
 * routing at all). A retry is still offered then: pressing it re-sends the same shot, and the route decides again
 * - what the Studio must not do is claim the core is back when nobody said so.
 */
export function retryReadiness(
  disconnect: CoreDisconnect | null | undefined,
  coreConnected: boolean | undefined
): RetryReadiness {
  if (!disconnect) {
    return {
      enabled: false,
      label: "Retry Shot",
      reason: "This shot did not fail on the native core.",
    };
  }
  if (coreConnected === false) {
    return {
      enabled: false,
      label: "Waiting for the core",
      reason:
        "The gateway still reports the native core disconnected. Retry Shot arms itself as soon as it is back.",
    };
  }
  if (coreConnected === true) {
    return {
      enabled: true,
      label: "Retry Shot",
      reason: "The native core is connected again; this runs the same prompt, seed and settings.",
    };
  }
  return {
    enabled: true,
    label: "Retry Shot",
    reason: "The gateway does not report the core's state; Retry Shot sends the same request again.",
  };
}
