/**
 * The engine's phase words, and the Studio's own.
 *
 * Two vocabularies meet on the telemetry socket and they do not agree. The Python worker's `step_progress`
 * packets carry **no** `status` at all (worker.py:546, engine_bridge.py:2279), so the Studio's fallback —
 * "a step_progress with no status is denoising" — was right by luck on that route. The native core stamps
 * `status = phase` on every packet (ipc_engine.cpp `publish_progress`), and its phase names are its own:
 * `cold_load`, `text_encode`, `denoise`, `vae_decode`, `audio_vocoder`, `export`, `end_to_end`
 * (ipc_engine.cpp:1358 is the same list, as the receipt's timing keys).
 *
 * Read verbatim, `denoise` is not `denoising`, so every gate in the Studio that asks for the Studio's word
 * said "nothing is running" for the whole of a core job: the Stage's progress bar stayed at 0 %, the item's
 * step counter never moved (App.tsx), the HUD showed no phase badge, and the dock offered "Unload GPU"
 * during a live render. This module is the one place that turns the engine's word into the Studio's, so a
 * new phase on either side is one edit here instead of a search for every `=== "denoising"`.
 *
 * The mapping is a name for a phase, never a guess about it: a phase the engine publishes that this table
 * does not know is left `unknown`, which reads as idle (no badge, no bar) rather than being called denoising.
 */

import type { TelemetryPacket } from "@/types/zethus";

export type StudioStatus = TelemetryPacket["status"];

/**
 * The seven phases the core publishes, in pipeline order (ltx25_pipeline.cpp / h3_pipeline.cpp).
 * `h3_pipeline` stops after `export`; the others are LTX's.
 */
export const CORE_PHASES = [
  "cold_load",
  "text_encode",
  "denoise",
  "vae_decode",
  "audio_vocoder",
  "export",
  "end_to_end",
] as const;

export type CorePhase = (typeof CORE_PHASES)[number];

/** Engine phase word -> the Studio's status. One row per word; nothing is inferred. */
export const STATUS_FOR_CORE_PHASE: Record<CorePhase, StudioStatus> = {
  cold_load: "loading",
  text_encode: "encoding",
  denoise: "denoising",
  vae_decode: "decoding_vae",
  audio_vocoder: "audio_decode",
  export: "exporting",
  // the closing bucket: the file is written and the receipt is being stamped. Not a render phase, so it does
  // not put a phase badge back on screen after the export - it names what is left to do.
  end_to_end: "finalising",
};

/** Statuses during which a job owns the stage, the HUD and the dock's Unload button. */
export const RUNNING_STATUSES: ReadonlySet<StudioStatus> = new Set<StudioStatus>([
  "loading",
  "enhancing",
  "encoding",
  "denoising",
  "decoding_vae",
  "audio_decode",
  "exporting",
  "finalising",
]);

/** True while `status` is a phase a job is running in. */
export function isRunningStatus(status: string | undefined | null): boolean {
  return typeof status === "string" && RUNNING_STATUSES.has(status as StudioStatus);
}

/**
 * The Studio's status for a raw packet: the engine's phase word when the wire sent one it knows, the
 * Studio's own word when it sent that, and the event's fallback when it sent neither — a word nobody
 * recognises never becomes a phase claim.
 */
export function studioStatusOf(rawStatus: unknown, event: string): StudioStatus {
  if (typeof rawStatus === "string" && rawStatus.trim() !== "") {
    const word = rawStatus.trim().toLowerCase();
    // own properties only: a status of "constructor" must not resolve to Object's prototype
    if (Object.hasOwn(STATUS_FOR_CORE_PHASE, word)) {
      return STATUS_FOR_CORE_PHASE[word as CorePhase];
    }
    // already the Studio's own vocabulary (the Python route's "enhancing", a terminal "complete", the
    // snapshot's "idle"): pass it through unchanged, and let an unknown word fall back below
    if (isStudioStatus(word)) return word;
  }
  // a step packet with no status is the Python route's denoise; anything else is not a render
  return event === "step_progress" ? "denoising" : "idle";
}

const STUDIO_STATUSES: ReadonlySet<string> = new Set<string>([
  "idle",
  "loading",
  "enhancing",
  "encoding",
  "denoising",
  "decoding_vae",
  "audio_decode",
  "exporting",
  "finalising",
  "complete",
  "error",
]);

function isStudioStatus(word: string): word is StudioStatus {
  return STUDIO_STATUSES.has(word);
}
