// What a route refuses, in the core's own words (Z-177, Z-178).
//
// The native and hybrid routes share one validator pair - `validate_two_stage_job` (the LTX and generic
// two-stage path) and `validate_h3_job` (the MiniMax H3 path) - and both refuse the same two request fields, with
// the same sentence: a non-empty LoRA list, and any camera move other than "static". The refusals are *failures*,
// not silent drops: the job stops at the core, after the queue wait, with the sentence as its error.
//
//     "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route"   ipc_engine.cpp:447
//     "conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route"  ipc_engine.cpp:506
//     "the camera move '<id>' is not defined by this route (only 'static': the staged text carries no move)"
//                                                                                       ipc_engine.cpp:455, :530
//
// The legacy worker is the Python path, where `_profile_pipe` attaches adapters at load (engine_bridge.py:1267)
// and `camera_motion_prompt` turns the move into prompt tokens - so `legacy` takes both.
//
// This module exists so the two panels that must warn (the LoRA drawer, the camera pills) ask one predicate
// instead of each carrying its own copy of "mode !== legacy". `probe_camera_motion.mjs` and
// `probe_lora_drawer.mjs` both pin the sentences to `native/core/src/ipc_engine.cpp`, so the day a route accepts
// either field the probes fail and the warnings have to go rather than outliving their reason.
import type { ModelRoute } from "@/types/zethus";

/** True when the job is rendered by the core (native or hybrid), i.e. by the validators above. */
export function routeIsCore(route: Pick<ModelRoute, "mode"> | null | undefined): boolean {
  if (route === null || route === undefined) return false;
  return route.mode === "native" || route.mode === "hybrid";
}

/** True when a non-empty LoRA stack would fail the job. A route the gateway did not publish makes no claim. */
export function routeRefusesLoras(route: Pick<ModelRoute, "mode"> | null | undefined): boolean {
  return routeIsCore(route);
}

/** True when a camera move other than "static" would fail the job. */
export function routeRefusesCameraMove(route: Pick<ModelRoute, "mode"> | null | undefined): boolean {
  return routeIsCore(route);
}

/** The core's sentence for a move it will not take, with the move's id in it (as the core writes it). */
export function cameraMoveRefusal(move: string): string {
  return `the camera move '${move}' is not defined by this route (only 'static': the staged text carries no move)`;
}

/** The core's sentence for a LoRA list. */
export const LORA_REFUSAL =
  "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route";
