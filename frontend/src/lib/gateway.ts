// Gateway dispatch helpers — the single place where generation calls are
// assembled from the studio settings (steps, guidance, inference cache,
// negative prompt) and the selected checkpoint, then POSTed to
// /api/v1/generate. The inspector, Stage actions, and the shell's inpaint apply
// all funnel through here so the wire contract exists exactly once. The
// Stage's Upscale action posts to /api/v1/upscale from here as well and
// shares the same job linkage.
//
// The endpoint answers {"job_id", "status": "queued"} and holds a strict
// single-job lock (409 while one runs). The accepted job id is kept in a
// module-level link so the shell can attribute socket telemetry and terminal
// outcomes to exactly the session item that was dispatched — stale packet
// tails from an earlier job can never bleed into a newer one.
import { ASPECT_RATIO_PRESETS, type CameraMotion } from "@/types/canvas";
import { boundedFetch, HEALTH_TIMEOUT_MS, SMALL_READ_TIMEOUT_MS, unansweredSentence } from "@/lib/boundedFetch";
import { refusalKindOf } from "@/lib/failureFace";
import type { ContinuationFields } from "@/lib/continuation";
import { ratioOfLabel, videoShape } from "@/lib/imageShape";
import type { ActiveJobRead, JobRecord, JobRecordRead } from "@/lib/reattach";
import { cfgForRequest, serializeSamplerPayload, stepsForRequest } from "@/lib/samplingChoice";
import { skipStepsFields, stepCacheStateFor } from "@/lib/stepCache";
import { pruneStackForFamily } from "@/lib/lora";
import { type QualityState, serializeQualityPayload, stepsFixedByModel } from "@/lib/routeLimits";
import { useModelStore } from "@/store/useModelStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import { useStudioStore } from "@/store/useStudioStore";
import { useZethusStore } from "@/store/useZethusStore";

/** Dev-only telemetry simulator flag (mirrors the shell's USE_MOCK). */
export const USE_MOCK_TELEMETRY =
  import.meta.env.DEV && import.meta.env.VITE_ZETHUS_MOCK === "1";

export interface Resolution {
  width: number;
  height: number;
}

/**
 * Video pixel shape for an aspect label: the fixed token shapes for the five
 * presets, a same-budget shape for any other "W:H" label (a 3:2 still
 * animates as 768x512), and the 16:9 preset for anything unreadable.
 */
export function resolutionForAspect(aspectRatio: string): Resolution {
  const preset = ASPECT_RATIO_PRESETS.find((p) => p.label === aspectRatio);
  if (preset) return { width: preset.width, height: preset.height };
  const ratio = ratioOfLabel(aspectRatio);
  if (ratio !== null) return videoShape(ratio);
  return { width: ASPECT_RATIO_PRESETS[0].width, height: ASPECT_RATIO_PRESETS[0].height };
}

/** Only gateway-fetchable frames may travel on the wire (blob: URLs cannot). */
export function isSendableImageUrl(
  url: string | undefined | null
): url is string {
  if (!url) return false;
  return url.startsWith("data:") || /^https?:/i.test(url) || url.startsWith("/");
}

/** Resolve a blob: URL to a data URL so dropped stills can condition jobs. */
async function toSendableImage(url: string): Promise<string | null> {
  if (!url.startsWith("blob:")) return url;
  try {
    const blob = await fetch(url).then((res) => res.blob());
    return await new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () =>
        resolve(typeof reader.result === "string" ? reader.result : null);
      reader.onerror = () => resolve(null);
      reader.readAsDataURL(blob);
    });
  } catch {
    return null;
  }
}

export interface GenerateCall {
  prompt: string;
  /**
   * The negative prompt for this run, when it is not the studio settings' own: the style chips' avoidance
   * clauses are appended here (Z-032). Omitted = the negative prompt from settings, as before.
   */
  negativePrompt?: string;
  /** Aspect label; ignored when `resolution` is given explicitly. */
  aspectRatio?: string;
  /** Explicit "WxH" override (upscale derives shapes the presets do not hold). */
  resolution?: string;
  seed?: number;
  /** Session item this job belongs to (drives telemetry attribution). */
  itemId?: string;
  /** Checkpoint to run; defaults to the model picked in the inspector. */
  modelId?: string;
  /** Video clip length in frames (already on the checkpoint's grid); omitted = the family's shortest clip. */
  frames?: number;
  cfg?: number;
  denoisingStrength?: number;
  /** Prompt+ (image models): rewrite the text prompt before rendering. */
  promptEnhancer?: boolean;
  /**
   * The reasoning allowance a Prompt+ rewrite is given (handoff Section 5): 0 is no thinking, a positive number is that many
   * tokens. Omitted sends nothing, and the family's own allowance decides; sent only when Prompt+ itself is.
   */
  promptEnhancerThinking?: number;
  /**
   * Z-646: the continuation the rack asks for (`continue_video_path`, `continue_last_video`, `continue_truncate`), built by
   * `lib/continuation.ts`, which has already refused anything the gateway would refuse. Absent when there is none.
   */
  continuation?: ContinuationFields;
  /** Image models: keep the generated alpha channel (transparent-background PNG). */
  rgba?: boolean;
  /** Start-frame conditioning (animate / upscale): data URL, path, or http(s). */
  imageStartUrl?: string | null;
  /** PNG data-URL inpaint mask: white = redraw, black = keep, soft where the brush was soft. */
  maskPng?: string;
  /**
   * The picture the mask was painted over (data URL, gateway URL, or a blob: URL of an imported still).
   * With a mask it makes the job a repaint: sized to this picture, drawn only inside the mask, and answered
   * at the picture's own size; `resolution` and `aspectRatio` do not apply.
   */
  baseImageUrl?: string | null;
  /** Conditioning rack (Z-051): the clip's last frame (a data URL or a gateway URL). */
  imageEndUrl?: string | null;
  /** Conditioning rack: a control/source clip, sampled into stills by the browser (data URLs). */
  guideFrames?: string[] | null;
  /** Conditioning rack: "" (none), "V" (control image) or "VG" (control with masked denoising). */
  guideMode?: string;
  /**
   * The run's family takes Raw Format letters ("" or "VG", M458 Z-643): the uncensored LTX pair. Its clip travels
   * under "" or "VG" as chosen, never under the control-image letter "V" that the other families take.
   */
  guideRaw?: boolean;
  /** Spatial outpainting toggle for control clips/images (default true on supported families). */
  outpaintEnabled?: boolean;
  /** Spatial outpainting mode: true = Fit to Aspect (+ weights), false = Manual (%) margins. */
  outpaintFitAspect?: boolean;
  /** Spatial outpainting [top, bottom, left, right] margins (0-200). */
  outpaintMargins?: [number, number, number, number];
  /** FastH3 reference picker (Z-668): the reference pictures as data URLs, at most 9. Absent on every other family. */
  imageRefs?: string[] | null;
  /** FastH3 reference picker (Z-668): the pictures' size as a percent of the output, 50 to 400 (100 by default). */
  imageRefsRelativeSize?: number;
  /** Krea 2 Edit/Style reference images (up to 2). */
  kreaRefImages?: string[] | null;
  /** Krea 2 reference alignment mode ("KI" = keep frame 1 layout, "I" = fit all). */
  kreaRefMode?: "KI" | "I";
  /** Krea 2 Pose Control image (photo or OpenPose map). */
  kreaPoseImage?: string | null;
  /** Krea 2 Pose mode ("PV" = extract DWPose skeleton, "V" = raw pose map). */
  kreaPoseMode?: "PV" | "V";
  /**
   * The Director's camera move for this run (Z-028): "static", "pan_left", "zoom_in", "roll_cw", ...
   * The engine turns it into prompt tokens / conditioning for the family that can follow it.
   */
  cameraMotion?: CameraMotion;
  /**
   * The LoRA stack this run asks for (Z-031): catalogue ids and their weights (-1 … 2). Empty or omitted means no
   * adapters. `lib/lora.ts` `loraPayload()` builds it, so the stack order and the clamping are the drawer's own.
   */
  loras?: { id: string; weight: number }[];
  /**
   * The Studio mode this run asks for (Z-187/D4), already resolved against what the family publishes
   * (`samplingChoice.presetForRequest`): "fast" when the gateway has a recipe for it, null for the family's base
   * recipe. The gateway expands it before routing - adapters, and a step count only where this request has none.
   */
  preset?: "fast" | "quality" | null;
  /**
   * Z-383 Quality Controls: advanced knobs for legacy routes (routeRefusesQuality).
   */
  quality?: QualityState | null;
}

export interface ActiveJobLink {
  /** Gateway job id of the last accepted dispatch. */
  jobId: string;
  /** Session item the job was dispatched for. */
  itemId: string;
}

let activeJob: ActiveJobLink | null = null;

/** Job linkage for the last accepted dispatch (null until one queues). */
export function getActiveJobLink(): ActiveJobLink | null {
  return activeJob;
}

/** Restore the linkage after a page load re-attached to a running job (Z-043). */
export function setActiveJobLink(link: ActiveJobLink | null): void {
  activeJob = link;
}

/** Drop the linkage once its terminal outcome has been reconciled. */
export function clearActiveJobLink(): void {
  activeJob = null;
}

/**
 * The job holding the gateway's single-job lock, from `GET /api/v1/system/health`. A page load asks this first
 * when a shot came back interrupted (Z-043).
 *
 * Bounded (Z-300): this runs at page load, before anything is drawn, so an unbounded read on a gateway that
 * accepts and never answers is a Studio that never finishes opening.
 *
 * Three outcomes, not two (Z-300, Argon msg-128 section 3). The first version of this bound returned `null` for
 * both "no job is running" and "the gateway did not answer", which turned a read that never happened into the
 * claim that there was nothing to re-attach to - the same objection criterion (6) raised against `readHealth`.
 * `unknown` carries the sentence saying which failure it was, so the caller can say so instead of guessing.
 */
export async function readActiveJob(): Promise<ActiveJobRead> {
  const read = await boundedFetch("/api/v1/system/health", {}, HEALTH_TIMEOUT_MS);
  if (read.kind !== "ok") return { kind: "unknown", why: unansweredSentence("The gateway", read) };
  // an answer in a status that is not 2xx is still not an answer about the lock
  if (!read.res.ok) {
    return { kind: "unknown", why: `The gateway answered ${read.res.status} for its own health.` };
  }
  try {
    const body = (await read.res.json()) as { active_job_id?: unknown };
    const jobId =
      typeof body.active_job_id === "string" && body.active_job_id.length > 0 ? body.active_job_id : "";
    return jobId === "" ? { kind: "none" } : { kind: "job", jobId };
  } catch {
    return { kind: "unknown", why: "The gateway's health did not read as JSON." };
  }
}

/**
 * One job's record (`GET /api/v1/jobs/<id>`): its lifecycle status, and for a finished job its artifact. The
 * gateway keeps these after the lock is released, which is what lets a page load complete a shot that finished
 * while the tab was closed.
 *
 * Bounded (Z-300) for the same reason as the read above: it is on the re-attach path, and the page load waits.
 * Three outcomes again, and `none` is only ever a 404 - the gateway answering that it has no such job. Every other
 * failure is `unknown`, because "I could not read the record" is not "the record does not exist".
 */
export async function readJobRecord(jobId: string): Promise<JobRecordRead> {
  if (!jobId) return { kind: "none" }; // nothing to ask about: this is not an unanswered read
  const read = await boundedFetch(
    `/api/v1/jobs/${encodeURIComponent(jobId)}`,
    {},
    SMALL_READ_TIMEOUT_MS
  );
  if (read.kind !== "ok") return { kind: "unknown", why: unansweredSentence("The gateway", read) };
  if (read.res.status === 404) return { kind: "none" };
  if (!read.res.ok) return { kind: "unknown", why: `The gateway answered ${read.res.status} for this job.` };
  try {
    const body = (await read.res.json()) as JobRecord;
    if (typeof body !== "object" || body === null) {
      return { kind: "unknown", why: "The job record did not read as an object." };
    }
    return { kind: "record", record: body };
  } catch {
    return { kind: "unknown", why: "The job record did not read as JSON." };
  }
}

/**
 * Dispatch one generation job. Returns true when the gateway accepted it
 * (or when the dev telemetry simulator owns the lifecycle); callers flip
 * their session item to "error" on false. Terminal outcomes arrive later on
 * the telemetry socket and are reconciled by the shell.
 */
export async function dispatchGenerate(call: GenerateCall): Promise<boolean> {
  // Z-346: every submit funnels through here, so the elapsed clock starts here rather than at the five call
  // sites that dispatch (the inspector's two, the stage's two, the shell's inpaint apply) - a sixth caller
  // cannot forget it. Stamped before the request leaves: the wait between the click and the first packet is part
  // of what the owner is waiting through, and it is the longest part on a cold load.
  useZethusStore.getState().startJobClock();
  // Mock mode: no gateway is expected to answer — the simulator drives step
  // progress and the terminal outcome for the minted item instead.
  if (USE_MOCK_TELEMETRY) return true;

  const settings = useSettingsStore.getState();
  const models = useModelStore.getState();
  const modelId = call.modelId ?? models.selectedModelId;

  // The family behind the id the request names, so the inference-cache flag is gated on what the engine
  // actually applies rather than on the switch alone (Z-201). "auto" and an unlisted id name no family, and
  // an unnamed family gets no flag.
  const picked = modelId ? models.models.find((m) => m.model_id === modelId) : undefined;
  const family = picked?.engine_family ?? null;
  const stepCache = stepCacheStateFor(models.familyDefaults, family);
  // Z-380: the route the checkpoint runs on, so the sampler travels only where it is applied. An unknown model id names
  // no route, and `serializeSamplerPayload` reads a missing route as "not the legacy one" - the same answer the gateway
  // would give after its own route decision, so nothing is sent that a route would refuse.
  const route = modelId ? models.models.find((m) => m.model_id === modelId)?.route ?? null : null;

  // A model that fixes its step count (a distilled schedule, a locked native one) is asked for its own: a count left in the settings
  // by another model would be refused by the core after the queue wait, so it is not sent (routeLimits.stepsFixedByModel).
  const stepsFixed = stepsFixedByModel(picked?.route ?? null, family, family ? models.familyDefaults[family]?.solver ?? null : null);

  const body: Record<string, unknown> = {
    model_id: modelId ?? "auto",
    prompt: call.prompt,
    negative_prompt: call.negativePrompt ?? settings.negativePrompt,
    // 0, not 8, when the Studio has no opinion: both routes read it as "the family's own recipe" (Z-184,
    // samplingChoice.ts). The gateway's own default is 8, so omitting the key would still force 8.
    steps: stepsForRequest(stepsFixed ? null : settings.steps),
    resolution:
      call.resolution ??
      (() => {
        const r = resolutionForAspect(call.aspectRatio ?? "16:9");
        return `${r.width}x${r.height}`;
      })(),
    // the core's pinned 1.0 arrives as `call.cfg`; otherwise the user's scale, or 0 = the family's guidance
    cfg: cfgForRequest(call.cfg ?? settings.cfgScale),
    denoising_strength: call.denoisingStrength ?? settings.denoisingStrength ?? 1.0,
    // the legacy flag is never read by an engine (Z-193/Z-201): always false. The Skip Steps keys (Z-642) below
    // are the cache that does run, and travel only for a family that publishes one.
    teacache: false,
    ...skipStepsFields(settings.skipStepsStrength, stepCache),
    // Z-278: omitted entirely when off, so the default request is byte-identical to the one this Studio sent
    // before the option existed - not "present and false", which would change every payload on the wire and make
    // the backend's own default-payload probe compare against something nobody sends.
    // The key and the value are the engine half's (`docs/Z278_BYTE_REDUCTION_BRIEF.md` §6.2: `byte_reduction`,
    // `off` | `w4`, default `off`), not the Studio's to name: this first shipped with a different key and a
    // boolean, while the brief, written the same minute, fixed this one - a switch the engine could never have
    // read. Omitting the field is `off`, which is what the brief's byte-identity clause compares.
    ...(settings.blockByteReduction ? { byte_reduction: "w4" } : {}),
    ...(call.seed !== undefined ? { seed: call.seed } : {}),
    ...(call.frames && call.frames > 0 ? { frames: Math.round(call.frames) } : {}),
    ...(call.promptEnhancer ? { prompt_enhancer: "T" } : {}),
    // present only when chosen: 0 is a real choice (no thinking) and is not left out for being falsy
    ...(call.promptEnhancer && call.promptEnhancerThinking !== undefined
      ? { prompt_enhancer_thinking: call.promptEnhancerThinking }
      : {}),
    ...(call.rgba ? { rgba: true } : {}),
    ...(call.maskPng ? { mask_png: call.maskPng } : {}),
    // "static" is a real answer (a shot that holds), so it travels too rather than being read as "unset"
    ...(call.cameraMotion ? { camera_motion: call.cameraMotion } : {}),
    // an empty stack is left out: the engine's default is "no adapters", so the key would say nothing.
    // A persisted stack outlives model switches, so entries made for another family are left out of
    // this request (the stack itself is kept: switching back restores them). Submitting one would
    // make the core reject the whole job for a module the model does not have.
    ...(call.loras && call.loras.length > 0
      ? (() => {
          const kept = pruneStackForFamily(call.loras, models.models, family);
          return kept.length > 0 ? { loras: kept } : {};
        })()
      : {}),
    // "no mode" is left out too: the gateway reads an absent preset as the family's base recipe, so the key would
    // only be a claim the user never made
    ...(call.preset === "fast" || call.preset === "quality" ? { preset: call.preset } : {}),
    // Z-380: the sampler the user picked, on the legacy route only (samplingChoice.ts `serializeSamplerPayload`). "No
    // choice" sends nothing, which is the family's own sampler - what every request ran before the key existed.
    ...serializeSamplerPayload(settings.sampler, route),
  };

  if (call.baseImageUrl) {
    // an imported still lives in a blob: URL the gateway cannot fetch, so it travels as the picture itself
    const base = await toSendableImage(call.baseImageUrl);
    if (isSendableImageUrl(base)) body.base_image_url = base;
  }

  if (call.imageStartUrl) {
    const sendable = await toSendableImage(call.imageStartUrl);
    if (sendable) {
      if (sendable.startsWith("data:")) body.image_b64 = sendable;
      else body.image_path = sendable;
    }
  }

  // the conditioning rack's last frame and control clip (Z-051). The clip already travels as stills, so
  // there is nothing to resolve here beyond the last frame's own address.
  if (call.imageEndUrl) {
    const sendable = await toSendableImage(call.imageEndUrl);
    if (sendable) {
      if (sendable.startsWith("data:")) body.image_end_b64 = sendable;
      else body.image_end_path = sendable;
    }
  }
  const guideFrames = (call.guideFrames ?? []).filter((frame) => frame.startsWith("data:image/"));
  // Z-824 (the belt to rackPayload's gate): a clip travels only beside a chosen mode - "V" or "VG".
  // The empty mode ("No control") sends nothing, whatever reached this builder.
  if (guideFrames.length > 0 && (call.guideMode === "V" || call.guideMode === "VG")) {
    body.guide_frames = guideFrames;
    // a raw-format family takes "" or "VG" (CONDITIONING_GUIDE_LETTERS): "V" there is a 422, so it is never sent
    body.guide_mode = call.guideRaw
      ? (call.guideMode === "VG" ? "VG" : "")
      : (call.guideMode === "VG" ? "VG" : "V");
    if (call.outpaintEnabled !== undefined) body.outpaint_enabled = call.outpaintEnabled;
    if (call.outpaintFitAspect !== undefined) body.outpaint_fit_aspect = call.outpaintFitAspect;
    if (call.outpaintMargins !== undefined) body.outpaint_margins = call.outpaintMargins;
  }

  // the FastH3 reference picker (Z-668): the pictures travel as data URLs, and the size travels on every FastH3 job
  if (call.imageRefs && call.imageRefs.length > 0) body.image_refs = call.imageRefs;
  if (call.imageRefsRelativeSize !== undefined) body.image_refs_relative_size = call.imageRefsRelativeSize;

  // Krea 2 Edit / Style Reference / Pose Control conditioning
  if (call.kreaRefImages && call.kreaRefImages.length > 0) {
    const resolvedRefs: string[] = [];
    for (const refUrl of call.kreaRefImages) {
      const sendable = await toSendableImage(refUrl);
      if (sendable) resolvedRefs.push(sendable);
    }
    if (resolvedRefs.length > 0) {
      body.krea_ref_images = resolvedRefs;
      body.krea_ref_mode = call.kreaRefMode ?? "KI";
    }
  }
  if (call.kreaPoseImage) {
    const sendablePose = await toSendableImage(call.kreaPoseImage);
    if (sendablePose) {
      body.krea_pose_image = sendablePose;
      body.krea_pose_mode = call.kreaPoseMode ?? "PV";
    }
  }

  if (call.continuation) Object.assign(body, call.continuation);

  const selectedModel = (modelId ? models.models.find((m) => m.model_id === modelId) : null) ?? null;
  const qualityPayload = serializeQualityPayload(call.quality, selectedModel?.route);
  Object.assign(body, qualityPayload);

  return postJob("/api/v1/generate", body, call.itemId);
}

/** The gateway's own words for a request it refused (FastAPI puts them in `detail`); null when it gave none. */
/**
 * The gateway's own words for a request it refused, from a response body (Z-324).
 *
 * FastAPI puts them in `detail`, and `detail` has TWO shapes: a string for a refusal written by
 * hand (`HTTPException(422, "attention must be one of ...")`), and a LIST of `{loc, msg, type}`
 * for one its own schema validation refused. Reading only the string meant a schema refusal wrote
 * nothing to the shot and the Studio said nothing at all - worse than a generic sentence, because
 * the submit was refused in silence. The list's `msg` fields are the same words the gateway would
 * have written, so they are joined (bounded to the first three) and shown like any other refusal.
 *
 * An unparseable body, or a `detail` of any other shape, still returns null: a refusal with nothing
 * to say must stay silent rather than show `[object Object]`.
 */
export function refusalSentence(body: unknown): string | null {
  const detail = (body as { detail?: unknown } | null | undefined)?.detail;
  if (typeof detail === "string") {
    const text = detail.trim();
    return text.length > 0 ? text : null;
  }
  if (Array.isArray(detail)) {
    const messages = detail
      .map((entry) => (entry && typeof entry === "object" ? (entry as { msg?: unknown }).msg : null))
      .filter((msg): msg is string => typeof msg === "string" && msg.trim().length > 0)
      .slice(0, 3)
      .map((msg) => msg.trim());
    return messages.length > 0 ? messages.join("; ") : null;
  }
  return null;
}

async function refusalText(res: Response): Promise<string | null> {
  try {
    return refusalSentence(await res.json());
  } catch {
    return null;
  }
}

/**
 * POST one job and link the accepted job id to its session item. False = refused or unreachable; a refusal
 * leaves the gateway's reason on the item (`failure`) for the Stage to show.
 */
async function postJob(
  path: string,
  body: Record<string, unknown>,
  itemId: string | undefined
): Promise<boolean> {
  try {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      // 409 single-job lock, 422 / 501 a request it will not run, 503 worker down, ...
      const detail = await refusalText(res);
      // Z-310: a 409 means another job holds the lock, so nothing was rendered and nothing failed. The status is
      // tagged here, where the status code is still known, so the stage can head it "Not started" rather than
      // "Render failed"; the gateway's own words are kept as the detail line. Every other refusal is untagged
      // and reads exactly as it did.
      const kind = refusalKindOf(res.status);
      if (itemId && (detail || kind)) {
        useStudioStore.getState().updateItem(itemId, {
          ...(detail ? { failure: detail } : {}),
          ...(kind ? { failureKind: kind } : {}),
        });
      }
      return false;
    }
    const data = (await res.json().catch(() => ({}))) as { job_id?: unknown };
    if (itemId && typeof data.job_id === "string" && data.job_id.length > 0) {
      activeJob = { jobId: data.job_id, itemId };
      // The shot remembers its job, so a reload can ask the gateway what became of it (Z-043).
      useStudioStore.getState().updateItem(itemId, { jobId: data.job_id });
    }
    return true;
  } catch {
    return false; // gateway unreachable — caller flags the item
  }
}

/**
 * Stop the job the gateway is running (POST /api/v1/cancel). The gateway answers as soon as the worker's
 * cancel flag is set (`cancelled`, with the time it took) or that the command is on its way
 * (`cancel_sent`); either way the worker winds the job down and releases the single-job lock. Returns
 * false when the gateway refused or could not be reached, so the caller can leave the shot rendering
 * instead of pretending it stopped.
 */
export async function dispatchCancel(jobId: string): Promise<boolean> {
  if (!jobId) return false;
  if (USE_MOCK_TELEMETRY) return true;
  try {
    const res = await fetch("/api/v1/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: jobId }),
    });
    return res.ok;
  } catch {
    return false; // gateway unreachable — nothing was stopped
  }
}

/**
 * Size multiple of the Upscale action by media when none is chosen: a still gets the network's full 4x; a clip
 * 2x, since every frame is a picture of that size and the file has to be encoded and played back. A still can
 * be asked for a smaller factor (`lib/upscaleChoice.ts`); a clip is always 2x.
 */
export const FAST_UPSCALE_SCALE = { image: 4, video: 2 } as const;

/**
 * Longest edge (px) the fast upscaler will make, per media. The gateway holds every result to it and refuses
 * a picture that is already there, so the Stage turns Upscale off at the limit instead of sending the request.
 * Mirrors engine/mosr.py (MAX_OUTPUT_EDGE, MAX_VIDEO_EDGE); tools/ops/probe_upscale_plumbing.py checks they agree.
 */
export const FAST_UPSCALE_EDGE = { image: 8192, video: 4096 } as const;

export interface UpscaleCall {
  /** Still or clip to upscale: a gateway path (/outputs/...), or a blob/data URL for an imported still. */
  sourceUrl: string;
  kind: "image" | "video";
  /** Size multiple of a still (2 or 4); a clip is always enlarged 2x. Unset: `FAST_UPSCALE_SCALE`. */
  scale?: number;
  /** Session item this job belongs to (drives telemetry attribution). */
  itemId?: string;
}

/**
 * Dispatch the fast upscale (POST /api/v1/upscale). A still travels with the request (path, or the
 * picture itself for an import); a clip is named, the gateway reads it from its outputs. The result
 * size is the gateway's call: it holds the longest edge to its limit and reports the real size back.
 */
export async function dispatchUpscale(call: UpscaleCall): Promise<boolean> {
  // Z-346: an enlargement is a render too, and it goes through its own door - the clock is stamped here for the
  // same reason as in `dispatchGenerate`, so the stage is not left counting from the previous job's start.
  useZethusStore.getState().startJobClock();
  if (USE_MOCK_TELEMETRY) return true;
  const body: Record<string, unknown> = {
    mode: "fast4x",
    scale: call.kind === "video" ? FAST_UPSCALE_SCALE.video : (call.scale ?? FAST_UPSCALE_SCALE.image),
  };
  if (call.kind === "video") {
    body.input_url = call.sourceUrl;
  } else {
    const sendable = await toSendableImage(call.sourceUrl);
    if (!sendable) return false;
    if (sendable.startsWith("data:")) body.image_b64 = sendable;
    else body.image_path = sendable;
  }
  return postJob("/api/v1/upscale", body, call.itemId);
}

export interface EnhancePromptResult {
  ok: boolean;
  enhancedPrompt?: string;
  seconds?: number;
  error?: string;
  /** False when the model left the prompt as it came (`enhancedPrompt` is the prompt then); absent on a core built before it said. */
  rewritten?: boolean;
  /** What the reasoning block took, in tokens. Its text is never sent. */
  thinkingTokens?: number;
  answerTokens?: number;
  thinkingEnd?: string;
}

/**
 * Dispatch standalone Prompt+ enhancement (POST /api/v1/prompt/enhance).
 * Supports text-only and text+image (multimodal vision tower) enhancement.
 */
/** How long the standalone rewrite waits before its one retry when the gateway reports no worker yet. */
const ENHANCE_RETRY_MS = 500;

export async function dispatchEnhancePrompt(
  prompt: string,
  mode: "text" | "text_image" = "text",
  imageUrl?: string,
  seed?: number,
  durationSeconds?: number | null,
  thinkingTokens?: number,
): Promise<EnhancePromptResult> {
  const modelId = useModelStore.getState().selectedModelId;
  const body: Record<string, unknown> = {
    prompt,
    mode,
    model_id: modelId,
    seed: seed ?? 42,
  };
  // The reasoning allowance (handoff Section 5), present only when the Studio chose one: 0 is "no thinking", a positive number
  // is that many tokens, and an omitted field asks for the family's own.
  if (thinkingTokens !== undefined) body.thinking_tokens = thinkingTokens;
  // Z-648: the selected clip's length, so the rewrite is scaled to it. The caller sends only a value the gateway accepts
  // (enhanceDurationSeconds); no clip means the key is absent.
  if (durationSeconds !== undefined && durationSeconds !== null) body.duration_seconds = durationSeconds;
  if (mode === "text_image" && imageUrl) {
    const sendable = await toSendableImage(imageUrl);
    if (sendable) {
      if (sendable.startsWith("data:")) body.image_b64 = sendable;
      else body.image_path = sendable;
    }
  }
  try {
    const send = () =>
      fetch("/api/v1/prompt/enhance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    let res = await send();
    // 503 is the gateway saying it has no worker yet (`ensure_worker` refused): the process is booting, and
    // one retry half a second later is what turns the owner's first-run failure into a first run that works.
    // A 504 is deliberately not retried: the gateway already waited its own 120 s for the worker
    // (`main.py`, enhance_prompt_endpoint) and gave up, so a second wait is two more minutes of a dead
    // button rather than a recovery.
    if (res.status === 503) {
      await new Promise((resolve) => setTimeout(resolve, ENHANCE_RETRY_MS));
      res = await send();
    }
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      return { ok: false, error: err.detail || "Enhancement failed" };
    }
    const data = await res.json();
    return {
      ok: true,
      enhancedPrompt: data.enhanced_prompt,
      seconds: data.seconds,
      rewritten: typeof data.rewritten === "boolean" ? data.rewritten : undefined,
      thinkingTokens: typeof data.thinking_tokens === "number" ? data.thinking_tokens : undefined,
      answerTokens: typeof data.answer_tokens === "number" ? data.answer_tokens : undefined,
      thinkingEnd: typeof data.thinking_end === "string" ? data.thinking_end : undefined,
    };
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, error: msg };
  }
}

/**
 * Ask the engine to unload any resident pipeline and free VRAM caches (Z-164).
 *
 * This is transport only: `ok` means the route answered 2xx, not that anything was released. The route answers
 * 200 with `unloaded: false` when no worker is running, so the meaning of the answer belongs to
 * `lib/unloadOutcome.ts` (Z-167) and not here.
 */
export async function dispatchUnloadGpu(): Promise<{
  ok: boolean;
  status?: string;
  unloaded?: boolean | null;
  message?: string;
  core?: string;
  family?: string | null;
  unload_s?: number;
  vram_before_mb?: number | null;
  vram_after_mb?: number | null;
  error?: string;
}> {
  // Z-649: the engine's unload waits up to 5 s for the worker's ack and then stops and respawns the core, so a
  // revival can take well over a few seconds. The studio's own give-up is never shorter than this floor; past it the
  // answer is "no answer", which says the unload may still complete, not that it failed.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), UNLOAD_FETCH_FLOOR_MS);
  try {
    const res = await fetch("/api/v1/system/unload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      return { ok: false, error: err.detail || "Unload failed" };
    }
    const data = await res.json();
    return {
      ok: true,
      status: data.status,
      unloaded: data.unloaded,
      message: data.message,
      core: data.core,
      family: data.family,
      unload_s: data.unload_s,
      vram_before_mb: data.vram_before_mb,
      vram_after_mb: data.vram_after_mb,
    };
  } catch (err: unknown) {
    if (err instanceof Error && err.name === "AbortError") {
      return { ok: true, status: "client_timeout", unloaded: null };
    }
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, error: msg };
  } finally {
    clearTimeout(timer);
  }
}

/** The studio's fetch floor for the unload route (ms). Longer than the engine's own 5 s ack wait plus a core revival. */
export const UNLOAD_FETCH_FLOOR_MS = 90_000;

/** What the concat export answered: the joined file, and what the gateway measured of it. */
export interface ConcatResult {
  ok: boolean;
  /** The joined MP4, as the gateway serves it (/outputs/...). */
  url?: string;
  seconds?: number;
  frames?: number;
  bytes?: number;
  /** In the gateway's own words, why the reel could not be joined. */
  error?: string;
}

/**
 * Join the reel into one MP4 (POST /api/v1/export/concat). The gateway runs ffmpeg on the CPU — stream copy when
 * the clips agree and carry no trim, a concat filter with a re-encode when they do not — so this needs no engine
 * worker and no GPU lease. The payload is `lib/reel.ts`'s `concatPayload()`: one entry per clip with the frames
 * that play.
 */
export async function dispatchConcatExport(payload: {
  clips: { url: string; start_frame: number; end_frame: number }[];
  fps: number;
  /** Ask the exporter to invent the frames between the clips' own (Z-033; 48 and 60 fps since Z-124). */
  interpolate?: boolean;
}): Promise<ConcatResult> {
  try {
    const res = await fetch("/api/v1/export/concat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = (await res.json().catch(() => ({}))) as Record<string, unknown>;
    if (!res.ok) {
      const detail = typeof body.detail === "string" ? body.detail : `the gateway answered ${res.status}`;
      return { ok: false, error: detail };
    }
    return {
      ok: true,
      url: typeof body.url === "string" ? body.url : undefined,
      seconds: typeof body.seconds === "number" ? body.seconds : undefined,
      frames: typeof body.frames === "number" ? body.frames : undefined,
      bytes: typeof body.bytes === "number" ? body.bytes : undefined,
    };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : "gateway unreachable" };
  }
}
