// Conditioning rack (owner msg-010, Z-051): a last frame, a control clip and the guide mode, next to the
// first frame the composer already carries. Pure helpers here so the rules can be probed without a browser
// (tools/ops/probe_conditioning.mjs); the sampling in `sampleVideoFrames` is the only browser-bound part.
//
// A control or source clip is a video the director drops in. The engine wants frames, and a video is far too
// big to travel in a JSON body, so the studio samples it in the browser at an even spacing (at most
// MAX_GUIDE_FRAMES pictures, which is the gateway's own cap) and sends those as data URLs. A 5 s clip at
// 24 fps therefore arrives as 24 evenly spaced stills, which is what the pipelines read as `input_frames`.

/** Guide modes the rack offers; the letter is the wire value (`video_prompt_type`). */
export const GUIDE_MODES = [
  { id: "", label: "No control", hint: "The clip is generated from the prompt alone." },
  {
    id: "V",
    label: "Control image",
    hint: "The clip follows the motion or pose in the control clip; the prompt decides the rest.",
  },
  {
    id: "VG",
    label: "Control with masked denoising",
    hint: "The model keeps the control clip's pixels where it can and redraws inside its own mask (MiniMax H3).",
  },
] as const;

export type GuideMode = (typeof GUIDE_MODES)[number]["id"];

/**
 * The families whose control letters are "" and "VG" only (backend `CONDITIONING_GUIDE_LETTERS`, M458 Z-643): the
 * uncensored LTX pair has no preprocessor for pose, depth or canny, so it offers no video process and raw format,
 * and never the control-image letter "V" (a 422 at the gateway).
 */
export const RAW_GUIDE_FAMILIES: ReadonlySet<string> = new Set(["ltx25_uncensored", "ltx23_uncensored"]);

/** True when the family takes Raw Format letters ("" and "VG") rather than the control-image set. */
export function isRawGuideFamily(family: string | null | undefined): boolean {
  return family !== null && family !== undefined && RAW_GUIDE_FAMILIES.has(family);
}

/** The mode chips a family offers: the raw pair for the uncensored LTX family, the three modes otherwise. */
export function guideModesFor(family: string | null | undefined): readonly { id: GuideMode; label: string; hint: string }[] {
  if (!isRawGuideFamily(family)) return GUIDE_MODES;
  return [
    { id: "", label: "No video process", hint: "The clip reaches the engine as sent: no preprocessor on this family." },
    { id: "VG", label: "Raw format", hint: "The clip is passed through in its raw frame format (LTX has no pose, depth or canny preprocessor)." },
  ];
}

/**
 * The masked H3 families (backend `CONDITIONING_GUIDE_MASKED`; ConditioningRack's MASKED_FAMILIES mirrors it). Z-676: their
 * default control letter is the masked route VG, because on V the always-on spatial expansion does not expand (the grey
 * margin is unmasked reference content). FastH3 Omni is not one of them: VG there is a 422, so it keeps V.
 */
export const MASKED_GUIDE_FAMILIES: ReadonlySet<string> = new Set(["h3_eros", "h3_fl2va"]);

/**
 * The letter a dropped or picked clip is written under (Z-676, owner word 23:01): "VG" on the raw family and on the masked
 * H3 families, "V" (control image) elsewhere.
 */
export function controlLetterFor(family: string | null | undefined): GuideMode {
  if (isRawGuideFamily(family)) return "VG";
  if (typeof family === "string" && MASKED_GUIDE_FAMILIES.has(family)) return "VG";
  return "V";
}

/** The gateway's own cap on sampled pictures (`MAX_GUIDE_FRAMES` in backend/app/main.py). */
export const MAX_GUIDE_FRAMES = 64;

/** Nothing to sample, everything to sample: clamp a requested count onto what the rack may send. */
export function clampSampleCount(count: number): number {
  if (!Number.isFinite(count)) return 24;
  return Math.min(MAX_GUIDE_FRAMES, Math.max(1, Math.round(count)));
}

/**
 * Is this a still picture, rather than a clip to sample? (Z-170)
 *
 * The control slot takes both: a clip is sampled into stills in this browser, a photo is already one still and
 * goes as a single control frame. The decision is the browser's own MIME type, and any `image/*` counts - the
 * picker's `accept` list is a hint, not the rule, and a picture dropped from a folder (a gif, an avif) is still
 * a picture the engine's own loader can open. An unknown or empty type is not a picture, so it goes down the
 * clip path where `sampleVideoFrames` can refuse it honestly instead of a still being invented from bytes
 * nothing can decode.
 */
export function isStillImage(file: { type?: string } | null | undefined): boolean {
  const type = typeof file?.type === "string" ? file.type.toLowerCase() : "";
  return type.startsWith("image/");
}

/** How many pictures a clip of `seconds` at `fps` should be sampled into (one per frame, capped). */
export function sampleCountFor(seconds: number, fps: number): number {
  const frames = Math.round((Number.isFinite(seconds) ? seconds : 0) * (Number.isFinite(fps) ? fps : 24));
  if (frames <= 0) return clampSampleCount(24);
  return clampSampleCount(frames);
}

// -----------------------------------------------------------------------------------------------------------
// The FastH3 reference picker (Z-668; Argon msg-528/530)
//
// FastH3 Omni is the one family whose handler takes reference pictures ("Use Reference Images"). The picker sends
// them as `image_refs`, and their size as `image_refs_relative_size` on every FastH3 job, so a run never leans on
// the handler's silent default. The gateway mirrors these limits (main.py REFERENCE_FAMILIES, MAX_IMAGE_REFS).
// -----------------------------------------------------------------------------------------------------------

/** The families whose handler takes reference pictures. Mirrors the gateway's REFERENCE_FAMILIES. */
export const REFERENCE_FAMILIES: ReadonlySet<string> = new Set(["h3_fasth3_omni", "h3_fasth3_omni_w4a8"]);
/** At most this many reference pictures: the H3 pipeline's own limit. Mirrors the gateway's MAX_IMAGE_REFS. */
export const MAX_IMAGE_REFS = 9;
/** The handler's declared range for the picture size, as a percent of the output. */
export const REFERENCE_SIZE_MIN = 50;
export const REFERENCE_SIZE_MAX = 400;
/** The handler's own default; the studio sends it explicitly on every FastH3 job. */
export const REFERENCE_SIZE_DEFAULT = 100;
/** The longest side a reference picture is sent at. A phone photo is far larger than any output, and the engine scales it down. */
export const REFERENCE_LONG_SIDE_PX = 1536;

/** Does this checkpoint take reference pictures? */
export function takesReferencePictures(family: string | null | undefined): boolean {
  return typeof family === "string" && REFERENCE_FAMILIES.has(family);
}

/**
 * The reference fields a run sends (Z-668): none unless the family takes reference pictures and the route does not
 * refuse images. On FastH3 the size always travels, so the default 100 is said, not assumed. The pictures travel only
 * when there are some, capped at MAX_IMAGE_REFS and kept to picture data URLs.
 */
export function referenceFields(
  family: string | null | undefined,
  refs: readonly string[],
  size: number,
  refused: boolean
): { imageRefs?: string[] | null; imageRefsRelativeSize?: number } {
  if (refused || !takesReferencePictures(family)) return {};
  const pictures = refs.filter((r) => typeof r === "string" && r.startsWith("data:image/")).slice(0, MAX_IMAGE_REFS);
  const clamped = Number.isFinite(size)
    ? Math.round(Math.min(REFERENCE_SIZE_MAX, Math.max(REFERENCE_SIZE_MIN, size)))
    : REFERENCE_SIZE_DEFAULT;
  return { imageRefs: pictures.length > 0 ? pictures : null, imageRefsRelativeSize: clamped };
}

/** What the rack will send, or null when it is empty. */
export interface RackPayload {
  imageEndUrl: string | null;
  guideFrames: string[] | null;
  guideMode: GuideMode;
}

export function rackPayload(
  imageEndUrl: string | null,
  guideFrames: readonly string[],
  guideMode: GuideMode
): RackPayload | null {
  const frames = guideFrames.filter((f) => typeof f === "string" && f.length > 0);
  // Z-824 (the owner's word on the row, 11-11): "No control" means the clip does not leave the browser.
  // A held clip with no chosen mode sends nothing, exactly as with no clip held; the rack keeps the
  // stills, so picking a mode sends them again. The end picture is not the clip: it still travels with
  // the guide mode empty.
  const clipTravels = frames.length > 0 && guideMode !== "";
  if (!imageEndUrl && !clipTravels) return null;
  return {
    imageEndUrl,
    guideFrames: clipTravels ? frames.slice(0, MAX_GUIDE_FRAMES) : null,
    // a mode without a clip means nothing: the engine refuses it, so it is dropped here
    guideMode: clipTravels ? guideMode : "",
  };
}

// -----------------------------------------------------------------------------------------------------------
// The rack's width budget (Z-133)
//
// The rack has to fit a 360 px phone without a horizontal scrollbar (`scrollWidth == innerWidth`), which means
// its columns must be able to shrink to nothing and its slots must be allowed to truncate. The stylesheet does
// that with `grid-template-columns: repeat(2, minmax(0, 1fr))` and `min-width: 0` on the pick; these numbers
// are the same budget written down, so `tools/ops/probe_h3_rack.mjs` can prove the arithmetic against the CSS
// instead of trusting a screenshot taken on one machine.
// -----------------------------------------------------------------------------------------------------------

/** The narrowest viewport the rack must survive, in CSS px (the phone sheet). */
export const RACK_NARROW_VIEWPORT_PX = 360;

/** `.deck-body`'s horizontal padding, each side. */
export const DECK_BODY_PAD_PX = 16;

/** The deck's own left border, which sits inside the sheet's width. */
export const DECK_BORDER_PX = 1;

/** `.rack`'s column gap. */
export const RACK_GAP_PX = 6;

/** Columns in `.rack`'s grid (first frame, last frame; the control clip spans both). */
export const RACK_COLUMNS = 2;

/** Width the rack's grid may occupy at `viewport` px, after the deck's padding and border. */
export function rackContentWidth(viewport: number = RACK_NARROW_VIEWPORT_PX): number {
  return viewport - DECK_BODY_PAD_PX * 2 - DECK_BORDER_PX;
}

/** Width of one rack column at `viewport` px: the tracks are `1fr`, so this is what each slot really gets. */
export function rackColumnWidth(viewport: number = RACK_NARROW_VIEWPORT_PX): number {
  const tracks = rackContentWidth(viewport) - RACK_GAP_PX * (RACK_COLUMNS - 1);
  return tracks / RACK_COLUMNS;
}

/**
 * "First frame · last frame · 24 control frames (V)": what the rack holds, in one line.
 *
 * The first frame counts: a slot the director filled in the rack is a choice about the shot, and a summary that
 * said "nothing but the prompt" while a first frame sat in the rack was simply wrong. `firstFrameUrl` is
 * optional so the older two-argument call still reads as it did.
 */
export function rackSummary(
  endUrl: string | null,
  guideFrames: readonly string[],
  guideMode: GuideMode,
  firstFrameUrl: string | null = null,
  family: string | null = null
): string {
  const parts: string[] = [];
  if (firstFrameUrl) parts.push("first frame");
  if (endUrl) parts.push("last frame");
  if (guideFrames.length > 0) {
    const mode = guideModesFor(family).find((m) => m.id === guideMode)?.label ?? "no control";
    parts.push(`${guideFrames.length} control frame${guideFrames.length === 1 ? "" : "s"} (${mode})`);
  }
  return parts.length > 0 ? parts.join(" · ") : "nothing but the prompt";
}

/**
 * Sample `file` into `count` evenly spaced JPEG stills (data URLs). Browser-only: it seeks a hidden
 * `<video>` and draws each frame onto a canvas. Resolves to [] when the file cannot be decoded.
 */
export async function sampleVideoFrames(file: File, count: number): Promise<string[]> {
  const wanted = clampSampleCount(count);
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.src = url;
  video.preload = "auto";
  try {
    const ready = await new Promise<boolean>((resolve) => {
      video.onloadeddata = () => resolve(true);
      video.onerror = () => resolve(false);
      window.setTimeout(() => resolve(video.videoWidth > 0), 8000);
    });
    if (!ready || video.videoWidth === 0) return [];
    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
    const canvas = document.createElement("canvas");
    const longest = 512; // the control frame is resized anyway; keep the payload small
    const scale = Math.min(1, longest / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) return [];
    const frames: string[] = [];
    for (let i = 0; i < wanted; i += 1) {
      // the last sample sits just before the end, which some decoders refuse to seek to
      const at = Math.min(duration - 0.02, (duration * i) / wanted);
      const seeked = await new Promise<boolean>((resolve) => {
        const done = () => resolve(true);
        video.onseeked = done;
        window.setTimeout(() => resolve(video.readyState >= 2), 4000);
        video.currentTime = Math.max(0, at);
      });
      if (!seeked) break;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      frames.push(canvas.toDataURL("image/jpeg", 0.8));
    }
    return frames;
  } catch {
    return [];
  } finally {
    URL.revokeObjectURL(url);
    video.src = "";
  }
}
