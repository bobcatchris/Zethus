// The conditioning rack (owner msg-010, Z-051; H3 slots and presets Z-133). What the clip starts from and
// what it should follow:
//
//   First frame  - image_start. Normally the composer's conditioning slot (a still on the stage, a dropped
//                  photo); a dropzone here overrides it, and clearing puts the composer's still back.
//   Last frame   - image_end. A dropzone of its own: first-to-last-frame video (Wan FLF2V, MiniMax H3 FL2VA).
//   Control clip - a video the browser samples into stills (motion, pose, depth); sent as `guide_frames`
//                  A dropped photo is already one still (Z-170): it goes as a single control frame, unsampled.
//   Guide mode   - No control / Control image / Control with masked denoising (the wire's video_prompt_type)
//
// The rack used to pin the H3 shape and length here too (Z-133). It does not any more (Z-163): those are the
// inspector's own Format and Length rows, and a second copy of a control is a second thing that can disagree
// with the first. The rack set the composer's aspect when its shape chip was pressed, but nothing moved the
// rack's shape when an aspect chip was pressed - so on an H3 checkpoint the Format row stayed lit on a frame
// the run did not use, and offered 1:1, 4:3 and 2.39:1, which are legal pixels for H3 but not among the three
// frames its own table offers. The frame is chosen where it is read out; the rack conditions that frame.
//
// The rack says what the selected checkpoint can take before the run, so a control that a family would
// silently ignore is refused here rather than looking accepted and doing nothing.
import { useEffect, useRef, useState, type DragEvent as ReactDragEvent } from "react";
import { ArrowLeftRight, Film, Flag, ImagePlus, Trash2, X } from "lucide-react";
import {
  clampSampleCount,
  computeOutpaintPreview,
  controlLetterFor,
  guideModesFor,
  isRawGuideFamily,
  isStillImage,
  rackSummary,
  sampleCountFor,
  sampleVideoClip,
  takesOutpaint,
  type GuideMode,
} from "@/lib/conditioning";
import { clipOptions, isH3Family } from "@/lib/clipLength";
import { routeRefusesGuides, routeRefusesImages, workerRouteNote } from "@/lib/routeLimits";
import type { ModelRoute } from "@/types/zethus";
import type { ClipSpec } from "@/types/zethus";
import { useRackStore } from "@/store/useRackStore";
import { ReferencePicker } from "./ReferencePicker";
import { SpatialOutpaintPanel } from "./SpatialOutpaintPanel";
import { fileFromItemDrag, readItemDrag } from "@/lib/itemDrag";
import { cn } from "@/lib/utils";
import { h3ControlSampleRefusal } from "@/lib/h3ControlClip";

/** Families whose pipeline takes the rack's payload (mirrors CONDITIONING_* in backend/app/main.py). */
const END_FAMILIES = new Set(["wan22", "h3_eros", "h3_fl2va", "ltx25_distilled", "ltx23_distilled", "sulphur", "ltx25_uncensored", "ltx23_uncensored"]);
// img2img: the native still-image families take a first frame (the core encodes it with its own VAE and runs the
// ladder's tail) but no last frame, so they join the start slot without the end one. dit2d (Krea 2 + Qwen-Image 2.1)
// joined when its pipeline learned the in-core VAE encode + ladder tail; without them here the rack's Start slot
// stayed disabled for those families and Studio img2img silently ran as text-to-image (owner report, 2026-12-13).
const START_ONLY_FAMILIES = new Set([
  "ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid",
  "krea_noct", "krea2_turbo", "krea2_raw",
  "qwen21_base", "qwen21_turbo", "qwen21_noctq",
]);
// Families whose pipeline reads a control clip or image (mirrors CONDITIONING_GUIDE in backend/app/main.py). Its own
// list, not END_FAMILIES: FastH3 Omni (reference-to-video, no end frame) takes a control clip without a last frame
// (M458 Z-641, Z-643). The uncensored LTX pair takes both kinds of frame (Z-673), so it is in END_FAMILIES.
const GUIDE_FAMILIES = new Set([
  "wan22",
  "h3_eros",
  "h3_fl2va",
  "h3_fasth3_omni",
  "h3_fasth3_omni_w4a8",
  "ltx25_distilled",
  "ltx23_distilled",
  "ltx25_uncensored",
  "ltx23_uncensored",
  "sulphur",
]);
const MASKED_FAMILIES = new Set(["h3_eros", "h3_fl2va"]);
export interface ConditioningRackProps {
  /** The engine family of the selected checkpoint, or null while the catalogue has not loaded. */
  family: string | null;
  /** Clip length in frames and the family's rate, for how many stills to sample. */
  frames: number | null;
  fps: number | null;
  /** The checkpoint's frame grid: what the length chips are built from (null while the catalogue has none). */
  clip: ClipSpec | null;
  /** The composer's own first frame (the conditioning still), when the stage has one. */
  firstFrameUrl?: string | null;
  /** The checkpoint's route. The core takes neither a control clip nor a first or last frame on a two-stage route, so
   *  the backend sends those jobs to the Python worker with the reason named (Z-411); the rack shows that note. */
  route?: ModelRoute | null;
  /** Selected output width & height before spatial outpaint expansion (defaults 832x480). */
  selectedWidth?: number;
  selectedHeight?: number;
}

/** Read one dropped or picked picture into a data URL. */
function readPicture(file: File | undefined, done: (url: string) => void): void {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    if (typeof reader.result === "string") done(reader.result);
  };
  reader.readAsDataURL(file);
}

export function ConditioningRack({
  family,
  frames,
  fps,
  clip,
  firstFrameUrl = null,
  route = null,
  selectedWidth = 832,
  selectedHeight = 480,
}: ConditioningRackProps) {
  const startUrl = useRackStore((s) => s.startUrl);
  const endUrl = useRackStore((s) => s.endUrl);
  const guideFrames = useRackStore((s) => s.guideFrames);
  const guideMode = useRackStore((s) => s.guideMode);
  const guideName = useRackStore((s) => s.guideName);
  const guideSourceSize = useRackStore((s) => s.guideSourceSize);
  const outpaintEnabled = useRackStore((s) => s.outpaintEnabled);
  const outpaintFitAspect = useRackStore((s) => s.outpaintFitAspect);
  const outpaintMargins = useRackStore((s) => s.outpaintMargins);
  const sampling = useRackStore((s) => s.sampling);
  const setStart = useRackStore((s) => s.setStart);
  const setEnd = useRackStore((s) => s.setEnd);
  const swap = useRackStore((s) => s.swap);
  const clearEnd = useRackStore((s) => s.clearEnd);
  const setGuide = useRackStore((s) => s.setGuide);
  const setGuideMode = useRackStore((s) => s.setGuideMode);
  const setGuideSourceSize = useRackStore((s) => s.setGuideSourceSize);
  const setSampling = useRackStore((s) => s.setSampling);
  const endInput = useRef<HTMLInputElement>(null);
  const startInput = useRef<HTMLInputElement>(null);
  const guideInput = useRef<HTMLInputElement>(null);
  // Z-682: why the last clip was not sampled (the count the gateway would refuse), shown under the rack; null when none
  const [clipRefusal, setClipRefusal] = useState<string | null>(null);

  useEffect(() => {
    if (guideFrames.length === 0 || guideSourceSize !== null) return;
    let active = true;
    const probe = new Image();
    probe.onload = () => {
      if (active && probe.naturalWidth > 0 && probe.naturalHeight > 0) {
        setGuideSourceSize([probe.naturalWidth, probe.naturalHeight]);
      }
    };
    probe.src = guideFrames[0];
    return () => {
      active = false;
    };
  }, [guideFrames, guideSourceSize, setGuideSourceSize]);

  const takesEnd = family !== null && END_FAMILIES.has(family);
  // The family list says which pipelines condition on a first or last frame. The route no longer refuses one for a
  // named family (Z-411, routeLimits.ts): a frame the route does not take gets the job refused by the gateway, and the
  // note below says so. The uncensored pair is in END_FAMILIES too (Z-673); whether its route takes the picture is the
  // route record's own (`first_frame` / `last_frame`).
  const imagesRefused = routeRefusesImages(route, family);
  const takesFrames = takesEnd && !imagesRefused;
  // The start slot: the frame families, plus the img2img ones (a first frame alone).
  const takesStart = ((takesEnd || (family !== null && START_ONLY_FAMILIES.has(family))) && !imagesRefused) as boolean;
  // The family says which pipeline reads a guide. The route does not refuse one for a named family (Z-411): a clip on
  // a core route gets the job refused by the gateway, and the note below says so.
  const guidesRefused = routeRefusesGuides(route, family);
  const familyTakesGuide = family !== null && GUIDE_FAMILIES.has(family);
  const takesGuide = familyTakesGuide && !guidesRefused;
  const takesMasked = family !== null && MASKED_FAMILIES.has(family);
  const h3 = isH3Family(family);
  const outpaintSupported = takesOutpaint(family) && guideFrames.length > 0 && (guideMode === "V" || guideMode === "VG");
  const outpaintPreview = outpaintSupported
    ? computeOutpaintPreview({
        family,
        guideMode,
        sourceSize: guideSourceSize,
        selectedWidth,
        selectedHeight,
        enabled: outpaintEnabled,
        fitAspect: outpaintFitAspect,
        margins: outpaintMargins,
      })
    : null;

  // The first frame the run will really use: the rack's own drop, else the composer's conditioning still.
  const effectiveStart = startUrl ?? firstFrameUrl;
  const startOverridden = startUrl !== null;
  // What a run carrying this rack lands on: a note when the gateway refuses the job for what the core would not take (Z-411).
  const workerNote = workerRouteNote(route, family, {
    still: effectiveStart !== null || endUrl !== null,
    guide: guideFrames.length > 0,
  });

  const readClip = async (file: File | undefined) => {
    // The button is disabled when the family cannot take a guide, and a drop has to obey the same rule: the
    // dropzone is the wider gesture, and a drop that filled the slot on a checkpoint the picker refuses would
    // leave a guide in the payload that the run cannot use (Z-170).
    if (!file || !takesGuide) return;
    setClipRefusal(null);
    setSampling(true);
    try {
      if (isStillImage(file)) {
        readPicture(file, (dataUrl) => {
          if (dataUrl) {
            setGuide([dataUrl], file.name);
            setGuideMode(controlLetterFor(family));
            setGuideSourceSize(null);
            const probe = new Image();
            probe.onload = () => {
              if (probe.naturalWidth > 0 && probe.naturalHeight > 0) {
                setGuideSourceSize([probe.naturalWidth, probe.naturalHeight]);
              }
            };
            probe.src = dataUrl;
          }
        });
        return;
      }
      const seconds = frames !== null && fps !== null && fps > 0 ? frames / fps : 5;
      // Z-682: on an H3 control video the sampled count is the count the gateway checks. A count off the rule is named here
      // and the clip is not sampled, rather than clamped to the 64-picture cap and refused at submit. The mode is the one
      // the clip will carry (setGuideMode below); the decision is the lib's, pinned by value.
      const problem = h3ControlSampleRefusal(family, controlLetterFor(family), seconds, fps, clip ? clipOptions(clip, family) : null);
      if (problem !== null) {
        setClipRefusal(problem);
        return;
      }
      const count = sampleCountFor(seconds, fps ?? 24);
      const { frames: sampled, sourceSize } = await sampleVideoClip(file, clampSampleCount(count));
      if (sampled.length > 0) {
        setGuide(sampled, file.name);
        setGuideMode(controlLetterFor(family));
        setGuideSourceSize(sourceSize);
      }
    } finally {
      setSampling(false);
    }
  };

  /** A slot takes a dropped picture: drag-and-drop is the gesture the slots are named for. */
  const dropOn = (slot: "start" | "end") => (event: ReactDragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    // Each slot's own permission: the button beside it reads the same gate (takesStart or takesFrames), so a drop is
    // not a way around it.
    const slotOpen = slot === "start" ? takesStart : takesFrames;
    // Z-651: a gallery or stage thumbnail is read the same way as an OS file (the same picture rule below)
    const dropped = readItemDrag(event.dataTransfer);
    if (dropped) {
      void fileFromItemDrag(dropped).then((file) => {
        if (!file || !slotOpen || !isStillImage(file)) return;
        readPicture(file, slot === "start" ? setStart : setEnd);
      });
      return;
    }
    const file = event.dataTransfer.files?.[0];
    if (!file || !slotOpen || !isStillImage(file)) return;
    readPicture(file, slot === "start" ? setStart : setEnd);
  };

  const dropControl = (event: ReactDragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    // Z-651: a gallery or stage item fills the control slot as a file would (readClip keeps the family's guide rule)
    const dropped = readItemDrag(event.dataTransfer);
    if (dropped) {
      void fileFromItemDrag(dropped).then((file) => {
        if (file) void readClip(file);
      });
      return;
    }
    const file = event.dataTransfer.files?.[0];
    if (!file) return;
    void readClip(file);
  };

  return (
    <section className="deck-sec" aria-label="Conditioning rack">
      <div className="deck-label">
        <span>Conditioning rack</span>
        <span className="spacer" />
        {takesFrames && (effectiveStart !== null || endUrl !== null) && (
          <button
            type="button"
            className="tool sm rack-swap"
            title="Swap the first and last frame"
            aria-label="Swap the first and last frame"
            onClick={swap}
          >
            <ArrowLeftRight className="size-3" aria-hidden="true" />
          </button>
        )}
        <span className="deck-meta">
          {rackSummary(endUrl, guideFrames, guideMode, startOverridden ? startUrl : null, family)}
        </span>
      </div>

      <div className="rack">
        {/* First frame (image_start) */}
        <div
          className={cn("rack-slot", effectiveStart && "filled", startOverridden && "override")}
          onDragOver={(e) => e.preventDefault()}
          onDrop={dropOn("start")}
        >
          <button
            type="button"
            className="rack-pick"
            disabled={!takesStart}
            title={
              takesStart
                ? startOverridden
                  ? "Drop a picture here to replace the first frame (image_start)"
                  : firstFrameUrl
                    ? "The first frame comes from the stage's conditioning still; drop a picture here to use another"
                    : "Drop a picture here to set the clip's first frame (image_start)"
                : h3
                    ? "This H3 model is reference-to-video: the gateway refuses a first frame, so none is offered"
                    : "This checkpoint cannot take a first frame"
            }
            onClick={() => startInput.current?.click()}
          >
            {effectiveStart ? <img src={effectiveStart} alt="First frame" /> : <ImagePlus className="size-4" aria-hidden="true" />}
            <span>{effectiveStart ? "First frame" : "Add first frame"}</span>
          </button>
          {startOverridden && (
            <button
              type="button"
              className="rack-clear"
              title={firstFrameUrl ? "Clear the drop (the stage's still becomes the first frame again)" : "Clear the first frame"}
              aria-label="Clear the first frame"
              onClick={() => clearEnd("start")}
            >
              <X className="size-3.5" />
            </button>
          )}
          <input
            ref={startInput}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) => {
              readPicture(e.target.files?.[0], setStart);
              e.currentTarget.value = "";
            }}
          />
        </div>

        {/* Last frame (image_end) */}
        <div
          className={cn("rack-slot", endUrl && "filled")}
          onDragOver={(e) => e.preventDefault()}
          onDrop={dropOn("end")}
        >
          <button
            type="button"
            className="rack-pick"
            disabled={!takesFrames}
            title={
              takesFrames
                ? "Drop a picture here to set the clip's last frame (first-to-last-frame video)"
                : h3
                  ? "FastH3 Omni is reference-to-video: it takes no last frame (image_end), and the gateway refuses one"
                  : "This checkpoint cannot take a last frame; pick a family that does (Wan 2.2, MiniMax H3, LTX, Sulphur)"
            }
            onClick={() => endInput.current?.click()}
          >
            {endUrl ? <img src={endUrl} alt="Last frame" /> : <Flag className="size-4" aria-hidden="true" />}
            <span>{endUrl ? "Last frame" : "Add last frame"}</span>
          </button>
          {endUrl && (
            <button
              type="button"
              className="rack-clear"
              title="Clear the last frame"
              aria-label="Clear the last frame"
              onClick={() => clearEnd("end")}
            >
              <X className="size-3.5" />
            </button>
          )}
          <input
            ref={endInput}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) => {
              readPicture(e.target.files?.[0], setEnd);
              e.currentTarget.value = "";
            }}
          />
        </div>

        {/* Control clip or image */}
        <div
          className={cn("rack-slot wide", guideFrames.length > 0 && "filled")}
          onDragOver={(e) => e.preventDefault()}
          onDrop={dropControl}
        >
          <button
            type="button"
            className="rack-pick"
            disabled={!takesGuide || sampling}
            title={
              takesGuide
                ? "Drop a clip or photo to control motion, pose, or depth"
                : "This checkpoint cannot take a control clip or image"
            }
            onClick={() => guideInput.current?.click()}
          >
            {guideFrames.length > 0 ? (
              <>
                <img src={guideFrames[0]} alt="" />
                {guideFrames.length === 1 && <span className="rack-chip">IMG</span>}
              </>
            ) : (
              <Film className="size-4" aria-hidden="true" />
            )}
            <span>
              {sampling
                ? "Sampling..."
                : guideFrames.length === 1
                  ? `${guideName || "Control image"} · 1 image`
                  : guideFrames.length > 1
                    ? `${guideName || "Control clip"} · ${guideFrames.length} frames`
                    : "Add control image or clip"}
            </span>
          </button>
          {guideFrames.length > 0 && (
            <button
              type="button"
              className="rack-clear"
              title="Clear the control image or clip"
              aria-label="Clear the control image or clip"
              onClick={() => {
                setGuide([], "");
                setGuideMode("");
                setGuideSourceSize(null);
              }}
            >
              <Trash2 className="size-3.5" />
            </button>
          )}
          <input
            ref={guideInput}
            type="file"
            accept="video/mp4,video/webm,video/quicktime,image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) => {
              void readClip(e.target.files?.[0]);
              e.currentTarget.value = "";
            }}
          />
        </div>
      </div>

      <div className="chips" role="radiogroup" aria-label="Guide mode">
        {guideModesFor(family).map((mode) => {
          // "VG" is masked denoising on the H3 families and Raw Format on the uncensored LTX pair (both take the clip)
          const vgAllowed = isRawGuideFamily(family) ? takesGuide : takesMasked;
          const disabled = mode.id === "" ? false : mode.id === "VG" ? !vgAllowed : !takesGuide;
          return (
            <button
              key={mode.id || "none"}
              type="button"
              role="radio"
              aria-checked={guideMode === mode.id}
              disabled={disabled || (mode.id !== "" && guideFrames.length === 0)}
              title={disabled ? `${mode.label} is not available for this checkpoint` : mode.hint}
              onClick={() => setGuideMode(mode.id as GuideMode)}
              className={cn("tool sm", guideMode === mode.id && "on")}
            >
              {mode.label}
            </button>
          );
        })}
      </div>

      {outpaintSupported && (
        <SpatialOutpaintPanel sourceSize={guideSourceSize} preview={outpaintPreview} />
      )}

      {/* Z-668: FastH3's reference pictures (its own picker; it shows for that family alone) */}
      <ReferencePicker family={family} disabled={imagesRefused} route={route} />

      {workerNote !== null && (
        <p className="deck-note" role="note" data-rack-worker-route>
          {workerNote}
        </p>
      )}

      {/* Z-669: FastH3 is not declared for spatial outpainting, so its control clip is stretched to the resolution (the true reason) */}
      {(family === "h3_fasth3_omni" || family === "h3_fasth3_omni_w4a8") && guideFrames.length > 0 && (
        <p className="deck-note" role="note" data-rack-h3-outpaint>
          FastH3 Omni has no spatial outpainting: a control clip of another shape is stretched to the selected resolution.
        </p>
      )}

      {clipRefusal !== null && (
        <p className="deck-note" role="note" data-rack-clip-refusal>
          {clipRefusal}
        </p>
      )}

      <p className="deck-note">
        {h3
          ? "H3 takes 17n + 5 frames and sides that are multiples of 16. The frame and the length are chosen in Format and Length above; this rack conditions that frame, and 45 is not a count on this grid."
          : guideFrames.length === 1
            ? "A dropped photo is one control frame: nothing is sampled, and the run sends that single still under the Control image mode."
            : guideFrames.length > 1
              ? "The clip is sampled into stills in this browser; the engine follows them, it does not re-read the video."
              : "First frame comes from the conditioning slot or a dropped photo. A control clip is sampled into stills here, frame by frame."}
      </p>
    </section>
  );
}
