// The images block (owner msg-010, Z-051; H3 slots and presets Z-133; one block at the top of the panel, owner msg-59/60).
// What the clip starts from and what it should follow:
//
//   First image  - image_start. Normally the composer's conditioning slot (a still on the stage, a dropped
//                  photo); a dropzone here overrides it, and clearing the slot clears both. On a still checkpoint
//                  it is the only slot: the picture the next image is drawn from (Z-168).
//   Last image   - image_end. A dropzone of its own: first-to-last-frame video (Wan FLF2V, MiniMax H3 FL2VA).
//   Control      - a video the browser samples into stills (motion, pose, depth); sent as `guide_frames`
//                  A dropped photo is already one still (Z-170): it goes as a single control frame, unsampled.
//   Control mode - No control / Control image / Control with masked denoising (the wire's video_prompt_type);
//                  a row that appears once something is in the control slot, and lists what the model can do.
//
// A slot the selected checkpoint cannot use is not drawn (owner msg-59: "remove ... if it is unsupported"; msg-60 kept
// the list of what the native engine cannot do yet on the board as parked cards), except while it still holds a
// picture, so a picture left over from another model can be cleared. The notes that used to sit under the slots are
// behind the "?" in the label; the one that matters before a run - a picture that moves the job to the old worker -
// keeps a line of its own.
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
import { useRef, type DragEvent as ReactDragEvent } from "react";
import { ArrowLeftRight, Film, Flag, ImagePlus, Trash2, X } from "lucide-react";
import { Dropdown } from "@/components/common/Dropdown";
import { HelpTip } from "@/components/common/HelpTip";
import {
  GUIDE_MODES,
  clampSampleCount,
  isStillImage,
  sampleCountFor,
  sampleVideoFrames,
  type GuideMode,
} from "@/lib/conditioning";
import { isH3Family } from "@/lib/clipLength";
import {
  GUIDES_REFUSAL,
  imagesRefusal,
  rackFrameNote,
  routeFailsOnImages,
  routeHoldsFirstFrame,
  routeHoldsLastFrame,
  routeMovesImagesToWorker,
  routeRefusesGuides,
} from "@/lib/routeLimits";
import type { ModelRoute } from "@/types/zethus";
import type { ClipSpec } from "@/types/zethus";
import { useRackStore } from "@/store/useRackStore";
import { cn } from "@/lib/utils";

/** Families whose pipeline takes the rack's payload (mirrors CONDITIONING_* in backend/app/main.py). */
// The uncensored LTX checkpoints run the same worker LTX pipeline as the distilled ones, which takes a last frame; a control clip
// stays on the older list (nothing has judged one on them). The gateway's CONDITIONING_IMAGE_END is the same list.
const END_FAMILIES = new Set(["wan22", "h3_eros", "h3_fl2va", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va", "h3_ref2va_w4a8", "ltx25_distilled", "ltx23_distilled", "sulphur", "ltx25_uncensored", "ltx23_uncensored"]);
const GUIDE_FAMILIES = new Set(["wan22", "h3_eros", "h3_fl2va", "h3_fl2va_w4a8", "ltx25_distilled", "ltx23_distilled", "sulphur"]);
const MASKED_FAMILIES = new Set(["h3_eros", "h3_fl2va", "h3_fl2va_w4a8"]);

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
  /** The checkpoint's route: the core refuses a control clip on every native or hybrid route (Z-273), and a
   *  first or last frame on the two-stage one; the gateway moves a job with a frame to the Python worker (Z-411),
   *  so the frame slots stay on unless the route is forced native (Z-275). */
  route?: ModelRoute | null;
  /** A still-image checkpoint: one slot, the picture the next image is drawn from (optional). */
  imageMode?: boolean;
  /** Called when the first image is cleared, so the deck can forget the stage's still that was filling it. */
  onClearFirst?: (() => void) | null;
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
  imageMode = false,
  onClearFirst = null,
}: ConditioningRackProps) {
  const startUrl = useRackStore((s) => s.startUrl);
  const endUrl = useRackStore((s) => s.endUrl);
  const guideFrames = useRackStore((s) => s.guideFrames);
  const guideMode = useRackStore((s) => s.guideMode);
  const guideName = useRackStore((s) => s.guideName);
  const sampling = useRackStore((s) => s.sampling);
  const setStart = useRackStore((s) => s.setStart);
  const setEnd = useRackStore((s) => s.setEnd);
  const swap = useRackStore((s) => s.swap);
  const clearEnd = useRackStore((s) => s.clearEnd);
  const setGuide = useRackStore((s) => s.setGuide);
  const setGuideMode = useRackStore((s) => s.setGuideMode);
  const setSampling = useRackStore((s) => s.setSampling);
  const endInput = useRef<HTMLInputElement>(null);
  const startInput = useRef<HTMLInputElement>(null);
  const guideInput = useRef<HTMLInputElement>(null);

  const takesEnd = family !== null && END_FAMILIES.has(family);
  // The family list says which pipelines condition on a first or last frame; the route says whether the job can
  // carry one at all. The core dispatches on the family (`ipc_engine.cpp:637-640`): the two-stage validator
  // refuses `image_start`/`image_end` outright (`:476`), the H3 validator takes both through their staged latents
  // (`:528`/`:531`). The job does not die there any more: the gateway's route decision reads what the request
  // carries and sends a job with a frame to the Python worker (Z-411), so `ltx25_distilled` on the core takes a
  // frame and runs on the worker, and the rack says so. Only a route forced native (`route.forced`) skips that
  // decision, hands the core the job as it is and has it refused after the queue wait (Z-275): those slots stay off.
  const imagesRefused = routeFailsOnImages(route, family);
  // A core that takes a picture itself keeps the job on the core: the worker's video encoder turns the picture into
  // latents and the C++ engine renders the clip. Each picture has a stage of its own on the route (`first_frame`
  // replaces the clip's first frame, `last_frame` guides the clip with its last), claimed apart, so a route can hold
  // either, both or neither, and only a picture the route does not take moves the job to the worker.
  // Everything else about the slots is as before.
  const firstFrameOnCore = routeHoldsFirstFrame(route, family);
  const lastFrameOnCore = routeHoldsLastFrame(route, family);
  const startToWorker = routeMovesImagesToWorker(route, family, "start");
  const endToWorker = routeMovesImagesToWorker(route, family, "end");
  const takesFrames = takesEnd && !imagesRefused;
  // A still checkpoint draws its next picture from one reference photo (Z-168): the first slot, and the only one.
  const takesStart = imageMode || takesFrames;
  // what the pickers add to their tooltip when a frame moves the job off the core
  const workerTail = " - the job then runs on the Python worker";
  const startTail = startToWorker ? workerTail : firstFrameOnCore ? " - the C++ engine holds the clip's first frame at it" : "";
  const endTail = endToWorker ? workerTail : lastFrameOnCore ? " - the C++ engine guides the clip with it" : "";
  // The family list says which pipeline reads a guide; the route says whether the job can carry one. `h3_fl2va` and
  // `ltx25_distilled` are both on the family list and both run on the core, which refuses guide frames outright
  // (routeLimits.ts, ipc_engine.cpp:479/:538) - so a control clip there is a job that fails after the queue wait.
  const guidesRefused = routeRefusesGuides(route);
  const familyTakesGuide = family !== null && GUIDE_FAMILIES.has(family);
  const takesGuide = familyTakesGuide && !guidesRefused;
  const takesMasked = family !== null && MASKED_FAMILIES.has(family);
  const h3 = isH3Family(family);

  // The first frame the run will really use: the rack's own drop, else the composer's conditioning still.
  const effectiveStart = startUrl ?? firstFrameUrl;
  const startOverridden = startUrl !== null;
  // the one note under the slots about where a clip with the pictures in them runs (null: nothing to say)
  const frameNote = takesEnd && !imageMode ? rackFrameNote(route, family, { start: effectiveStart !== null, end: endUrl !== null }) : null;

  // Which slots are drawn: the ones this checkpoint can use, and any that still holds a picture.
  const showStart = takesStart || effectiveStart !== null;
  const showEnd = !imageMode && (takesFrames || endUrl !== null);
  const showControl = !imageMode && (takesGuide || guideFrames.length > 0);
  const columns = [showStart, showEnd, showControl].filter(Boolean).length;
  const added = (effectiveStart !== null ? 1 : 0) + (showEnd && endUrl !== null ? 1 : 0) + (guideFrames.length > 0 ? 1 : 0);
  // three slots share a row: short names; fewer: room for the full ones
  const startName = imageMode ? "Image" : columns === 3 ? "First" : "First image";
  const endName = columns === 3 ? "Last" : "Last image";

  const readClip = async (file: File | undefined) => {
    // The button is disabled when the family cannot take a guide, and a drop has to obey the same rule: the
    // dropzone is the wider gesture, and a drop that filled the slot on a checkpoint the picker refuses would
    // leave a guide in the payload that the run cannot use (Z-170).
    if (!file || !takesGuide) return;
    setSampling(true);
    try {
      if (isStillImage(file)) {
        readPicture(file, (dataUrl) => {
          if (dataUrl) {
            setGuide([dataUrl], file.name);
            setGuideMode("V");
          }
        });
        return;
      }
      const seconds = frames !== null && fps !== null && fps > 0 ? frames / fps : 5;
      const count = sampleCountFor(seconds, fps ?? 24);
      const sampled = await sampleVideoFrames(file, clampSampleCount(count));
      if (sampled.length > 0) {
        setGuide(sampled, file.name);
        setGuideMode("V");
      }
    } finally {
      setSampling(false);
    }
  };

  /** A slot takes a dropped picture: drag-and-drop is the gesture the slots are named for. */
  const dropOn = (slot: "start" | "end") => (event: ReactDragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    const file = event.dataTransfer.files?.[0];
    // Same permission the button beside it carries (its disabled prop reads takesStart / takesFrames): a drop is
    // not a way around it.
    if (!file || !(slot === "start" ? takesStart : takesFrames) || !isStillImage(file)) return;
    readPicture(file, slot === "start" ? setStart : setEnd);
  };

  const dropControl = (event: ReactDragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    const file = event.dataTransfer.files?.[0];
    if (!file) return;
    void readClip(file);
  };

  if (columns === 0) return null;

  // The modes this checkpoint can do with what is in the control slot; the picked one is always named.
  const modes = GUIDE_MODES.filter((mode) => mode.id === "" || (mode.id === "VG" ? takesMasked : takesGuide));
  const modeLabel = GUIDE_MODES.find((mode) => mode.id === guideMode)?.label ?? "No control";

  return (
    <section className="deck-sec" aria-label="Images">
      <div className="deck-label">
        <span>{imageMode ? "Image" : "Images"}</span>
        <HelpTip label="About the images">
          {imagesRefused && takesEnd && (
            <p className="deck-note" role="note" data-rack-images-refused>
              This checkpoint's route is forced to the native core's two-stage route, which takes no first or last frame:
              a frame here would fail the job after the queue wait, so both slots are off. {imagesRefusal(family)}
            </p>
          )}

          {(family === "h3_fasth3_omni" || family === "h3_fasth3_omni_w4a8") && takesFrames && (
            <p className="deck-note" role="note" data-rack-omni-frames>
              FastH3 Omni learned from reference pictures. A first or last frame on it is handed to the C++ engine as a
              staged picture, and neither has been judged for quality on this card yet: look at the clip before you
              trust it.
            </p>
          )}

          {frameNote !== null && frameNote.where === "worker" && (
            <p className="deck-note" role="note" data-rack-images-worker>
              {frameNote.text}
            </p>
          )}

          {frameNote !== null && frameNote.where === "core" && (
            <p className="deck-note" role="note" data-rack-frames-core>
              {frameNote.text}
            </p>
          )}

          {guidesRefused && familyTakesGuide && (
            <p className="deck-note" role="note" data-rack-guides-refused>
              This checkpoint runs on the native core, which has no guide frames: a control clip would fail the job
              after the queue wait, so the slot is off. {GUIDES_REFUSAL}
            </p>
          )}

          <p className="deck-note">
            {imageMode
              ? "The picture the next image is drawn from. Leave it empty to make a new image from the prompt. You can also drop a picture on the stage."
              : h3
                ? "H3 takes 17n + 5 frames and sides that are multiples of 16. The frame and the length are chosen in Format below; this block conditions that frame, and 45 is not a count on this grid."
                : guideFrames.length === 1
                  ? "A dropped photo is one control frame: nothing is sampled, and the run sends that single still under the Control image mode."
                  : guideFrames.length > 1
                    ? "The clip is sampled into stills in this browser; the engine follows them, it does not re-read the video."
                    : "First image comes from the stage's still or a dropped photo. A control clip is sampled into stills here, frame by frame."}
          </p>
        </HelpTip>
        <span className="spacer" />
        {takesFrames && !imageMode && (effectiveStart !== null || endUrl !== null) && (
          <button
            type="button"
            className="tool sm rack-swap"
            title="Swap the first and last image"
            aria-label="Swap the first and last image"
            onClick={swap}
          >
            <ArrowLeftRight className="size-3" aria-hidden="true" />
          </button>
        )}
        <span className="deck-meta">{added > 0 ? `${added} added` : imageMode ? "optional" : "none added"}</span>
      </div>

      <div className={cn("rack", columns === 3 && "three", columns === 1 && "one")}>
        {/* First image (image_start) */}
        {showStart && (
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
                  ? (startOverridden
                      ? "Drop a picture here to replace the first image (image_start)"
                      : firstFrameUrl
                        ? "The first image comes from the stage's still; drop a picture here to use another"
                        : imageMode
                          ? "Drop a picture here to repaint it, or leave it empty for a new image"
                          : "Drop a picture here to set the clip's first image (image_start)") + startTail
                  : imagesRefused
                    ? "This checkpoint's route is forced to the native core's two-stage route, which takes no first or last frame: the job would be refused"
                    : "This checkpoint cannot take a first image"
              }
              onClick={() => startInput.current?.click()}
            >
              {effectiveStart ? <img src={effectiveStart} alt="First image" /> : <ImagePlus className="size-4" aria-hidden="true" />}
              <span>{effectiveStart ? startName : imageMode ? "Add an image to repaint" : columns === 3 ? "First" : "Add first image"}</span>
            </button>
            {effectiveStart !== null && (
              <button
                type="button"
                className="rack-clear"
                title="Clear the first image"
                aria-label="Clear the first image"
                onClick={() => {
                  clearEnd("start");
                  onClearFirst?.();
                }}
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
        )}

        {/* Last image (image_end) */}
        {showEnd && (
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
                  ? "Drop a picture here to set the clip's last image (first-to-last-image video)" + endTail
                  : imagesRefused
                    ? "This checkpoint's route is forced to the native core's two-stage route, which takes no first or last frame: the job would be refused"
                    : "This checkpoint cannot take a last image; pick a family that does (Wan 2.2, MiniMax H3, LTX, Sulphur)"
              }
              onClick={() => endInput.current?.click()}
            >
              {endUrl ? <img src={endUrl} alt="Last image" /> : <Flag className="size-4" aria-hidden="true" />}
              <span>{endUrl ? endName : columns === 3 ? "Last" : "Add last image"}</span>
            </button>
            {endUrl && (
              <button
                type="button"
                className="rack-clear"
                title="Clear the last image"
                aria-label="Clear the last image"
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
        )}

        {/* Control clip or image */}
        {showControl && (
          <div
            className={cn("rack-slot", guideFrames.length > 0 && "filled")}
            onDragOver={(e) => e.preventDefault()}
            onDrop={dropControl}
          >
            <button
              type="button"
              className="rack-pick"
              disabled={!takesGuide || sampling}
              title={
                takesGuide
                  ? guideFrames.length > 0
                    ? `${guideName || (guideFrames.length === 1 ? "Control image" : "Control clip")} - ${guideFrames.length} ${guideFrames.length === 1 ? "image" : "frames"}. Drop another to replace it`
                    : "Drop a clip or photo to control motion, pose, or depth"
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
                  : guideFrames.length > 0
                    ? guideName || (guideFrames.length === 1 ? "Control image" : "Control clip")
                    : "Control"}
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
        )}
      </div>

      {/* a picture that moves the job to the old worker keeps a line of its own: it is the one note that changes what a run costs */}
      {frameNote !== null && frameNote.where === "worker" && (
        <p className="deck-hint" role="status" data-rack-moved>
          This picture moves the job to the old worker.
        </p>
      )}

      {guideFrames.length > 0 && (
        <div className="deck-row ctl" role="group" aria-label="Guide mode">
          <span className="deck-meta">Control mode</span>
          <Dropdown label="Control mode" valueText={modeLabel}>
            {(close) =>
              modes.map((mode) => (
                <button
                  key={mode.id || "none"}
                  type="button"
                  role="option"
                  aria-selected={guideMode === mode.id}
                  title={mode.hint}
                  className={cn("mi", guideMode === mode.id && "on")}
                  onClick={() => {
                    setGuideMode(mode.id as GuideMode);
                    close();
                  }}
                >
                  {mode.label}
                </button>
              ))
            }
          </Dropdown>
          <HelpTip label="About the control mode">
            <p className="deck-note">
              Lists only what this model can do with a control clip: no control, or a control image.
              {takesMasked ? " Control with masked denoising is offered because this is one of the H3 models that can use it." : ""}
            </p>
          </HelpTip>
        </div>
      )}
    </section>
  );
}
