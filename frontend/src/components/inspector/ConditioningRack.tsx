// The conditioning rack (owner msg-010, Z-051; H3 slots and presets Z-133). What the clip starts from and
// what it should follow:
//
//   First frame  - image_start. Normally the composer's conditioning slot (a still on the stage, a dropped
//                  photo); a dropzone here overrides it, and clearing puts the composer's still back.
//   Last frame   - image_end. A dropzone of its own: first-to-last-frame video (Wan FLF2V, MiniMax H3 FL2VA).
//   Control clip - a video the browser samples into stills (motion, pose, depth); sent as `guide_frames`
//   Guide mode   - No control / Control image / Control with masked denoising (the wire's video_prompt_type)
//
// On a MiniMax H3 checkpoint the rack also pins the two rules of the family that a director cannot be left to
// approximate: the shape (both sides a multiple of 16 - `size_snap`) and the length (a count on the 17n + 5
// lattice). The length chips are the exact counts the family is measured at, and 45 is not one of them: it
// reads like two seconds and is off the lattice, so a run asked for it would come back a different length
// than the chip promised.
//
// The rack says what the selected checkpoint can take before the run, so a control that a family would
// silently ignore is refused here rather than looking accepted and doing nothing.
import { useRef, type DragEvent as ReactDragEvent } from "react";
import { ArrowLeftRight, Film, Flag, ImagePlus, Trash2, X } from "lucide-react";
import {
  GUIDE_MODES,
  clampSampleCount,
  rackSummary,
  sampleCountFor,
  sampleVideoFrames,
  type GuideMode,
} from "@/lib/conditioning";
import {
  H3_SIZE_PRESETS,
  clipOptions,
  formatSeconds,
  isH3Family,
  lengthEnvelopeFor,
  sizePresetById,
  type ClipOption,
} from "@/lib/clipLength";
import type { ClipSpec } from "@/types/zethus";
import { useComposerStore } from "@/store/useComposerStore";
import { useRackStore } from "@/store/useRackStore";
import { cn } from "@/lib/utils";

/** Families whose pipeline takes the rack's payload (mirrors CONDITIONING_* in backend/app/main.py). */
const END_FAMILIES = new Set(["wan22", "h3_eros", "h3_fl2va", "ltx25_distilled", "ltx23_distilled", "sulphur"]);
const GUIDE_FAMILIES = END_FAMILIES;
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

export function ConditioningRack({ family, frames, fps, clip, firstFrameUrl = null }: ConditioningRackProps) {
  const startUrl = useRackStore((s) => s.startUrl);
  const endUrl = useRackStore((s) => s.endUrl);
  const guideFrames = useRackStore((s) => s.guideFrames);
  const guideMode = useRackStore((s) => s.guideMode);
  const guideName = useRackStore((s) => s.guideName);
  const sampling = useRackStore((s) => s.sampling);
  const shapeId = useRackStore((s) => s.shape);
  const pinnedFrames = useRackStore((s) => s.frames);
  const setStart = useRackStore((s) => s.setStart);
  const setEnd = useRackStore((s) => s.setEnd);
  const swap = useRackStore((s) => s.swap);
  const clearEnd = useRackStore((s) => s.clearEnd);
  const setGuide = useRackStore((s) => s.setGuide);
  const setGuideMode = useRackStore((s) => s.setGuideMode);
  const setSampling = useRackStore((s) => s.setSampling);
  const setShape = useRackStore((s) => s.setShape);
  const setPinnedFrames = useRackStore((s) => s.setFrames);
  const setAspect = useComposerStore((s) => s.setAspect);
  const setClipSeconds = useComposerStore((s) => s.setClipSeconds);
  const endInput = useRef<HTMLInputElement>(null);
  const startInput = useRef<HTMLInputElement>(null);
  const guideInput = useRef<HTMLInputElement>(null);

  const takesEnd = family !== null && END_FAMILIES.has(family);
  const takesGuide = family !== null && GUIDE_FAMILIES.has(family);
  const takesMasked = family !== null && MASKED_FAMILIES.has(family);
  const h3 = isH3Family(family);

  // The first frame the run will really use: the rack's own drop, else the composer's conditioning still.
  const effectiveStart = startUrl ?? firstFrameUrl;
  const startOverridden = startUrl !== null;
  const activeShape = sizePresetById(shapeId);
  // The lengths this family is rated for, each turned into the count its own grid will really render (H3 up to
  // 5 s, FastH3 Omni 5 to 10 s). One source of truth for the chips and the request.
  const frameRows = clip ? clipOptions(clip, family) : [];
  const activeFrames = frameRows.find((row) => row.frames === pinnedFrames) ?? null;
  const envelope = lengthEnvelopeFor(family);

  const pickShape = (id: string) => {
    const preset = sizePresetById(id);
    setShape(id);
    // the composer's aspect follows the shape, so the two rows never disagree about what is being framed
    if (preset) setAspect(preset.aspect);
  };

  const pickFrames = (row: ClipOption) => {
    setPinnedFrames(row.frames);
    // the inspector's Length row reads the same choice, so both sides store the same duration
    setClipSeconds(row.preset);
  };

  const readClip = async (file: File | undefined) => {
    if (!file) return;
    setSampling(true);
    try {
      const seconds = frames !== null && fps !== null && fps > 0 ? frames / fps : 5;
      const count = sampleCountFor(seconds, fps ?? 24);
      const sampled = await sampleVideoFrames(file, clampSampleCount(count));
      if (sampled.length > 0) setGuide(sampled, file.name);
    } finally {
      setSampling(false);
    }
  };

  /** A slot takes a dropped picture: drag-and-drop is the gesture the slots are named for. */
  const dropOn = (slot: "start" | "end") => (event: ReactDragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    const file = event.dataTransfer.files?.[0];
    if (!file || !file.type.startsWith("image/")) return;
    readPicture(file, slot === "start" ? setStart : setEnd);
  };

  return (
    <section className="deck-sec" aria-label="Conditioning rack">
      <div className="deck-label">
        <span>Conditioning rack</span>
        <span className="spacer" />
        {takesEnd && (effectiveStart !== null || endUrl !== null) && (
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
        <span className="deck-meta">{rackSummary(endUrl, guideFrames, guideMode, startOverridden ? startUrl : null)}</span>
      </div>

      {/* H3 pins its own shape and length (Z-133): size_snap 16, and the 17n + 5 lattice */}
      {h3 && (
        <>
          <div className="deck-label sub">
            <span>Shape</span>
            <span className="spacer" />
            <span className="deck-meta">
              {activeShape ? `${activeShape.label} · 16 px snap` : "the inspector's shape"}
            </span>
          </div>
          <div className="chips" role="radiogroup" aria-label="H3 frame shape">
            {H3_SIZE_PRESETS.map((preset) => {
              const active = shapeId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  data-shape={preset.id}
                  title={`${preset.title} (${preset.aspect}, both sides a multiple of 16)`}
                  onClick={() => pickShape(preset.id)}
                  className={cn("tool sm", active && "on")}
                >
                  {preset.label}
                  <span className="chip-sub">{preset.aspect}</span>
                </button>
              );
            })}
          </div>

          <div className="deck-label sub">
            <span>Length</span>
            <span className="spacer" />
            <span className="deck-meta">
              {activeFrames
                ? `${activeFrames.frames}f on the 17n + 5 lattice`
                : `the inspector's length (rated ${envelope.span})`}
            </span>
          </div>
          <div className="chips" role="radiogroup" aria-label="H3 frame count">
            {frameRows.map((row) => {
              const active = pinnedFrames === row.frames;
              return (
                <button
                  key={row.frames}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  data-frames={row.frames}
                  title={`${row.preset} s asks for ${row.frames} frames on this grid (${formatSeconds(row.seconds)} of clip)`}
                  onClick={() => pickFrames(row)}
                  className={cn("tool sm", active && "on")}
                >
                  {row.frames}f
                  <span className="chip-sub">{formatSeconds(row.seconds)}</span>
                </button>
              );
            })}
          </div>
        </>
      )}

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
            disabled={!takesEnd}
            title={
              takesEnd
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
            disabled={!takesEnd}
            title={
              takesEnd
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

        {/* Control clip */}
        <div className={cn("rack-slot wide", guideFrames.length > 0 && "filled")}>
          <button
            type="button"
            className="rack-pick"
            disabled={!takesGuide || sampling}
            title={
              takesGuide
                ? "Drop a clip to control the motion, pose or depth: it is sampled into stills here"
                : "This checkpoint cannot take a control clip"
            }
            onClick={() => guideInput.current?.click()}
          >
            {guideFrames.length > 0 ? (
              <img src={guideFrames[0]} alt="" />
            ) : (
              <Film className="size-4" aria-hidden="true" />
            )}
            <span>
              {sampling
                ? "Sampling the clip..."
                : guideFrames.length > 0
                  ? `${guideName || "Control clip"} · ${guideFrames.length} frames`
                  : "Add control clip"}
            </span>
          </button>
          {guideFrames.length > 0 && (
            <button
              type="button"
              className="rack-clear"
              title="Clear the control clip"
              aria-label="Clear the control clip"
              onClick={() => setGuide([], "")}
            >
              <Trash2 className="size-3.5" />
            </button>
          )}
          <input
            ref={guideInput}
            type="file"
            accept="video/mp4,video/webm,video/quicktime"
            hidden
            onChange={(e) => {
              void readClip(e.target.files?.[0]);
              e.currentTarget.value = "";
            }}
          />
        </div>
      </div>

      <div className="chips" role="radiogroup" aria-label="Guide mode">
        {GUIDE_MODES.map((mode) => {
          const disabled = mode.id === "" ? false : mode.id === "VG" ? !takesMasked : !takesGuide;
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

      <p className="deck-note">
        {h3
          ? `H3 takes 17n + 5 frames and sides that are multiples of 16, and this family is rated ${envelope.span}: the chips above are the exact counts, and 45 is not one of them.`
          : guideFrames.length > 0
            ? "The clip is sampled into stills in this browser; the engine follows them, it does not re-read the video."
            : "First frame comes from the conditioning slot or a dropped photo. A control clip is sampled into stills here, frame by frame."}
      </p>
    </section>
  );
}
