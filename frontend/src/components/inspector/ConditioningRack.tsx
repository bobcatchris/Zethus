// The conditioning rack (owner msg-010, Z-051). What the clip starts from and what it should follow:
//
//   First frame  - already the composer's conditioning slot (a still on the stage, a dropped photo)
//   Last frame   - a dropzone of its own: first-to-last-frame video (Wan FLF2V, MiniMax H3 FL2VA)
//   Control clip - a video the browser samples into stills (motion, pose, depth); sent as `guide_frames`
//   Guide mode   - No control / Control image / Control with masked denoising (the wire's video_prompt_type)
//
// The rack says what the selected checkpoint can take before the run, so a control that a family would
// silently ignore is refused here rather than looking accepted and doing nothing.
import { useRef } from "react";
import { Film, Flag, ImagePlus, Trash2 } from "lucide-react";
import {
  GUIDE_MODES,
  clampSampleCount,
  rackSummary,
  sampleCountFor,
  sampleVideoFrames,
  type GuideMode,
} from "@/lib/conditioning";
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
}

export function ConditioningRack({ family, frames, fps }: ConditioningRackProps) {
  const endUrl = useRackStore((s) => s.endUrl);
  const guideFrames = useRackStore((s) => s.guideFrames);
  const guideMode = useRackStore((s) => s.guideMode);
  const guideName = useRackStore((s) => s.guideName);
  const sampling = useRackStore((s) => s.sampling);
  const setEnd = useRackStore((s) => s.setEnd);
  const setGuide = useRackStore((s) => s.setGuide);
  const setGuideMode = useRackStore((s) => s.setGuideMode);
  const setSampling = useRackStore((s) => s.setSampling);
  const endInput = useRef<HTMLInputElement>(null);
  const guideInput = useRef<HTMLInputElement>(null);

  const takesEnd = family !== null && END_FAMILIES.has(family);
  const takesGuide = family !== null && GUIDE_FAMILIES.has(family);
  const takesMasked = family !== null && MASKED_FAMILIES.has(family);

  const readPicture = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setEnd(typeof reader.result === "string" ? reader.result : null);
    reader.readAsDataURL(file);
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

  return (
    <section className="deck-sec" aria-label="Conditioning rack">
      <div className="deck-label">
        <span>Conditioning rack</span>
        <span className="spacer" />
        <span className="deck-meta">{rackSummary(endUrl, guideFrames, guideMode)}</span>
      </div>

      <div className="rack">
        {/* Last frame */}
        <div className={cn("rack-slot", endUrl && "filled")}>
          <button
            type="button"
            className="rack-pick"
            disabled={!takesEnd}
            title={
              takesEnd
                ? "Use a picture as the clip's last frame (first-to-last-frame video)"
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
              onClick={() => setEnd(null)}
            >
              <Trash2 className="size-3.5" />
            </button>
          )}
          <input
            ref={endInput}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) => readPicture(e.target.files?.[0])}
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
            onChange={(e) => void readClip(e.target.files?.[0])}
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
        {guideFrames.length > 0
          ? "The clip is sampled into stills in this browser; the engine follows them, it does not re-read the video."
          : "First frame comes from the conditioning slot or a dropped photo. A control clip is sampled into stills here, frame by frame."}
      </p>
    </section>
  );
}
