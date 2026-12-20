import { useRef } from "react";
import { ImagePlus, PersonStanding, X } from "lucide-react";
import {
  MAX_KREA_REFS,
  takesKreaConditioning,
  type KreaPoseMode,
  type KreaRefMode,
} from "@/lib/conditioning";
import type { FeatureState } from "@/types/zethus";
import { cn } from "@/lib/utils";
import { useLoraStore } from "@/store/useLoraStore";
import { useRackStore } from "@/store/useRackStore";

interface KreaConditioningPanelProps {
  family: string | null;
  /** The checkpoint's PV state (the catalogue's `krea_pose_pv`): "pending" until the engine has a native pose detector. */
  posePvState: FeatureState;
}

function readImageAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("Could not read image"));
    reader.readAsDataURL(file);
  });
}

const REF_MODES: ReadonlyArray<{ id: KreaRefMode; label: string; hint: string }> = [
  {
    id: "KI",
    label: "Edit / Scene",
    hint: "Frame 1 keeps exact target layout (KI); frame 2 fits proportionally",
  },
  {
    id: "I",
    label: "Style / Ref",
    hint: "Fit all reference images proportionally (I) for style or subject transfer",
  },
];

const POSE_MODES: ReadonlyArray<{ id: KreaPoseMode; label: string; hint: string }> = [
  {
    id: "PV",
    label: "Extract DWPose",
    hint: "Detect human skeleton with DWPose before conditioning (PV)",
  },
  {
    id: "V",
    label: "Raw Pose Map",
    hint: "Pass an already-rendered OpenPose skeleton map straight to Krea (V)",
  },
];

export function KreaConditioningPanel({ family, posePvState }: KreaConditioningPanelProps) {
  const refInput = useRef<HTMLInputElement>(null);
  const poseInput = useRef<HTMLInputElement>(null);

  const kreaRefImages = useRackStore((s) => s.kreaRefImages);
  const kreaRefMode = useRackStore((s) => s.kreaRefMode);
  const kreaPoseImage = useRackStore((s) => s.kreaPoseImage);
  const kreaPoseMode = useRackStore((s) => s.kreaPoseMode);
  const setKreaRefImages = useRackStore((s) => s.setKreaRefImages);
  const setKreaRefMode = useRackStore((s) => s.setKreaRefMode);
  const setKreaPoseImage = useRackStore((s) => s.setKreaPoseImage);
  const setKreaPoseMode = useRackStore((s) => s.setKreaPoseMode);

  const loraStack = useLoraStore((s) => s.stack);

  if (!takesKreaConditioning(family)) return null;

  // PV draws a DWPose skeleton over a photo before conditioning. That detector has no native port: the gateway
  // lists it as pending and refuses it by name. A photo is never passed off as a pose map, so the chip is shown
  // unavailable and the mode is never switched to V on the user's behalf.
  const pvReady = posePvState === "ready";

  const hasMatchingLora = loraStack.some((entry) =>
    /(edit|style_reference|controlnet|pose_control)/i.test(entry.id)
  );
  const hasConditioning = kreaRefImages.length > 0 || Boolean(kreaPoseImage);

  const onAddRefs = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const room = Math.max(0, MAX_KREA_REFS - kreaRefImages.length);
    if (room === 0) return;
    const next: string[] = [];
    for (const file of Array.from(files).slice(0, room)) {
      if (!file.type.startsWith("image/")) continue;
      next.push(await readImageAsDataUrl(file));
    }
    if (next.length > 0) {
      setKreaRefImages([...kreaRefImages, ...next].slice(0, MAX_KREA_REFS));
    }
  };

  const onPickPose = async (file: File | undefined) => {
    if (!file || !file.type.startsWith("image/")) return;
    setKreaPoseImage(await readImageAsDataUrl(file));
  };

  return (
    <section className="deck-sec" aria-label="Krea Edit, Style & Pose">
      <div className="deck-label">
        <span>Edit, Style &amp; Pose</span>
        <span className="spacer" />
        <span className="deck-meta">
          {kreaRefImages.length}/{MAX_KREA_REFS} refs{kreaPoseImage ? " · Pose" : ""}
        </span>
      </div>

      {/* Reference images (0–2) */}
      <div className="deck-label sub">
        <span>Reference Images</span>
        <span className="spacer" />
        {kreaRefImages.length > 0 && (
          <button
            type="button"
            className="tool sm"
            onClick={() => setKreaRefImages([])}
            title="Clear all Krea reference images"
          >
            Clear
          </button>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        {kreaRefImages.map((url, idx) => (
          <div
            key={`${idx}-${url.slice(0, 24)}`}
            className="relative h-14 w-14 overflow-hidden rounded border border-[var(--line)] bg-secondary"
          >
            <img
              src={url}
              alt={`Krea reference ${idx + 1}`}
              className="h-full w-full object-cover"
              draggable={false}
            />
            <button
              type="button"
              className="icon-btn xs absolute right-0.5 top-0.5 bg-black/70 text-white"
              aria-label={`Remove reference ${idx + 1}`}
              title={`Remove reference ${idx + 1}`}
              onClick={() => setKreaRefImages(kreaRefImages.filter((_, i) => i !== idx))}
            >
              <X className="size-3" />
            </button>
          </div>
        ))}
        {kreaRefImages.length < MAX_KREA_REFS && (
          <button
            type="button"
            className="tool sm"
            onClick={() => refInput.current?.click()}
            title="Add up to 2 reference images for Edit or Style transfer"
          >
            <ImagePlus className="size-3.5" />
            Add ref ({kreaRefImages.length}/{MAX_KREA_REFS})
          </button>
        )}
      </div>

      <input
        ref={refInput}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        aria-label="Krea reference images"
        onChange={(e) => {
          void onAddRefs(e.target.files);
          e.target.value = "";
        }}
      />

      {kreaRefImages.length > 0 && (
        <div role="radiogroup" aria-label="Krea reference mode" className="chips mt-1">
          {REF_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              role="radio"
              aria-checked={kreaRefMode === m.id}
              title={m.hint}
              onClick={() => setKreaRefMode(m.id)}
              className={cn("tool sm", kreaRefMode === m.id && "on")}
            >
              {m.label}
            </button>
          ))}
        </div>
      )}

      {/* Pose Control (0–1) */}
      <div className="deck-label sub mt-2">
        <span>Pose Control</span>
        <span className="spacer" />
        {kreaPoseImage && (
          <button
            type="button"
            className="tool sm"
            onClick={() => setKreaPoseImage(null)}
            title="Clear Krea pose image"
          >
            Clear
          </button>
        )}
      </div>

      <div className="flex items-center gap-1.5">
        {kreaPoseImage ? (
          <div className="relative h-14 w-14 shrink-0 overflow-hidden rounded border border-[var(--line)] bg-secondary">
            <img
              src={kreaPoseImage}
              alt="Krea pose reference"
              className="h-full w-full object-cover"
              draggable={false}
            />
            <button
              type="button"
              className="icon-btn xs absolute right-0.5 top-0.5 bg-black/70 text-white"
              aria-label="Remove pose image"
              title="Remove pose image"
              onClick={() => setKreaPoseImage(null)}
            >
              <X className="size-3" />
            </button>
          </div>
        ) : (
          <button
            type="button"
            className="tool sm"
            onClick={() => poseInput.current?.click()}
            title={
              pvReady
                ? "Add a photo or OpenPose map for Krea Pose Control"
                : "Add a rendered OpenPose map for Krea Pose Control"
            }
          >
            <PersonStanding className="size-3.5" />
            Add pose image
          </button>
        )}

        {kreaPoseImage && (
          <div role="radiogroup" aria-label="Krea pose mode" className="chips">
            {POSE_MODES.map((m) => {
              const unavailable = m.id === "PV" && !pvReady;
              return (
                <button
                  key={m.id}
                  type="button"
                  role="radio"
                  aria-checked={kreaPoseMode === m.id}
                  disabled={unavailable}
                  title={
                    unavailable
                      ? `${m.hint} - not available on this build: the engine has no native pose detector`
                      : m.hint
                  }
                  onClick={() => setKreaPoseMode(m.id)}
                  className={cn("tool sm", kreaPoseMode === m.id && "on")}
                >
                  {m.label}
                  {unavailable ? " (unavailable)" : ""}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {kreaPoseImage && !pvReady && (
        <p className="deck-note" role="note">
          {kreaPoseMode === "PV"
            ? "Extract DWPose is not available on this build: the engine has no native pose detector, and a photo is not passed off as a pose map. Generation is refused until you pick Raw Pose Map."
            : "Extract DWPose is not available on this build: the engine has no native pose detector. Supply a rendered OpenPose map."}
        </p>
      )}

      <input
        ref={poseInput}
        type="file"
        accept="image/*"
        className="hidden"
        aria-label="Krea pose image"
        onChange={(e) => {
          void onPickPose(e.target.files?.[0]);
          e.target.value = "";
        }}
      />

      {hasConditioning && !hasMatchingLora && (
        <p className="deck-note" role="note">
          Attach the matching Krea LoRA in the LoRA drawer when conditioning (e.g.{" "}
          <code>krea2_general_edit_v2</code>, <code>krea2_identity_edit_v2</code>,{" "}
          <code>krea2_style_reference</code>, or <code>krea2_turbo_openpose_controlnet</code>).
        </p>
      )}
    </section>
  );
}
