// Dedicated ControlNet / reference image panel — ZETHUS_DESIGN_SYSTEM.md §II.2
// Pose, Depth, Canny and Face Reference images can be added, folded, muted
// and cleared independently of each other. Muting (EyeOff) excludes the
// conditioning from generation while keeping the file loaded.
//
// Camera PoV Adaptation: with an image loaded, a "Camera Perspective" strip
// lets the user tag the image geometry (low angle, close-up, Dutch angle…).
// With "Sync to Prompt" enabled, that selection is mirrored into the active
// prompt as a weighted descriptor token — e.g. `(low-angle shot, looking
// upward:1.2)` — so the diffusion model does not fight the control image
// framing. Dropping an image also detects its natural aspect ratio and offers
// the nearest PromptLab ratio. Clearing the image removes the injected tokens.
import React, { useEffect, useRef, useState } from "react";
import { Camera, Image as ImageIcon, Link2, Link2Off, Sliders, Trash2 } from "lucide-react";
import { CollapsibleSection } from "@/components/common/CollapsibleSection";
import { fileFromItemDrag, readItemDrag } from "@/lib/itemDrag";
import {
  CAMERA_POV_PRESETS,
  applyCameraTokens,
  detectAspectId,
  stripCameraTokens,
  type CameraPovId,
} from "./cameraPov";

export type ControlImageKind = "Pose" | "Depth" | "Canny" | "Face";

/** Ready-made panel configurations for the four conditioning slots. */
export const CONTROL_PANEL_PRESETS: Array<{
  id: string;
  label: string;
  type: ControlImageKind;
}> = [
  { id: "control-pose", label: "Pose Reference", type: "Pose" },
  { id: "control-depth", label: "Depth Reference", type: "Depth" },
  { id: "control-canny", label: "Canny Edge", type: "Canny" },
  { id: "control-face", label: "Face Reference", type: "Face" },
];

const MAX_FILE_MB_DEFAULT = 10;

export interface ControlImagePanelProps {
  id: string;
  label?: string;
  type?: string;
  /** Object URL or data URL of the conditioning image; `null` clears. */
  imageUrl?: string | null;
  strength?: number;
  enabled?: boolean;
  onImageChange?: (url: string | null) => void;
  onStrengthChange?: (strength: number) => void;
  onEnabledChange?: (enabled: boolean) => void;
  maxFileSizeMB?: number;
  /** Active prompt text — enables Camera PoV sync when paired with onPromptChange. */
  prompt?: string;
  onPromptChange?: (next: string) => void;
  /** Fires with the nearest aspect ratio id ("16:9" | "9:16" | "1:1" | "4:3")
   *  when a dropped image's natural dimensions are probed. */
  onAspectDetected?: (aspectId: string) => void;
  /** Initial fold state of the section (default open). */
  defaultOpen?: boolean;
}

export function ControlImagePanel({
  id,
  label = "ControlNet Image",
  type = "Control",
  imageUrl,
  strength: strengthProp,
  enabled: enabledProp,
  onImageChange,
  onStrengthChange,
  onEnabledChange,
  maxFileSizeMB = MAX_FILE_MB_DEFAULT,
  prompt: promptProp,
  onPromptChange,
  onAspectDetected,
  defaultOpen = true,
}: ControlImagePanelProps) {
  const [internalImage, setInternalImage] = useState<string | null>(null);
  const [internalStrength, setInternalStrength] = useState(0.85);
  const [internalEnabled, setInternalEnabled] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [povId, setPovId] = useState<CameraPovId | null>(null);
  const [syncEnabled, setSyncEnabled] = useState(true);
  const [detectedAspectId, setDetectedAspectId] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const objectUrlRef = useRef<string | null>(null);

  const image = imageUrl !== undefined ? imageUrl : internalImage;
  const strength = strengthProp !== undefined ? strengthProp : internalStrength;
  const enabled = enabledProp !== undefined ? enabledProp : internalEnabled;
  const controlled = promptProp !== undefined && !!onPromptChange;

  // Revoke blob URLs this component created; externally supplied URLs are left
  // to their owner.
  useEffect(() => {
    return () => {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  const acceptFile = (file: File | null | undefined) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError(`Unsupported format "${file.type || "unknown"}" — use PNG, JPG or WebP.`);
      return;
    }
    if (file.size > maxFileSizeMB * 1024 * 1024) {
      setError(`File is ${(file.size / (1024 * 1024)).toFixed(1)} MB — limit is ${maxFileSizeMB} MB.`);
      return;
    }
    setError(null);
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setInternalImage(url);
    onImageChange?.(url);

    // Natural aspect ratio detection: map the bitmap onto the nearest
    // PromptLab ratio and report it upward.
    const probe = new Image();
    probe.onload = () => {
      const aspectId = detectAspectId(probe.naturalWidth, probe.naturalHeight);
      setDetectedAspectId(aspectId);
      onAspectDetected?.(aspectId);
    };
    probe.src = url;
  };

  const clearImage = () => {
    // A cleared control image must not leave its camera descriptor behind.
    if (povId !== null && controlled) {
      onPromptChange?.(stripCameraTokens(promptProp ?? ""));
    }
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setError(null);
    setInternalImage(null);
    setPovId(null);
    setDetectedAspectId(null);
    onImageChange?.(null);
  };

  const selectPov = (nextId: CameraPovId) => {
    // Clicking the active pill deselects it and withdraws its tokens.
    if (povId === nextId) {
      setPovId(null);
      if (syncEnabled && controlled) {
        onPromptChange?.(stripCameraTokens(promptProp ?? ""));
      }
      return;
    }
    setPovId(nextId);
    if (syncEnabled && controlled) {
      onPromptChange?.(applyCameraTokens(promptProp ?? "", nextId));
    }
  };

  const toggleSync = () => {
    const next = !syncEnabled;
    setSyncEnabled(next);
    // Turning sync back on reconciles the prompt with the standing selection.
    if (next && povId !== null && controlled) {
      onPromptChange?.(applyCameraTokens(promptProp ?? "", povId));
    }
  };

  const badge = !image
    ? "Empty"
    : enabled
      ? `${(strength * 100).toFixed(0)}% • ${type}`
      : `MUTED • ${type}`;

  return (
    <CollapsibleSection
      id={id}
      title={label}
      icon={<ImageIcon className="w-3.5 h-3.5" />}
      badge={badge}
      thumbnailUrl={image || undefined}
      defaultOpen={defaultOpen}
      defaultVisible={enabled}
      onVisibilityChange={(visible) => {
        setInternalEnabled(visible);
        onEnabledChange?.(visible);
      }}
      actions={
        image ? (
          <button
            type="button"
            onClick={clearImage}
            className="p-1 rounded text-muted-foreground hover:text-destructive transition-colors"
            title="Clear Reference Image"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        ) : undefined
      }
    >
      <div className="space-y-3">
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          className="hidden"
          onChange={(e) => {
            acceptFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        {!image ? (
          <div
            role="button"
            tabIndex={0}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              // Z-651: a gallery or stage item is read as a file, and acceptFile's own picture checks still apply
              const dropped = readItemDrag(e.dataTransfer);
              if (dropped) {
                void fileFromItemDrag(dropped).then((file) => acceptFile(file));
                return;
              }
              acceptFile(e.dataTransfer.files[0]);
            }}
            className={`border-2 border-dashed rounded-md p-6 text-center cursor-pointer transition-colors bg-secondary/30 ${
              isDragging
                ? "border-primary bg-primary/10"
                : "border-border/80 hover:border-primary/60"
            }`}
          >
            <ImageIcon className="w-8 h-8 mx-auto text-muted-foreground/60 mb-2" />
            <p className="text-xs text-foreground font-medium">
              Drag &amp; drop {type.toLowerCase()} image, or click to browse
            </p>
            <p className="text-[10px] text-muted-foreground mt-1">
              PNG, JPG, WebP up to {maxFileSizeMB}MB
            </p>
            {error && (
              <p className="text-[10px] text-destructive mt-2 font-mono">
                {error}
              </p>
            )}
          </div>
        ) : (
          <div className="relative group rounded-md overflow-hidden border border-border">
            <img
              src={image}
              alt={`${type} control reference`}
              className="w-full h-40 object-cover"
            />
            <div className="absolute inset-0 bg-black/50 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
              <button
                type="button"
                onClick={clearImage}
                className="px-2.5 py-1 rounded bg-destructive text-destructive-foreground text-xs font-medium"
              >
                Remove
              </button>
            </div>
          </div>
        )}

        {image && (
          <div className="flex items-center gap-3 pt-1">
            <Sliders className="w-3.5 h-3.5 text-muted-foreground flex-shrink-0" />
            <span className="text-[11px] font-mono text-muted-foreground">
              Strength
            </span>
            <input
              type="range"
              min="0.0"
              max="1.5"
              step="0.05"
              value={strength}
              onChange={(e) => {
                const next = parseFloat(e.target.value);
                setInternalStrength(next);
                onStrengthChange?.(next);
              }}
              className="flex-1 accent-primary h-1 bg-secondary rounded-lg cursor-pointer"
            />
            <span className="text-[11px] font-mono text-foreground font-semibold w-8 text-right">
              {strength.toFixed(2)}
            </span>
          </div>
        )}

        {/* Camera PoV Adaptation — only meaningful while an image is loaded */}
        {image && (
          <div className="space-y-2 pt-1">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <Camera className="w-3 h-3 text-muted-foreground" />
                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Camera Perspective
                </span>
              </div>
              {detectedAspectId && (
                <span className="text-[9px] font-mono text-muted-foreground">
                  Detected {detectedAspectId}
                </span>
              )}
            </div>
            <div className="flex flex-wrap gap-1">
              {CAMERA_POV_PRESETS.map((preset) => {
                const active = povId === preset.id;
                const Icon = preset.icon;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => selectPov(preset.id)}
                    title={
                      controlled && syncEnabled
                        ? `Tag framing and sync "${preset.descriptor}" into the prompt`
                        : `Tag this image as ${preset.label} framing`
                    }
                    className={`flex items-center gap-1 px-2 py-1 rounded-full border text-[10px] font-mono transition-colors ${
                      active
                        ? "border-primary/60 bg-primary/10 text-primary"
                        : "border-border bg-secondary/40 text-muted-foreground hover:border-primary/40 hover:text-foreground"
                    }`}
                  >
                    <Icon className="w-3 h-3" />
                    {preset.label}
                  </button>
                );
              })}
            </div>
            {controlled && (
              <button
                type="button"
                onClick={toggleSync}
                aria-pressed={syncEnabled}
                className={`flex items-center gap-1.5 px-2 py-1 rounded-md border text-[10px] font-medium transition-colors ${
                  syncEnabled
                    ? "border-primary/40 bg-primary/10 text-primary"
                    : "border-border bg-secondary/40 text-muted-foreground hover:text-foreground"
                }`}
                title={
                  syncEnabled
                    ? "Sync ON — camera pills update the prompt's camera tokens"
                    : "Sync OFF — camera pills will not modify the prompt"
                }
              >
                {syncEnabled ? (
                  <Link2 className="w-3 h-3" />
                ) : (
                  <Link2Off className="w-3 h-3" />
                )}
                Sync to Prompt
                <span className="font-mono opacity-70">
                  {syncEnabled ? "ON" : "OFF"}
                </span>
              </button>
            )}
          </div>
        )}
      </div>
    </CollapsibleSection>
  );
}
