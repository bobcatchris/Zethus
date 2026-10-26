// Studio Composer — the prompt capsule anchored to the bottom of the shell.
//
// A single elevated card (26px radius, deep float shadow) carrying the
// master prompt well (seamless auto-expand, Enter to fire), 1-click aspect
// chips, a model family pill with the full checkpoint popover (catalogue
// from GET /api/v1/models), and an exact 36px circular send button.
//
// The selected checkpoint decides the mode:
// - Video checkpoint -> the five gfx1100 token-shape aspect chips and the
//   Length chip (clip length on the checkpoint's own frame grid); a
//   conditioning still docks in the target row, camera motion pills steer
//   the move, and send dispatches Animate to Video or Generate.
// - Image checkpoint -> an options row (Auto + eight aspect chips, the
//   Auto / 1K / 1.5K / 2K quality tiers), the Prompt+ and RGBA pills, and a
//   live "WxH" readout; send mints a still ("image") item whose explicit
//   pixel shape is what the gateway receives.
// The Stage's Animate action (or selecting a completed still while in video
// mode) loads the conditioning slot; Animate always runs on a video model.
// Generation mints a pending item in the session store and dispatches it to
// the gateway; live telemetry and terminal job outcomes update the item from
// the shell, so the composer never babysits a running job.
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ComponentType } from "react";
import {
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ChevronDown,
  RotateCcw,
  Sparkles,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { LengthChip } from "@/components/composer/LengthChip";
import { ModelSelector } from "@/components/models/ModelSelector";
import { AddPhotoButton } from "@/components/stage/AddPhotoButton";
import { snapFrames } from "@/lib/clipLength";
import { dispatchGenerate } from "@/lib/gateway";
import { bindPromptField } from "@/lib/promptFocus";
import {
  AUTO_ASPECT,
  IMAGE_ASPECTS,
  RESOLUTION_TIERS,
  formatShape,
  resolveImageShape,
} from "@/lib/imageShape";
import {
  familyLabelOf,
  featureOfModel,
  isRunnable,
  kindOfModel,
  useModelStore,
} from "@/store/useModelStore";
import { useComposerStore } from "@/store/useComposerStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import {
  newStudioItemId,
  randomSeed,
  useStudioStore,
  type StudioItem,
} from "@/store/useStudioStore";
import { ASPECT_RATIO_PRESETS } from "@/types/canvas";
import type { CameraMotion } from "@/types/canvas";
import { cn } from "@/lib/utils";

interface MotionPillDef {
  id: CameraMotion;
  label: string;
  icon: ComponentType<{ className?: string }>;
}

const MOTION_PILLS: MotionPillDef[] = [
  { id: "zoom_in", label: "Push In", icon: ZoomIn },
  { id: "zoom_out", label: "Pull Out", icon: ZoomOut },
  { id: "pan_left", label: "Pan Left", icon: ArrowLeft },
  { id: "pan_right", label: "Pan Right", icon: ArrowRight },
  { id: "orbit_left", label: "Orbit", icon: RotateCcw },
];

/** Prompt well growth bounds (px) — seamless auto-expand between the two. */
const PROMPT_MIN_HEIGHT_PX = 26;
const PROMPT_MAX_HEIGHT_PX = 200;

/** Compact family label for the pill; the popover shows the full name. */
function chipFamilyLabel(family: string): string {
  return family.replace("LTX-Video", "LTX").replace("Qwen Image", "Qwen");
}

/** Longest side of the chip's proportional wireframe, in px. */
const CHIP_WIREFRAME_PX = 12;

interface AspectChipProps {
  label: string;
  /** Proportions only (pixels or ratio parts): drives the wireframe. */
  width: number;
  height: number;
  title: string;
  active: boolean;
  onSelect: () => void;
}

function AspectChip({ label, width, height, title, active, onSelect }: AspectChipProps) {
  const scale = CHIP_WIREFRAME_PX / Math.max(width, height);
  const boxW = Math.max(5, Math.round(width * scale));
  const boxH = Math.max(5, Math.round(height * scale));
  return (
    <button
      type="button"
      aria-pressed={active}
      title={title}
      onClick={onSelect}
      className={cn("tool", active && "on")}
    >
      <span
        aria-hidden="true"
        className={cn("rounded-[2px] border border-current", active ? "opacity-100" : "opacity-60")}
        style={{ width: boxW, height: boxH }}
      />
      {label}
    </button>
  );
}

/** Tooltip of the Auto aspect chip: what the prompt can steer. */
const AUTO_ASPECT_TITLE =
  "Auto - the prompt picks the shape: logo or icon = square, skyline or landscape = wide, " +
  "headshot or portrait = tall, panorama = scope. An explicit ratio such as 16:9 in the prompt wins.";

export function Composer() {
  // --- Session context ---
  const items = useStudioStore((s) => s.items);
  const activeItemId = useStudioStore((s) => s.activeItemId);
  const activeItem = useStudioStore((s) =>
    s.items.find((i) => i.id === s.activeItemId) ?? null
  );
  const addItem = useStudioStore((s) => s.addItem);

  // --- Conditioning slot (Animate to Video) ---
  const conditioning = useComposerStore((s) => s.conditioning);
  const setConditioning = useComposerStore((s) => s.setConditioning);

  // --- Capsule choices (persisted by the composer store) ---
  const aspect = useComposerStore((s) => s.aspect);
  const setAspect = useComposerStore((s) => s.setAspect);
  const tier = useComposerStore((s) => s.tier);
  const setTier = useComposerStore((s) => s.setTier);
  const clipFrames = useComposerStore((s) => s.clipFrames);
  const setClipFrames = useComposerStore((s) => s.setClipFrames);
  const promptPlus = useComposerStore((s) => s.promptPlus);
  const setPromptPlus = useComposerStore((s) => s.setPromptPlus);
  const rgba = useComposerStore((s) => s.rgba);
  const setRgba = useComposerStore((s) => s.setRgba);

  // --- Generation defaults ---
  const steps = useSettingsStore((s) => s.steps);
  const negativePrompt = useSettingsStore((s) => s.negativePrompt);

  // --- Model pill + popover (reads the shared model store) ---
  const models = useModelStore((s) => s.models);
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const selectVideoModel = useModelStore((s) => s.selectVideoModel);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const modelMenuRef = useRef<HTMLDivElement>(null);

  // --- Composer state ---
  // The prompt text lives in the composer store, so a new session can clear it and put the cursor back in.
  const prompt = useComposerStore((s) => s.prompt);
  const setPrompt = useComposerStore((s) => s.setPrompt);
  const promptRef = useRef<HTMLTextAreaElement | null>(null);
  const setPromptRef = useCallback((el: HTMLTextAreaElement | null) => {
    promptRef.current = el;
    bindPromptField(el);
  }, []);
  const [cameraMotion, setCameraMotion] = useState<CameraMotion>("zoom_in");

  // The well grows with what is written, and shrinks back when the text is cleared from outside.
  useLayoutEffect(() => {
    const el = promptRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(Math.max(el.scrollHeight, PROMPT_MIN_HEIGHT_PX), PROMPT_MAX_HEIGHT_PX)}px`;
  }, [prompt]);

  // --- Mode: the selected checkpoint decides still-image vs video ---
  const selectedModel = models.find((m) => m.model_id === selectedModelId) ?? null;
  const mode = kindOfModel(selectedModel);
  const runnable = isRunnable(selectedModel);
  const promptPlusState = featureOfModel(selectedModel, "prompt_enhancer");
  const rgbaState = featureOfModel(selectedModel, "rgba");

  const stageEmpty = items.length === 0;
  const animating = conditioning !== null;
  const canAnimate = !!conditioning?.url;
  const imageMode = mode === "image" && !animating;

  // Frame grid of the checkpoint a clip would render on; stills and files the
  // engine does not know carry none, which hides the Length chip.
  const clip = selectedModel?.clip ?? null;

  // The aspect the active mode can show: the stored choice may belong to the
  // other mode (Auto and the 3:x shapes only exist for stills).
  const videoAspect = ASPECT_RATIO_PRESETS.some((p) => p.label === aspect) ? aspect : "16:9";
  const imageAspect =
    aspect === AUTO_ASPECT || IMAGE_ASPECTS.some((a) => a.label === aspect)
      ? aspect
      : AUTO_ASPECT;
  const shape = imageMode ? resolveImageShape(imageAspect, tier, prompt) : null;

  // Selecting a completed still loads it into the conditioning slot, so the
  // animate workflow is one click ready. A manual clear is respected only
  // while that same still stays active — moving the selection (or "+ New")
  // forgets it, so re-selecting the still primes the slot again. Image mode
  // never auto-primes: the user is making stills, so Animate stays explicit
  // (the Stage action) instead of hijacking the next Enter.
  const lastClearedRef = useRef<string | null>(null);
  useEffect(() => {
    if (lastClearedRef.current !== activeItemId) lastClearedRef.current = null;
  }, [activeItemId]);

  useEffect(() => {
    if (conditioning !== null || mode === "image") return;
    const still =
      activeItem?.type === "image" && activeItem.url ? activeItem : null;
    if (!still || lastClearedRef.current === still.id) return;
    setConditioning({
      itemId: still.id,
      url: still.url,
      prompt: still.prompt,
      aspectRatio: still.aspectRatio,
    });
  }, [activeItem, conditioning, mode, setConditioning]);

  // Animate to Video runs on a video checkpoint: when the slot is primed
  // while an image model is picked, hop to the preferred video model so the
  // pill and controls show what will actually run.
  useEffect(() => {
    if (conditioning !== null && mode === "image") selectVideoModel();
  }, [conditioning, mode, selectVideoModel]);

  // "+ New" resets the stage to its empty state; the composer returns to
  // plain Generate mode with it.
  useEffect(() => {
    if (activeItemId === null && conditioning !== null) {
      lastClearedRef.current = conditioning.itemId;
      setConditioning(null);
    }
  }, [activeItemId, conditioning, setConditioning]);

  // A photo comes in labelled "1:1" and is re-labelled with its own shape once
  // its bitmap has decoded, a moment after the slot was primed. The docked
  // still follows its source, so Animate runs at the photo's shape rather than
  // the placeholder square.
  const sourceAspect = conditioning
    ? items.find((i) => i.id === conditioning.itemId)?.aspectRatio
    : undefined;
  useEffect(() => {
    if (conditioning && sourceAspect && sourceAspect !== conditioning.aspectRatio) {
      setConditioning({ ...conditioning, aspectRatio: sourceAspect });
    }
  }, [conditioning, sourceAspect, setConditioning]);

  // Close the model popover on outside pointer or Escape.
  useEffect(() => {
    if (!modelMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (!modelMenuRef.current?.contains(e.target as Node)) setModelMenuOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setModelMenuOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [modelMenuOpen]);

  // Picking a checkpoint settles the popover back into the pill.
  const pickedModelRef = useRef(selectedModelId);
  useEffect(() => {
    if (modelMenuOpen && pickedModelRef.current !== selectedModelId) {
      setModelMenuOpen(false);
    }
    pickedModelRef.current = selectedModelId;
  }, [selectedModelId, modelMenuOpen]);

  /** Dispatch a freshly minted item and flag it errored on refusal. */
  const dispatchItem = (itemId: string, call: Parameters<typeof dispatchGenerate>[0]) => {
    void dispatchGenerate({ ...call, itemId }).then((ok) => {
      if (!ok) useStudioStore.getState().updateItem(itemId, { status: "error" });
    });
  };

  /**
   * Generate: mint a generating item (a still for image checkpoints, a clip
   * for video ones), then dispatch it. Stills carry their explicit pixel
   * shape both on the item and on the wire.
   */
  const handleGenerate = () => {
    const text = prompt.trim();
    if (!text || !runnable) return;
    const base = {
      id: newStudioItemId(),
      url: "",
      thumbnailUrl: "",
      prompt: text,
      negativePrompt,
      seed: randomSeed(),
      status: "generating" as const,
      step: 0,
      totalSteps: steps,
      ...(selectedModelId ? { modelId: selectedModelId } : {}),
    };
    if (imageMode) {
      const resolved = resolveImageShape(imageAspect, tier, text);
      // an option only travels when the checkpoint can run it right now
      const options = {
        ...(promptPlus && promptPlusState === "ready" ? { promptEnhancer: true } : {}),
        ...(rgba && rgbaState === "ready" ? { rgba: true } : {}),
      };
      const item: StudioItem = {
        ...base,
        type: "image",
        aspectRatio: resolved.aspectLabel,
        width: resolved.width,
        height: resolved.height,
        ...options,
      };
      addItem(item);
      dispatchItem(item.id, {
        prompt: text,
        resolution: `${resolved.width}x${resolved.height}`,
        seed: item.seed,
        ...options,
      });
      return;
    }
    // the length travels already rounded onto the checkpoint's grid, as the chip shows it
    const frames = clip ? snapFrames(clip, clipFrames) : undefined;
    const item: StudioItem = {
      ...base,
      type: "video",
      aspectRatio: videoAspect,
      ...(frames ? { frames } : {}),
    };
    addItem(item);
    dispatchItem(item.id, {
      prompt: text,
      aspectRatio: videoAspect,
      seed: item.seed,
      ...(frames ? { frames } : {}),
    });
  };

  /** Animate to Video: branch the conditioned still into a video run. */
  const handleAnimate = () => {
    if (!conditioning?.url) return;
    const text = prompt.trim() || conditioning.prompt;
    const modelId = selectVideoModel();
    // the clip runs on the video checkpoint just chosen, which has its own frame grid
    const runClip = (models.find((m) => m.model_id === modelId) ?? selectedModel)?.clip ?? null;
    const frames = runClip ? snapFrames(runClip, clipFrames) : undefined;
    const item: StudioItem = {
      id: newStudioItemId(),
      type: "video",
      url: "",
      thumbnailUrl: conditioning.url,
      prompt: text,
      negativePrompt,
      seed: randomSeed(),
      aspectRatio: conditioning.aspectRatio,
      cameraMotion,
      parentId: conditioning.itemId,
      status: "generating",
      step: 0,
      totalSteps: steps,
      ...(modelId ? { modelId } : {}),
      ...(frames ? { frames } : {}),
    };
    addItem(item);
    setConditioning(null);
    dispatchItem(item.id, {
      prompt: text,
      aspectRatio: item.aspectRatio,
      seed: item.seed,
      imageStartUrl: conditioning.url,
      ...(modelId ? { modelId } : {}),
      ...(frames ? { frames } : {}),
    });
  };

  const runPrimary = () => {
    if (animating) handleAnimate();
    else handleGenerate();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter fires, Shift+Enter breaks the line (plain Ctrl/Meta+Enter fires too).
    if (e.nativeEvent.isComposing) return;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      runPrimary();
    }
  };

  const modelChipLabel = selectedModel
    ? chipFamilyLabel(familyLabelOf(selectedModel))
    : "Model";

  const sendDisabled = animating ? !canAnimate : !prompt.trim() || !runnable;
  const sendTitle = animating
    ? "Animate this still into a video (Enter)"
    : !runnable
      ? "This checkpoint has no runnable pipeline yet"
      : imageMode
        ? "Generate image (Enter)"
        : "Generate (Enter)";

  // The readout beside send: what will run, or why nothing can.
  const hint = !runnable
    ? "No pipeline for this checkpoint yet"
    : shape
      ? `${imageAspect === AUTO_ASPECT ? "Auto " : ""}${shape.aspectLabel} · ${formatShape(shape.width, shape.height)}`
      : !stageEmpty
        ? `${items.length} in session`
        : null;

  return (
    <div className="composer-wrap">
      <div className="composer" data-mode={imageMode ? "image" : "video"}>
        {/* Conditioning slot — the still the next Animate run starts from */}
        {conditioning && (
          <div className="target">
            <div className="target-icon">
              <img
                src={conditioning.url}
                alt="Conditioning still"
                draggable={false}
              />
            </div>
            <div className="target-text">
              <span className="what">{conditioning.prompt || "Imported still"}</span>
              <span className="sub">Conditioning still - the next run starts from this frame</span>
            </div>
            <span className="spacer" />
            <button
              type="button"
              onClick={() => {
                lastClearedRef.current = conditioning.itemId;
                setConditioning(null);
              }}
              title="Clear the conditioning still"
              aria-label="Clear conditioning still"
              className="icon-btn sm shrink-0"
            >
              <X className="size-4" />
            </button>
          </div>
        )}

        {/* Master prompt well */}
        <textarea
          ref={setPromptRef}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            imageMode ? "Describe the image you want to see..." : "Describe what you want to see..."
          }
          rows={1}
          aria-label="Prompt"
          className="prompt"
        />

        {/* Still-image options: aspect (with Auto) and quality tier */}
        {imageMode && (
          <div className="controls" role="group" aria-label="Image options">
            <div
              role="radiogroup"
              aria-label="Aspect ratio"
              className="flex min-w-0 items-center gap-1.5 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
            >
              <button
                type="button"
                aria-pressed={imageAspect === AUTO_ASPECT}
                title={AUTO_ASPECT_TITLE}
                onClick={() => setAspect(AUTO_ASPECT)}
                className={cn("tool", imageAspect === AUTO_ASPECT && "on")}
              >
                Auto
              </button>
              {IMAGE_ASPECTS.map((a) => (
                <AspectChip
                  key={a.label}
                  label={a.label}
                  width={a.width}
                  height={a.height}
                  title={`${a.label} - ${a.description}`}
                  active={a.label === imageAspect}
                  onSelect={() => setAspect(a.label)}
                />
              ))}
            </div>
            <span className="vsep" aria-hidden="true" />
            <div
              role="radiogroup"
              aria-label="Resolution"
              className="flex shrink-0 items-center gap-1.5"
            >
              {RESOLUTION_TIERS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  aria-pressed={tier === t.id}
                  title={t.title}
                  onClick={() => setTier(t.id)}
                  className={cn("tool", tier === t.id && "on")}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Control row: add photo, model pill, mode controls, readout, send */}
        <div className="controls">
          <AddPhotoButton variant="composer" />

          <div ref={modelMenuRef} className="relative shrink-0">
            <button
              type="button"
              aria-expanded={modelMenuOpen}
              aria-haspopup="dialog"
              onClick={() => setModelMenuOpen((v) => !v)}
              title={selectedModel ? familyLabelOf(selectedModel) : "Select a checkpoint"}
              className={cn("pill", modelMenuOpen && "on")}
            >
              <span
                aria-hidden="true"
                className={cn(
                  "size-1.5 rounded-full",
                  selectedModel ? "bg-telemetry-emerald" : "bg-[var(--text-3)]"
                )}
              />
              {modelChipLabel}
              <ChevronDown
                className={cn(
                  "size-3 text-[var(--text-3)] transition-transform duration-200",
                  modelMenuOpen && "rotate-180"
                )}
              />
            </button>

            {modelMenuOpen && (
              <div
                role="dialog"
                aria-label="Select model checkpoint"
                className="popover bottom-full left-0 mb-3 w-80 max-w-[calc(100vw-2rem)] max-h-[60dvh] overflow-y-auto"
              >
                <ModelSelector fetchOnMount={false} />
              </div>
            )}
          </div>

          {/* Length — how long the clip runs, on the checkpoint's own frame grid (video) */}
          {!imageMode && clip && (
            <LengthChip
              clip={clip}
              requested={clipFrames}
              familyLabel={selectedModel ? familyLabelOf(selectedModel) : "This checkpoint"}
              onSelect={setClipFrames}
            />
          )}

          {/* Prompt+ — rewrite the prompt before rendering (image models) */}
          {imageMode && promptPlusState !== "none" && (
            <button
              type="button"
              aria-pressed={promptPlus && promptPlusState === "ready"}
              disabled={promptPlusState !== "ready"}
              title={
                promptPlusState === "ready"
                  ? "Prompt+ - expand the prompt into a richer description before rendering"
                  : "Prompt+ - not available for this checkpoint yet (engine support pending)"
              }
              onClick={() => setPromptPlus(!promptPlus)}
              className={cn("tool", promptPlus && promptPlusState === "ready" && "on")}
            >
              <Sparkles className="size-3.5" />
              Prompt+
            </button>
          )}

          {/* RGBA — keep the generated alpha channel (PNG with transparency) */}
          {imageMode && rgbaState !== "none" && (
            <button
              type="button"
              aria-pressed={rgba && rgbaState === "ready"}
              disabled={rgbaState !== "ready"}
              title={
                rgbaState === "ready"
                  ? "RGBA - keep the transparent background (PNG with alpha channel)"
                  : "RGBA - not available for this checkpoint yet (engine support pending)"
              }
              onClick={() => setRgba(!rgba)}
              className={cn("tool", rgba && rgbaState === "ready" && "on")}
            >
              <span aria-hidden="true" className="checker" />
              RGBA
            </button>
          )}

          {/* Camera motion pills — visible while a still is conditioned */}
          {animating && (
            <div
              role="radiogroup"
              aria-label="Camera motion"
              className="flex shrink-0 items-center gap-1.5"
            >
              {MOTION_PILLS.map((pill) => {
                const isActive = cameraMotion === pill.id;
                const Icon = pill.icon;
                return (
                  <button
                    key={pill.id}
                    type="button"
                    aria-pressed={isActive}
                    title={`Camera motion: ${pill.label}`}
                    onClick={() => setCameraMotion(pill.id)}
                    className={cn("tool", isActive && "on")}
                  >
                    <Icon className="size-3.5" />
                    {pill.label}
                  </button>
                );
              })}
            </div>
          )}

          {/* 1-click aspect chips: optimal gfx1100 token shapes (video) */}
          {!imageMode && (
            <div
              role="radiogroup"
              aria-label="Aspect ratio"
              className="flex min-w-0 items-center gap-1.5 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
            >
              {ASPECT_RATIO_PRESETS.map((preset) => (
                <AspectChip
                  key={preset.label}
                  label={preset.label}
                  width={preset.width}
                  height={preset.height}
                  title={`${preset.label} - ${preset.description} (${preset.width}x${preset.height})`}
                  active={preset.label === videoAspect}
                  onSelect={() => setAspect(preset.label)}
                />
              ))}
            </div>
          )}

          <span className="spacer" />

          {/* What will run (or why nothing can) */}
          {hint && <span className="plan-hint">{hint}</span>}

          <button
            type="button"
            onClick={runPrimary}
            disabled={sendDisabled}
            title={sendTitle}
            aria-label={animating ? "Animate to Video" : imageMode ? "Generate image" : "Generate"}
            className="send"
          >
            <ArrowUp size={18} strokeWidth={2.4} />
          </button>
        </div>
      </div>
    </div>
  );
}
