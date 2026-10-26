// Studio Composer — the prompt capsule anchored to the bottom of the shell.
//
// A single elevated card (26px radius, deep float shadow) carrying the
// master prompt well (seamless auto-expand, Enter to fire), 1-click aspect
// chips with the optimal gfx1100 token shapes, a model family pill with the
// full checkpoint popover (catalogue from GET /api/v1/models), and an exact
// 36px circular send button:
// - Conditioning still loaded -> the still docks in the target row, camera
//   motion pills steer the move, and send dispatches Animate to Video
// - Otherwise                 -> send dispatches Generate
// The Stage's Animate action (or selecting a completed still) loads the
// conditioning slot. Generation mints a pending item in the session store
// and dispatches it to the gateway; live telemetry and terminal job
// outcomes update the item from the shell, so the composer never babysits a
// running job.
import { useEffect, useRef, useState } from "react";
import type { ComponentType } from "react";
import {
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ChevronDown,
  RotateCcw,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { ModelSelector } from "@/components/models/ModelSelector";
import { dispatchGenerate } from "@/lib/gateway";
import { familyLabelOf, useModelStore } from "@/store/useModelStore";
import { useComposerStore } from "@/store/useComposerStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import {
  newStudioItemId,
  randomSeed,
  useStudioStore,
  type StudioItem,
} from "@/store/useStudioStore";
import { ASPECT_RATIO_PRESETS } from "@/types/canvas";
import type { AspectRatioConfig, AspectRatioPreset, CameraMotion } from "@/types/canvas";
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

function AspectChip({
  preset,
  active,
  onSelect,
}: {
  preset: AspectRatioConfig;
  active: boolean;
  onSelect: () => void;
}) {
  const scale = CHIP_WIREFRAME_PX / Math.max(preset.width, preset.height);
  const boxW = Math.max(5, Math.round(preset.width * scale));
  const boxH = Math.max(5, Math.round(preset.height * scale));
  return (
    <button
      type="button"
      aria-pressed={active}
      title={`${preset.label} - ${preset.description} (${preset.width}x${preset.height})`}
      onClick={onSelect}
      className={cn("tool", active && "on")}
    >
      <span
        aria-hidden="true"
        className={cn("rounded-[2px] border border-current", active ? "opacity-100" : "opacity-60")}
        style={{ width: boxW, height: boxH }}
      />
      {preset.label}
    </button>
  );
}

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

  // --- Generation defaults ---
  const steps = useSettingsStore((s) => s.steps);
  const negativePrompt = useSettingsStore((s) => s.negativePrompt);

  // --- Model pill + popover (reads the shared model store) ---
  const models = useModelStore((s) => s.models);
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const modelMenuRef = useRef<HTMLDivElement>(null);

  // --- Composer state ---
  const [prompt, setPrompt] = useState("");
  const [aspect, setAspect] = useState<AspectRatioPreset>("16:9");
  const [cameraMotion, setCameraMotion] = useState<CameraMotion>("zoom_in");

  const stageEmpty = items.length === 0;
  const animating = conditioning !== null;
  const canAnimate = !!conditioning?.url;

  // Selecting a completed still loads it into the conditioning slot, so the
  // animate workflow is one click ready. A manual clear is respected only
  // while that same still stays active — moving the selection (or "+ New")
  // forgets it, so re-selecting the still primes the slot again.
  const lastClearedRef = useRef<string | null>(null);
  useEffect(() => {
    if (lastClearedRef.current !== activeItemId) lastClearedRef.current = null;
  }, [activeItemId]);

  useEffect(() => {
    if (conditioning !== null) return;
    const still =
      activeItem?.type === "image" && activeItem.url ? activeItem : null;
    if (!still || lastClearedRef.current === still.id) return;
    setConditioning({
      itemId: still.id,
      url: still.url,
      prompt: still.prompt,
      aspectRatio: still.aspectRatio,
    });
  }, [activeItem, conditioning, setConditioning]);

  // "+ New" resets the stage to its empty state; the composer returns to
  // plain Generate mode with it.
  useEffect(() => {
    if (activeItemId === null && conditioning !== null) {
      lastClearedRef.current = conditioning.itemId;
      setConditioning(null);
    }
  }, [activeItemId, conditioning, setConditioning]);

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

  /** Generate: mint a generating video item, then dispatch it. */
  const handleGenerate = () => {
    const text = prompt.trim();
    if (!text) return;
    const item: StudioItem = {
      id: newStudioItemId(),
      type: "video",
      url: "",
      thumbnailUrl: "",
      prompt: text,
      negativePrompt,
      seed: randomSeed(),
      aspectRatio: aspect,
      status: "generating",
      step: 0,
      totalSteps: steps,
    };
    addItem(item);
    dispatchItem(item.id, {
      prompt: text,
      aspectRatio: aspect,
      seed: item.seed,
    });
  };

  /** Animate to Video: branch the conditioned still into a video run. */
  const handleAnimate = () => {
    if (!conditioning?.url) return;
    const text = prompt.trim() || conditioning.prompt;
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
    };
    addItem(item);
    setConditioning(null);
    dispatchItem(item.id, {
      prompt: text,
      aspectRatio: item.aspectRatio,
      seed: item.seed,
      imageStartUrl: conditioning.url,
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

  const autoGrow = (e: React.FormEvent<HTMLTextAreaElement>) => {
    const el = e.currentTarget;
    el.style.height = "auto";
    el.style.height = `${Math.min(
      Math.max(el.scrollHeight, PROMPT_MIN_HEIGHT_PX),
      PROMPT_MAX_HEIGHT_PX
    )}px`;
  };

  const selectedModel = models.find((m) => m.model_id === selectedModelId) ?? null;
  const modelChipLabel = selectedModel
    ? chipFamilyLabel(familyLabelOf(selectedModel))
    : "Model";

  const sendDisabled = animating ? !canAnimate : !prompt.trim();
  const sendTitle = animating
    ? "Animate this still into a video (Enter)"
    : "Generate (Enter)";

  return (
    <div className="composer-wrap">
      <div className="composer">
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
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onInput={autoGrow}
          onKeyDown={handleKeyDown}
          placeholder="Describe what you want to see..."
          rows={1}
          aria-label="Prompt"
          className="prompt"
        />

        {/* Control row: model pill, camera moves, aspect chips, send */}
        <div className="controls">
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
                className="popover bottom-full left-0 mb-3 w-80 max-h-[60vh] overflow-y-auto"
              >
                <ModelSelector fetchOnMount={false} />
              </div>
            )}
          </div>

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

          {/* 1-click aspect chips: optimal gfx1100 token shapes */}
          <div
            role="radiogroup"
            aria-label="Aspect ratio"
            className="flex min-w-0 items-center gap-1.5 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
          >
            {ASPECT_RATIO_PRESETS.map((preset) => (
              <AspectChip
                key={preset.label}
                preset={preset}
                active={preset.label === aspect}
                onSelect={() => setAspect(preset.label)}
              />
            ))}
          </div>

          <span className="spacer" />

          {/* Session occupancy hint */}
          {!stageEmpty && (
            <span className="plan-hint">{items.length} in session</span>
          )}

          <button
            type="button"
            onClick={runPrimary}
            disabled={sendDisabled}
            title={sendTitle}
            aria-label={animating ? "Animate to Video" : "Generate"}
            className="send"
          >
            <ArrowUp size={18} strokeWidth={2.4} />
          </button>
        </div>
      </div>
    </div>
  );
}
