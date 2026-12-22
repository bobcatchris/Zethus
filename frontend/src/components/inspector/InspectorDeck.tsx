// Right inspector deck: everything that decides the next run, in one scrolling column (340 px, docked on a
// window of 900 px or more, a drawer below that, a bottom sheet on a phone).
//
// Prompt and negative prompt (Enter fires, Shift+Enter breaks the line), a photo to animate or repaint, the model
// with its precision badges (BF16, FP8, INT8, NVFP4-HQ), the format (aspect ratio, and for stills the quality tier,
// Prompt+ and RGBA), the clip length on the checkpoint's own frame grid, the camera motion while a still is
// conditioned, and the Generate button at the foot.
//
// The selected checkpoint decides the mode:
// - Video checkpoint -> the five gfx1100 token-shape aspect chips and the length chips; a conditioning still shows
//   at the top, camera motion steers the move, and the button dispatches Animate to Video or Generate.
// - Image checkpoint -> Auto plus eight aspect chips, the Auto / 1K / 1.5K / 2K quality tiers, Prompt+ and RGBA,
//   and a live "W x H" readout; the button mints a still whose explicit pixel shape is what the gateway receives.
// The Stage's Animate action (or selecting a completed still while in video mode) loads the conditioning slot;
// Animate always runs on a video model. Generation mints a pending item in the session store and dispatches it
// to the gateway; live telemetry and terminal job outcomes update the item from the shell, so the deck never
// babysits a running job. The deck stays mounted while it is folded away, so those rules keep running.
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ComponentType } from "react";
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Bookmark,
  Camera,
  Compass,
  ChevronDown,
  Dice5,
  Image as ImageIcon,
  Loader2,
  Lock,
  PanelRightClose,
  RotateCcw,
  RotateCw,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Square,
  Unlock,
  Wand2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { ModelSelector } from "@/components/models/ModelSelector";
import { StudioSettingsDrawer } from "@/components/studio/StudioSettingsDrawer";
import { ASPECT_RATIOS } from "@/components/prompt/PromptLab";
import { ConditioningRack } from "@/components/inspector/ConditioningRack";
import { ContinuePanel } from "@/components/inspector/ContinuePanel";
import { KreaConditioningPanel } from "@/components/inspector/KreaConditioningPanel";
import { SpatialOutpaintPanel } from "@/components/inspector/SpatialOutpaintPanel";
import { continuationFields, continuationRefusal } from "@/lib/continuation";
import { denoiseRefusal } from "@/lib/denoiseInput";
import { useContinuationStore } from "@/store/useContinuationStore";
import { PresetManager } from "@/components/inspector/PresetManager";
import { applyPreset, captureConfig, type UserPreset } from "@/lib/presets";
import { computeOutpaintPreview, isRawGuideFamily, kreaConditioningFields, rackPayload, referenceFields, takesOutpaint } from "@/lib/conditioning";
import { startFrameFor } from "@/lib/startFrame";
import {
  canChooseSampler,
  cfgForRequest,
  cfgReadout,
  presetForRequest,
  recipeReadout,
  solverChoicesFor,
  stepsForRequest,
  stepsReadout,
} from "@/lib/samplingChoice";
import { AddPhotoButton } from "@/components/stage/AddPhotoButton";
import {
  clipChoice,
  clipOptions,
  clipSeconds as secondsOfFrames,
  describeClip,
  describeGrid,
  formatSeconds,
  H3_SIZE_PRESETS,
  isH3Family,
  isOnClipGrid,
  lengthEnvelopeFor,
  sizePresetById,
  sizePresetFor,
} from "@/lib/clipLength";
import { attentionChipLabel, attentionHint, attentionRefusalNote, chosenAttention, platformAttention } from "@/lib/engineSettings";
import { enhanceWaitText, firstUseWarning } from "@/lib/enhanceProgress";
import {
  GUIDES_REFUSAL,
  cameraMoveRefusal,
  cameraWorkerNote,
  routeIsCore,
  workerSamplingNote,
  routeRefusesCameraMove,
  routeRefusesGuides,
  routeRefusesImages,
  routeRefusesQuality,
  type QualityState,
  DEFAULT_QUALITY_STATE,
  negativeNotUsed,
  NEGATIVE_NOT_USED_NOTE,
  workerRunNote,
} from "@/lib/routeLimits";
import {
  canEnhance,
  draftIsStale,
  enhanceActionLabel,
  enhanceDurationSeconds,
  type EnhanceDraft,
} from "@/lib/enhancedPrompt";
import { dispatchEnhancePrompt, dispatchGenerate, resolutionForAspect } from "@/lib/gateway";
import {
  promptPlusThinkingTokens as promptPlusThinkingTokensOf,
  type PromptPlusThinking,
} from "@/lib/promptPlusThinking";
import { BatchStrip } from "@/components/stage/BatchStrip";
import { batchPromptLines, expandBatchManifest } from "@/lib/batchManifest";
import { batchOutcomeSentence, runBatch, type BatchSettlement } from "@/lib/batchRunner";
import { composeStyledNegative, composeStyledPrompt } from "@/lib/stylePresets";
import { loraPayload } from "@/lib/lora";
import { StyleMatrix } from "@/components/inspector/StyleMatrix";
import { LoraDrawer } from "@/components/inspector/LoraDrawer";
import { EnhancedPromptCard } from "@/components/inspector/EnhancedPromptCard";
import { usePromptStore } from "@/store/usePromptStore";
import {
  AUTO_ASPECT,
  IMAGE_ASPECTS,
  RESOLUTION_TIERS,
  formatShape,
  resolveImageShape,
} from "@/lib/imageShape";
import { precisionBadges, PRECISION_TEXT_TONE } from "@/lib/precision";
import { bindPromptField, bindPromptOpener } from "@/lib/promptFocus";
import { canDock, type PanelState } from "@/lib/shellLayout";
import { STOP_LABEL, stopGeneration } from "@/lib/stopJob";
import {
  familyLabelOf,
  featureOfModel,
  isRunnable,
  kindOfModel,
  useModelStore,
} from "@/store/useModelStore";
import { useComposerStore } from "@/store/useComposerStore";
import { useLoraStore } from "@/store/useLoraStore";
import { useRackStore } from "@/store/useRackStore";
import { H3_CONTROL_PICTURE_COUNTS, h3ControlChipCapped, h3ControlCountProblem, h3ControlLengthNote, h3ControlVideoActive } from "@/lib/h3ControlClip";
import { useSettingsStore } from "@/store/useSettingsStore";
import { parseSeedInput, seedClampSentence, SEED_MAX } from "@/lib/seedInput";
import { useEngineStore } from "@/store/useEngineStore";
import { useShellStore } from "@/store/useShellStore";
import {
  newStudioItemId,
  randomSeed,
  useStudioStore,
  type StudioItem,
} from "@/store/useStudioStore";
import { ASPECT_RATIO_PRESETS, CAMERA_MOTION_LABELS } from "@/types/canvas";
import type { CameraMotion } from "@/types/canvas";
import { cn } from "@/lib/utils";

interface MotionPillDef {
  id: CameraMotion;
  label: string;
  icon: ComponentType<{ className?: string }>;
}

/**
 * The Director's palette (Z-028): every move the engine can be asked for, in `CAMERA_MOTIONS` order. The label
 * comes from `CAMERA_MOTION_LABELS` so the chip, the shot's badge and the request cannot disagree.
 */
const MOTION_PILLS: MotionPillDef[] = [
  { id: "static", label: CAMERA_MOTION_LABELS.static, icon: Camera },
  { id: "pan_left", label: CAMERA_MOTION_LABELS.pan_left, icon: ArrowLeft },
  { id: "pan_right", label: CAMERA_MOTION_LABELS.pan_right, icon: ArrowRight },
  { id: "tilt_up", label: CAMERA_MOTION_LABELS.tilt_up, icon: ArrowUp },
  { id: "tilt_down", label: CAMERA_MOTION_LABELS.tilt_down, icon: ArrowDown },
  { id: "zoom_in", label: CAMERA_MOTION_LABELS.zoom_in, icon: ZoomIn },
  { id: "zoom_out", label: CAMERA_MOTION_LABELS.zoom_out, icon: ZoomOut },
  { id: "roll_cw", label: CAMERA_MOTION_LABELS.roll_cw, icon: RotateCw },
  { id: "roll_ccw", label: CAMERA_MOTION_LABELS.roll_ccw, icon: RotateCcw },
  { id: "orbit_left", label: CAMERA_MOTION_LABELS.orbit_left, icon: Compass },
  { id: "orbit_right", label: CAMERA_MOTION_LABELS.orbit_right, icon: Compass },
];

/** Prompt well growth bounds (px): it grows with what is written, between the two. */
const PROMPT_MIN_HEIGHT_PX = 96;
const PROMPT_MAX_HEIGHT_PX = 280;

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

export function InspectorDeck({
  state,
  dockable,
  phone,
}: {
  state: PanelState;
  dockable: boolean;
  phone: boolean;
}) {
  // --- Session context ---
  const items = useStudioStore((s) => s.items);
  const activeItemId = useStudioStore((s) => s.activeItemId);
  const activeItem = useStudioStore((s) =>
    s.items.find((i) => i.id === s.activeItemId) ?? null
  );
  const addItem = useStudioStore((s) => s.addItem);
  // A render takes over the primary action: it becomes the Stop button. A shot started in a project
  // that is no longer on the stage counts too - the engine still holds its job.
  const runningItem = useStudioStore(
    (s) =>
      s.items.find((i) => i.status === "generating") ??
      s.sessions.flatMap((session) => session.items).find((i) => i.status === "generating") ??
      null
  );

  // --- Conditioning slot (Animate to Video) ---
  const conditioning = useComposerStore((s) => s.conditioning);
  const setConditioning = useComposerStore((s) => s.setConditioning);

  // --- Choices (persisted by the composer store) ---
  const aspect = useComposerStore((s) => s.aspect);
  const setAspect = useComposerStore((s) => s.setAspect);
  const tier = useComposerStore((s) => s.tier);
  const setTier = useComposerStore((s) => s.setTier);
  const clipSeconds = useComposerStore((s) => s.clipSeconds);
  const setClipSeconds = useComposerStore((s) => s.setClipSeconds);
  const promptPlus = useComposerStore((s) => s.promptPlus);
  const setPromptPlus = useComposerStore((s) => s.setPromptPlus);
  const promptPlusThinking = useComposerStore((s) => s.promptPlusThinking);
  const setPromptPlusThinking = useComposerStore((s) => s.setPromptPlusThinking);
  // What the choice puts on the wire: nothing for the family's own, 0 for none (a real value, kept with !== undefined)
  const promptPlusThinkingTokens = promptPlusThinkingTokensOf(promptPlusThinking);
  const rgba = useComposerStore((s) => s.rgba);
  const setRgba = useComposerStore((s) => s.setRgba);

  // --- Conditioning rack (Z-051): last frame, control clip, guide mode ---
  const rackEnd = useRackStore((s) => s.endUrl);
  const rackStart = useRackStore((s) => s.startUrl);
  const rackGuide = useRackStore((s) => s.guideFrames);
  const rackMode = useRackStore((s) => s.guideMode);
  const guideSourceSize = useRackStore((s) => s.guideSourceSize);
  const outpaintEnabled = useRackStore((s) => s.outpaintEnabled);
  const outpaintFitAspect = useRackStore((s) => s.outpaintFitAspect);
  const outpaintMargins = useRackStore((s) => s.outpaintMargins);
  const rackShapeId = useRackStore((s) => s.shape);
  const rackFrames = useRackStore((s) => s.frames);
  const setRackFrames = useRackStore((s) => s.setFrames);
  const setRackShape = useRackStore((s) => s.setShape);
  const rack = rackPayload(rackEnd, rackGuide, rackMode);
  // FastH3 reference pictures (Z-668). Read apart from the rack: a run with pictures and no end frame or clip has no
  // rack payload (rackPayload is null), and its pictures must still travel.
  const rackRefs = useRackStore((s) => s.refImages);
  const rackRefSize = useRackStore((s) => s.refSize);
  const kreaRefImages = useRackStore((s) => s.kreaRefImages);
  const kreaRefMode = useRackStore((s) => s.kreaRefMode);
  const kreaPoseImage = useRackStore((s) => s.kreaPoseImage);
  const kreaPoseMode = useRackStore((s) => s.kreaPoseMode);

  // --- Generation defaults ---
  const steps = useSettingsStore((s) => s.steps);
  const cfgScale = useSettingsStore((s) => s.cfgScale);
  const setCfgScale = useSettingsStore((s) => s.setCfgScale);
  const sampler = useSettingsStore((s) => s.sampler);
  const setSampler = useSettingsStore((s) => s.setSampler);
  const denoisingStrength = useSettingsStore((s) => s.denoisingStrength);
  const setDenoisingStrength = useSettingsStore((s) => s.setDenoisingStrength);
  const seed = useSettingsStore((s) => s.seed);
  const setSeed = useSettingsStore((s) => s.setSeed);
  // Z-844 (NW-5): the sentence a clamped seed edit leaves on the row, cleared by the next clean edit
  const [seedClampNote, setSeedClampNote] = useState<string | null>(null);
  const seedLocked = useSettingsStore((s) => s.seedLocked);
  const setSeedLocked = useSettingsStore((s) => s.setSeedLocked);
  // The Studio mode (Z-187/D4): the gateway expands it server-side, so the Studio holds the name, never the recipe
  const studioPreset = useSettingsStore((s) => s.studioPreset);
  const setStudioPreset = useSettingsStore((s) => s.setStudioPreset);
  const negativePrompt = useSettingsStore((s) => s.negativePrompt);
  const setNegativePrompt = useSettingsStore((s) => s.setNegativePrompt);

  // --- Hardware / Engine settings (Attention & Profiles) ---
  const engineSettings = useEngineStore((s) => s.settings);
  const setAttention = useEngineStore((s) => s.setAttention);
  const attentionModes = useEngineStore((s) => s.attentionModes);
  // What Auto resolves to on this card, so the Auto chip can name the backend it will really run (Z-389).
  const attentionPlatform = platformAttention(engineSettings.hardware);

  // --- Model card + catalogue (reads the shared model store) ---
  const models = useModelStore((s) => s.models);
  // each family's own recipe, for the "auto" readouts (Z-184)
  const familyDefaults = useModelStore((s) => s.familyDefaults);
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const selectModel = useModelStore((s) => s.selectModel);
  const selectVideoModel = useModelStore((s) => s.selectVideoModel);
  const [modelListOpen, setModelListOpen] = useState(false);

  const closePanel = useShellStore((s) => s.close);

  // --- Prompt well ---
  // The prompt text lives in the composer store, so a new session can clear it and put the cursor back in.
  const prompt = useComposerStore((s) => s.prompt);
  const setPrompt = useComposerStore((s) => s.setPrompt);
  const styleIds = useComposerStore((s) => s.styleIds);
  const setStyles = useComposerStore((s) => s.setStyles);
  const promptRef = useRef<HTMLTextAreaElement | null>(null);
  const setPromptRef = useCallback((el: HTMLTextAreaElement | null) => {
    promptRef.current = el;
    bindPromptField(el);
  }, []);
  // The camera move is a composer choice (Z-028): persisted, and sent with the job.
  const cameraMotion = useComposerStore((s) => s.cameraMotion);
  const setCameraMotion = useComposerStore((s) => s.setCameraMotion);
  // The LoRA stack (Z-031) travels with every run; the drawer above is its only editor.
  const loraStack = useLoraStore((s) => s.stack);
  const setStackWeight = useLoraStore((s) => s.setWeight);
  const removeStackEntry = useLoraStore((s) => s.remove);
  // Studio settings drawer (Z-665 follow-on; owner word 23:01 "mount it"). Its controls write the same stores as the deck.
  const [studioSettingsOpen, setStudioSettingsOpen] = useState(false);
  const setSteps = useSettingsStore((s) => s.setSteps);

  // A request for the cursor while the inspector is folded away (a new project, a click on Write a prompt)
  // opens it first.
  useEffect(() => {
    bindPromptOpener(() => useShellStore.getState().open("inspector"));
    return () => bindPromptOpener(null);
  }, []);

  // The well grows with what is written, and shrinks back when the text is cleared from outside.
  useLayoutEffect(() => {
    const el = promptRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(Math.max(el.scrollHeight, PROMPT_MIN_HEIGHT_PX), PROMPT_MAX_HEIGHT_PX)}px`;
  }, [prompt]);

  // --- Mode: the selected checkpoint decides still-image vs video ---
  const selectedModel = models.find((m) => m.model_id === selectedModelId) ?? null;

  // Z-411: the route answers for a named family, and the gateway makes a job carrying a control clip or a frame not
  // runnable (routing.py `_refused_input`) with the reason named; nothing runs on a Python worker any more. So the
  // fields are not stripped here for a loaded checkpoint; the rack shows the route note instead. The strips below stay
  // for a run with no family named.
  const guidesRefused = routeRefusesGuides(selectedModel?.route ?? null, selectedModel?.engine_family ?? null);
  const imagesRefused = routeRefusesImages(selectedModel?.route ?? null, selectedModel?.engine_family ?? null);
  const qualityRefused = routeRefusesQuality(selectedModel?.route ?? null);
  const rackForRun = rack
    ? {
        ...rack,
        guideFrames: guidesRefused ? null : rack.guideFrames,
        guideMode: guidesRefused ? ("" as const) : rack.guideMode,
        imageEndUrl: imagesRefused ? null : rack.imageEndUrl,
      }
    : rack;
  const mode = kindOfModel(selectedModel);
  // The engine family decides the clip-length envelope (H3 5 s, FastH3 10 s, LTX 30 s) and the rack's grid.
  const family = selectedModel?.engine_family ?? null;
  // A picked mode this family's core has no path for is a request the engine drops (Z-390: the LTX manifests
  // declare SDPA only, and the two-stage validator never reads the field). The sentence sits under the chips
  // the pick was made on, not only in the settings drawer.
  // The pick, not only the applied value: a change is queued until the next job (Z-424).
  const chosenAttentionId = chosenAttention(engineSettings);
  const attentionRefusal = attentionRefusalNote(family, chosenAttentionId);
  const runnable = isRunnable(selectedModel);
  const promptPlusState = featureOfModel(selectedModel, "prompt_enhancer");
  // What Prompt+ puts on a generate call, the same at every site: on only when the checkpoint can run it, and the
  // reasoning allowance only when the Studio chose one (0 is a choice, kept with !== undefined)
  const promptPlusOptions =
    promptPlus && promptPlusState === "ready"
      ? {
          promptEnhancer: true,
          ...(promptPlusThinkingTokens !== undefined ? { promptEnhancerThinking: promptPlusThinkingTokens } : {}),
        }
      : {};
  const rgbaState = featureOfModel(selectedModel, "rgba");
  const kreaPosePvState = featureOfModel(selectedModel, "krea_pose_pv");

  const stageEmpty = items.length === 0;
  // What Prompt+ wrote for the shot on the stage. The prompt field keeps the words as typed, so without
  // this the rewrite is only visible by hovering a chip on the Stage.
  const rewrittenPrompt = activeItem?.promptUsed?.trim() || null;
  // How long that rewrite took, as the engine timed it. A fixed range used to stand here (removed with
  // Z-157): the decode path changed underneath it, and the engine stamps the real figure on every
  // Prompt+ job as `prompt_enhancer_seconds`, so the shot says what it cost instead of the panel guessing.
  const rewrittenSeconds = activeItem?.promptEnhancerSeconds ?? null;
  const lastRewriteSeconds =
    items.find((it) => typeof it.promptEnhancerSeconds === "number")?.promptEnhancerSeconds ?? null;
  const animating = conditioning !== null && mode !== "image";
  const canAnimate = !!conditioning?.url;
  const imageMode = mode === "image";

  const [showAdvancedPrompt, setShowAdvancedPrompt] = useState(false);
  const [isEnhancingPrompt, setIsEnhancingPrompt] = useState(false);
  // Z-387: how long the open rewrite has been waiting, and whether this session has run one before. Both are
  // the Studio's own facts; the gateway's bounds are not, which is why no line here names one.
  const [enhanceElapsedMs, setEnhanceElapsedMs] = useState(0);
  const [enhanceFirstAttempt, setEnhanceFirstAttempt] = useState(true);
  const [enhanceMode, setEnhanceMode] = useState<"text" | "text_image">("text");
  const [enhanceError, setEnhanceError] = useState<string | null>(null);
  // The rewrite waits here until it is accepted (Z-159). It is deliberately not written into the prompt
  // field on arrival: the user's own words are theirs until they say otherwise.
  const [enhanceDraft, setEnhanceDraft] = useState<EnhanceDraft | null>(null);
  // The core said the rewrite changed nothing (handoff Section 5): there is no card to accept, and the owner is
  // told so rather than shown their own words as what Prompt+ wrote.
  const [enhanceUnchanged, setEnhanceUnchanged] = useState(false);
  const [enhanceSavedNote, setEnhanceSavedNote] = useState<string | null>(null);
  const [savePromptStatus, setSavePromptStatus] = useState<string | null>(null);
  const [qualityState, setQualityState] = useState<QualityState>(DEFAULT_QUALITY_STATE);
  const updateQuality = useCallback(<K extends keyof QualityState>(key: K, val: QualityState[K]) => {
    setQualityState((prev) => ({ ...prev, [key]: val }));
  }, []);
  const { prompts: savedPrompts, savePrompt, deletePrompt } = usePromptStore();

  const lastUsedPrompt =
    activeItem?.promptUsed?.trim() ||
    activeItem?.prompt?.trim() ||
    (items[0]?.promptUsed?.trim() || items[0]?.prompt?.trim()) ||
    null;

  const controlImageUrl =
    rackStart ||
    conditioning?.url ||
    (activeItem?.type === "image" && activeItem.url ? activeItem.url : undefined) ||
    rackEnd ||
    (rackGuide && rackGuide[0]) ||
    (activeItem?.url && !activeItem.url.endsWith(".mp4") ? activeItem.url : undefined);
  const hasControlImage = !!controlImageUrl;
  // A rewrite of text the field no longer holds: the card says so, and the re-run control offers itself
  // instead of sitting there looking like it is still describing what is on screen (Z-161).
  const enhanceStale = draftIsStale(enhanceDraft, prompt);

  // The wait's clock, running only while the call is open. Half-second ticks: the line prints whole seconds, so a
  // one-second timer would sometimes sit a beat behind the number it just printed.
  useEffect(() => {
    if (!isEnhancingPrompt) {
      setEnhanceElapsedMs(0);
      return;
    }
    const started = Date.now();
    const id = window.setInterval(() => setEnhanceElapsedMs(Date.now() - started), 500);
    return () => window.clearInterval(id);
  }, [isEnhancingPrompt]);

  const handleEnhance = async (enhanceModeChoice: "text" | "text_image") => {
    if (!prompt.trim() && enhanceModeChoice === "text") return;
    setIsEnhancingPrompt(true);
    setEnhanceMode(enhanceModeChoice);
    setEnhanceError(null);
    setEnhanceSavedNote(null);
    setEnhanceUnchanged(false);
    try {
      // Z-648: the selected clip's own length, so the rewrite is scaled to the clip it will be sent with
      const enhanceSeconds = clip ? enhanceDurationSeconds(secondsOfFrames(clip, clipChoice(clip, clipSeconds, family).frames)) : null;
      const res = await dispatchEnhancePrompt(
        prompt,
        enhanceModeChoice,
        enhanceModeChoice === "text_image" ? controlImageUrl : undefined,
        seed ?? 42,
        enhanceSeconds,
        promptPlusThinkingTokens
      );
      if (res.ok && res.rewritten === false) {
        setEnhanceDraft(null);
        setEnhanceUnchanged(true);
      } else if (res.ok && res.enhancedPrompt) {
        // Into the card, not into the prompt field: Accept is the only path from here to the field.
        setEnhanceDraft({
          text: res.enhancedPrompt,
          source: prompt,
          seconds: typeof res.seconds === "number" && res.seconds > 0 ? res.seconds : null,
        });
      } else {
        setEnhanceError(res.error || "Enhancement failed");
      }
    } catch (err: unknown) {
      setEnhanceError(err instanceof Error ? err.message : String(err));
    } finally {
      // The button comes back whatever happened, including a throw from the call itself (Z-161): the only
      // thing that may leave it disabled is a call still in flight.
      setIsEnhancingPrompt(false);
      // The first-click warning is spent once a click has run, whatever it returned (Z-387): it describes a
      // cold load, and after one attempt the kernel cache is warm whether the answer was good or a 504.
      setEnhanceFirstAttempt(false);
    }
  };

  const handleAcceptDraft = () => {
    if (!enhanceDraft) return;
    setPrompt(enhanceDraft.text.trim());
    // Z-647: an accepted rewrite is the prompt now. Clear the Prompt Enhancer toggle in the same action, so the
    // next Animate or Generate click sends the accepted text once, unenhanced.
    setPromptPlus(false);
    setEnhanceDraft(null);
    setEnhanceSavedNote(null);
  };

  const handleSaveDraft = () => {
    if (!enhanceDraft || !enhanceDraft.text.trim()) return;
    const text = enhanceDraft.text.trim();
    const title = text.slice(0, 32) + (text.length > 32 ? "..." : "");
    savePrompt(title, text, negativePrompt, undefined, aspect);
    setEnhanceSavedNote("Saved to the prompt library.");
    setSavePromptStatus("Saved rewrite to library!");
    setTimeout(() => setSavePromptStatus(null), 2500);
  };

  const handleSaveCurrentPrompt = () => {
    if (!prompt.trim()) return;
    const title = prompt.trim().slice(0, 32) + (prompt.trim().length > 32 ? "..." : "");
    savePrompt(title, prompt.trim(), negativePrompt, undefined, aspect);
    setSavePromptStatus("Saved current prompt!");
    setTimeout(() => setSavePromptStatus(null), 2500);
  };

  const handleSaveLastPrompt = () => {
    if (!lastUsedPrompt) return;
    const title = lastUsedPrompt.slice(0, 32) + (lastUsedPrompt.length > 32 ? "..." : "");
    savePrompt(title, lastUsedPrompt, undefined, undefined, aspect);
    setSavePromptStatus("Saved last prompt!");
    setTimeout(() => setSavePromptStatus(null), 2500);
  };

  // Frame grid of the checkpoint a clip would render on; stills and files the
  // engine does not know carry none, which hides the length chips.
  const clip = selectedModel?.clip ?? null;
  // The family's rated duration envelope: H3 up to 5 s, FastH3 Omni 5 to 10 s, LTX up to 30 s (Lead directive
  // 2026-10-29 19:52). The chips list its frames and stop at its ceiling.
  const lengthEnvelope = lengthEnvelopeFor(family);

  // The aspect the active mode can show: the stored choice may belong to the
  // other mode (Auto and the 3:x shapes only exist for stills).
  const videoAspect = ASPECT_RATIO_PRESETS.some((p) => p.label === aspect) ? aspect : "16:9";
  const imageAspect =
    aspect === AUTO_ASPECT || IMAGE_ASPECTS.some((a) => a.label === aspect)
      ? aspect
      : AUTO_ASPECT;
  const shape = imageMode ? resolveImageShape(imageAspect, tier, prompt) : null;
  const videoPreset = ASPECT_RATIO_PRESETS.find((p) => p.label === videoAspect) ?? null;

  // The H3 frame, honoured only on an H3 checkpoint: a shape picked for H3 must not leak into a Wan run after
  // the model changes. One value is derived here and used for the row, the readout and the request (Z-163), so
  // the three cannot drift: the picked shape, else the shape the current aspect resolves to on this family
  // (16:9 -> 832x480, 9:16 -> 480x832), else the family's own measured landscape frame. Before Z-163 the row
  // was the generic aspect list and the request was the rack's shape, so a 1:1 chip stayed lit over a 832x480
  // run. The three presets are the family's own validated frames; 1:1 (640x640), 4:3 (768x576) and 2.39:1
  // (832x352) are legal pixels for H3 - both sides a multiple of 16 - but they are not presets of its table,
  // so the merge narrows the H3 row to the three. Widening it is a change to H3_SIZE_PRESETS, in one place.
  const h3Run = isH3Family(selectedModel?.engine_family ?? null);
  const h3Shape = h3Run
    ? sizePresetById(rackShapeId) ??
      (videoPreset ? sizePresetFor(videoPreset.width, videoPreset.height) : null) ??
      sizePresetById("832x480")
    : null;
  const rackShape = h3Shape;
  const rackResolution = rackShape ? `${rackShape.width}x${rackShape.height}` : null;
  // The rack's length wins over the length chip when both are set: it is the more specific control, and the
  // rack writes the chip's own choice as well, so the two agree unless one was set from a stale build.
  // the rack's length must be a count this checkpoint's grid renders as-is, or it is ignored
  const rackFrameCount =
    h3Run && rackFrames !== null && clip !== null && isOnClipGrid(clip, rackFrames) ? rackFrames : null;
  const [imageSourceSize, setImageSourceSize] = useState<[number, number] | null>(null);
  const imageConditioningUrl =
    imageMode && takesOutpaint(family)
      ? (startFrameFor(rackStart, conditioning?.url)?.url ?? null)
      : null;
  useEffect(() => {
    if (!imageConditioningUrl) {
      setImageSourceSize(null);
      return;
    }
    let cancelled = false;
    const probe = new Image();
    probe.onload = () => {
      if (!cancelled && probe.naturalWidth > 0 && probe.naturalHeight > 0) {
        setImageSourceSize([probe.naturalWidth, probe.naturalHeight]);
      }
    };
    probe.onerror = () => {
      if (!cancelled) setImageSourceSize(null);
    };
    probe.src = imageConditioningUrl;
    return () => {
      cancelled = true;
    };
  }, [imageConditioningUrl]);

  const selectedTargetWidth = h3Shape ? h3Shape.width : (videoPreset?.width ?? 832);
  const selectedTargetHeight = h3Shape ? h3Shape.height : (videoPreset?.height ?? 480);
  const outpaintPreview = imageMode
    ? takesOutpaint(family) && shape && imageSourceSize
      ? computeOutpaintPreview({
          family,
          guideMode: "V",
          sourceSize: imageSourceSize,
          selectedWidth: shape.width,
          selectedHeight: shape.height,
          enabled: outpaintEnabled,
          fitAspect: outpaintFitAspect,
          margins: outpaintMargins,
        })
      : null
    : computeOutpaintPreview({
        family,
        guideMode: rackForRun?.guideFrames ? rackForRun.guideMode : "",
        sourceSize: guideSourceSize,
        selectedWidth: selectedTargetWidth,
        selectedHeight: selectedTargetHeight,
        enabled: outpaintEnabled,
        fitAspect: outpaintFitAspect,
        margins: outpaintMargins,
      });

  // Z-665 pin gap 2/2 (msg-513): the core refuses every camera move but "static" (routeLimits.ts, ipc_engine.cpp:455
  // and :530), and the gateway makes a job with such a move not runnable, with the reason named (Z-411; the Python
  // worker that once took it is gone). So a named family keeps the move and its note says the job is refused, and only a
  // checkpoint with no family on record is refused: then the run cannot tell which route takes the move, and the stored
  // move is not sent.
  const moveRefused = routeRefusesCameraMove(selectedModel?.route ?? null, selectedModel?.engine_family ?? null);
  const moveInEffect = moveRefused ? "static" : cameraMotion;
  const moveWorkerNote = cameraWorkerNote(selectedModel?.route ?? null, selectedModel?.engine_family ?? null, moveInEffect);
  // Z-665 (msg-512): the core refuses a cfg other than 1.0, a partial denoise, and a negative on the H3 route
  // (routeLimits.ts `coreRefusedSampling`). The gateway makes such a job not runnable, with the reason named, so the
  // drawer's values are sent as they are; the note under the sliders says the job is refused for them.
  // Z-665 (msg-512): nothing is pinned to the core's values any more. The gateway reads cfg, the partial denoise and a
  // non-empty negative (routing.py `job_inputs`), and a job carrying one the core refuses is not runnable, with the
  // reason named. So the owner's values travel on every route, and the note under the sliders says which ones this
  // run sends that the core would refuse (routeLimits.ts `workerSamplingNote`).
  // 0 = "the family's own recipe" on both routes (samplingChoice.ts), never the old hardcoded 1.0/8
  const cfgInEffect = cfgForRequest(cfgScale, null);
  const denoiseInEffect = denoisingStrength;
  const samplingNote = workerSamplingNote(selectedModel?.route ?? null, family, {
    cfg: cfgScale,
    denoisingStrength: denoisingStrength,
    negative: composeStyledNegative(negativePrompt, styleIds),
  });
  // M458 Z-644 mirror (msg-475): a partial denoise on the families that act on a first frame needs a picture; the
  // Studio names that before a run, in its own words (denoiseInput.ts), where the gateway would answer 422
  const denoiseNotice = denoiseRefusal(denoiseInEffect, family, !imagesRefused && Boolean(rackStart || conditioning?.url));
  // What the guidance row prints: the core's pinned 1.0, the user's own scale, or the family's own guidance from
  // the catalogue (Z-184/D5: `family_catalog` publishes `defaults.cfg` beside `steps`, so the row can print the
  // number a "no opinion" run applies instead of a bare "auto").
  const familyRecipe = selectedModel?.engine_family
    ? familyDefaults[selectedModel.engine_family] ?? null
    : null;
  const cfgShown = cfgReadout(cfgScale, null, familyRecipe?.cfg ?? null);
  // Z-380 (Studio Parity gap 1): the sampler is the legacy pipelines' `sample_solver`, so the control is offered only
  // where a route applies it. A core route runs its own sampler, and drawing a dropdown there - or sending the name -
  // would promise a choice the picture never takes (Z-028). No list from the family means no control either: a family
  // with one sampler has nothing to choose.
  const samplerChoices = solverChoicesFor(familyRecipe, selectedModel?.route ?? null);
  const samplerOffered = canChooseSampler(selectedModel?.route ?? null) && samplerChoices.length > 1;
  // a stored name this family does not list reads as "the family's own" here, so the select never shows a value the
  // gateway would refuse; the store itself keeps the word, and the wire drops it on a core route
  const samplerShown = sampler !== null && samplerChoices.some((c) => c.value === sampler) ? sampler : "";
  // Steps are the family's when the Studio has no choice of its own; the catalogue publishes each family's recipe
  // (useModelStore.familyDefaults <- GET /api/v1/families), so the progress bar has a denominator before the first
  // telemetry frame instead of waiting for it.
  const familyStepCount = familyRecipe?.steps ?? null;
  const stepsShown = stepsReadout(steps, familyStepCount);
  const runSteps = stepsForRequest(steps) || familyStepCount || 0;
  // Z-381: a prompt list is one prompt per line, and the batch button appears once there is more than one shot
  // to run - the ordinary single-shot submit below is untouched.
  const batchLines = batchPromptLines(prompt).length;
  // The sampler and shift the family runs with, printed only where the legacy route really passes them
  // (`engine_bridge.py:1887`/`:1916`); on a native/hybrid checkpoint the core's own pipeline owns them.
  const recipeShown = recipeReadout(familyRecipe, routeIsCore(selectedModel?.route ?? null));
  // The modes this family publishes, and the one this run asks for (Z-187/D4). A family with no `fast` recipe gets
  // no control at all rather than a one-choice row, and the choice is re-resolved against the family on every
  // render: a mode picked for Wan 2.2 is not sent for a checkpoint the gateway has no recipe for.
  const modeChoices = familyRecipe?.presets ?? [];
  const fastAvailable = modeChoices.includes("fast");
  const modeForRequest = presetForRequest(studioPreset, familyRecipe);

  // --- Saved presets (Z-166) ---
  // What the panel saves is what this run would ask for, read from the stores that own each field rather than
  // from a copy: a preset captured from stale local state is a preset that does not reproduce the shot. The
  // frame is `h3Shape` on an H3 checkpoint (the same value the row and the request use) and null elsewhere,
  // because on the other families the aspect is the frame.
  const presetConfig = captureConfig({
    aspect,
    tier,
    clipSeconds,
    styleIds,
    cameraMotion,
    promptPlus,
    rgba,
    negativePrompt,
    cfgScale: cfgScale ?? 0,   // 0 = the family's own guidance (samplingChoice.ts)
    denoisingStrength,
    seedLocked,
    shape: h3Shape ? h3Shape.id : null,
    frames: rackFrameCount,
  });

  // Applying a preset writes the same fields back through their own setters - never through `setState`, so
  // every store keeps its own normalization (clip seconds, style ids, the tier list). The calls live in
  // `@/lib/presets` so the probe can apply one to these very stores in Node.
  const onApplyPreset = (preset: UserPreset) =>
    applyPreset(preset, {
      setAspect,
      setTier,
      setClipSeconds,
      setPromptPlus,
      setRgba,
      setStyles,
      setCameraMotion,
      setNegativePrompt,
      setCfgScale,
      setDenoisingStrength,
      setSeedLocked,
      setShape: setRackShape,
      setFrames: setRackFrames,
    });

  // Selecting a completed still loads it into the conditioning slot, so the
  // animate workflow is one click ready. A manual clear is respected only
  // while that same still stays active — moving the selection (or "+ New")
  // forgets it, so re-selecting the still primes the slot again. Image mode
  // primes it too: there the slot is the reference photo the next still is
  // drawn from (Z-168). That does not hijack Enter - `animating` is
  // mode-gated, so a primed slot in image mode still reads "Generate image".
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

  // Animate to Video runs on a video checkpoint, and the hop to one belongs to whoever asked for the
  // animation: the Stage's Animate action switches the model before it primes the slot (Z-169). An effect
  // here cannot decide it - `animating` is mode-gated, so "primed while in image mode" is never an animation
  // request; it is a still chosen as a reference photo.

  // "+ New" resets the stage to its empty state; the deck returns to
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

  // Picking a checkpoint folds the list back into the card.
  const pickedModelRef = useRef(selectedModelId);
  useEffect(() => {
    if (modelListOpen && pickedModelRef.current !== selectedModelId) {
      setModelListOpen(false);
    }
    pickedModelRef.current = selectedModelId;
  }, [selectedModelId, modelListOpen]);

  /** Dispatch a freshly minted item and flag it errored on refusal. */
  const dispatchItem = (itemId: string, call: Parameters<typeof dispatchGenerate>[0]) => {
    void dispatchGenerate({ ...call, itemId }).then((ok) => {
      if (!ok) useStudioStore.getState().updateItem(itemId, { status: "error" });
    });
  };

  /**
   * Resolve when a minted shot has settled, in the store's own words: it finished, it was stopped, the guard
   * stopped it (Z-307), or it failed. The batch runner waits on this rather than on the dispatch, which answers
   * when the gateway accepts the job (Z-381).
   */
  const waitSettled = (itemId: string): Promise<BatchSettlement> =>
    new Promise((resolve) => {
      const read = (): BatchSettlement | null => {
        const item = useStudioStore.getState().itemById(itemId);
        if (!item || item.status === "generating") return null;
        if (item.status === "cancelled") return { kind: "cancelled" };
        if (item.failureKind === "vram_violation") return { kind: "guard", frames: item.frames ?? null };
        if (item.status === "error") return { kind: "failed", detail: item.failure ?? null };
        return { kind: "completed" };
      };
      const now = read();
      if (now !== null) {
        resolve(now);
        return;
      }
      const unsubscribe = useStudioStore.subscribe(() => {
        const settled = read();
        if (settled !== null) {
          unsubscribe();
          resolve(settled);
        }
      });
    });

  /**
   * Generate: mint a generating item (a still for image checkpoints, a clip
   * for video ones), then dispatch it. Stills carry their explicit pixel
   * shape both on the item and on the wire. Returns whether a run started.
   */
  const handleGenerate = (promptOverride?: string, seedOverride?: number): string | null => {
    const typed = (promptOverride ?? prompt).trim();
    if (!typed || !runnable) return null;
    // The style chips augment what the engine receives; the field keeps the typed words (Z-032).
    const text = composeStyledPrompt(typed, styleIds);
    const styledNegative = composeStyledNegative(negativePrompt, styleIds);
    // a batch shot carries its own seed (Z-381): a locked sweep walks seed, seed + 1, ... and the Studio's own
    // field is left as the user set it, so the next manual run does not inherit a shot's seed
    const runSeed =
      seedOverride !== undefined && seedOverride !== null
        ? seedOverride
        : seedLocked && seed !== null && seed >= 0
          ? seed
          : randomSeed();
    if (seedOverride === undefined && !seedLocked) {
      setSeed(runSeed);
    }
    const base = {
      id: newStudioItemId(),
      url: "",
      thumbnailUrl: "",
      prompt: text,
      negativePrompt: styledNegative,
      seed: runSeed,
      status: "generating" as const,
      step: 0,
      totalSteps: runSteps,
      ...(selectedModelId ? { modelId: selectedModelId } : {}),
    };
    if (imageMode) {
      // Auto aspect follows the user's words, not the style clauses they did not type.
      const resolved = resolveImageShape(imageAspect, tier, typed);
      // the rack's first frame, else the slot: a cleared slot means a text-only still (Z-169)
      const startImage = startFrameFor(rackStart, conditioning?.url);
      const imageOutpaint =
        takesOutpaint(family) && startImage
          ? computeOutpaintPreview({
              family,
              guideMode: "V",
              sourceSize: imageSourceSize,
              selectedWidth: resolved.width,
              selectedHeight: resolved.height,
              enabled: outpaintEnabled,
              fitAspect: outpaintFitAspect,
              margins: outpaintMargins,
            })
          : null;
      // an option only travels when the checkpoint can run it right now
      const options = {
        ...promptPlusOptions,
        ...(rgba && rgbaState === "ready" ? { rgba: true } : {}),
      };
      const item: StudioItem = {
        ...base,
        type: "image",
        aspectRatio: imageOutpaint?.applied
          ? `${imageOutpaint.outputWidth}:${imageOutpaint.outputHeight}`
          : resolved.aspectLabel,
        width: imageOutpaint?.applied ? imageOutpaint.outputWidth : resolved.width,
        height: imageOutpaint?.applied ? imageOutpaint.outputHeight : resolved.height,
        ...(startImage ? { thumbnailUrl: startImage.url } : {}),
        ...options,
      };
      addItem(item);
      dispatchItem(item.id, {
        prompt: text,
        negativePrompt: styledNegative,
        loras: loraPayload(loraStack),
        preset: modeForRequest,
        resolution: `${resolved.width}x${resolved.height}`,
        seed: item.seed,
        cfg: cfgInEffect,
        denoisingStrength: denoiseInEffect,
        ...(startImage ? { imageStartUrl: startImage.url } : {}),
        ...(startImage && takesOutpaint(family)
          ? { outpaintEnabled, outpaintFitAspect, outpaintMargins }
          : {}),
        ...kreaConditioningFields(
          selectedModel?.engine_family ?? null,
          kreaRefImages,
          kreaRefMode,
          kreaPoseImage,
          kreaPoseMode
        ),
        ...options,
        ...(qualityRefused ? {} : { quality: qualityState }),
      });
      return item.id;
    }
    // the length travels as the frame count the chips name, already on the checkpoint's own grid
    const frames = rackFrameCount ?? (clip ? clipChoice(clip, clipSeconds, family).frames : undefined);
    // the rack's first frame, else the slot: a cleared slot means text-to-video (Z-169). On a route whose core
    // validator refuses images there is no first frame to send, so the run would be text-to-video. Z-411: a named family
    // is not refused here; the gateway refuses the job for it and the rack's note says so (routeLimits.ts).
    // When spatial outpainting is active with only the stage's implicit still (rackStart === null), omit auto
    // imageStartUrl so full-frame borders aren't locked; explicit First frame drops still travel and have borders bypassed on backend.
    const startImage =
      imagesRefused || (outpaintPreview?.applied && rackStart === null)
        ? null
        : startFrameFor(rackStart, conditioning?.url);
    // Z-646: the continue choice is refused here, before a clip exists, when the gateway would refuse it
    const continueChoice = useContinuationStore.getState();
    if (continuationRefusal(continueChoice, family, Boolean(startImage))) return null;
    // M458 Z-644 mirror (msg-475): the partial denoise the run would send, refused without a picture before it exists
    if (denoiseRefusal(denoiseInEffect, family, Boolean(startImage))) return null;
    const videoOptions = {
      ...promptPlusOptions,
    };
    const item: StudioItem = {
      ...base,
      type: "video",
      aspectRatio: outpaintPreview?.applied
        ? `${outpaintPreview.outputWidth}:${outpaintPreview.outputHeight}`
        : (rackShape?.aspect ?? videoAspect),
      ...(outpaintPreview?.applied
        ? { width: outpaintPreview.outputWidth, height: outpaintPreview.outputHeight }
        : rackShape
          ? { width: rackShape.width, height: rackShape.height }
          : {}),
      ...(startImage ? { thumbnailUrl: startImage.url } : {}),
      ...(frames ? { frames } : {}),
      ...videoOptions,
    };
    addItem(item);
    dispatchItem(item.id, {
      prompt: text,
      negativePrompt: styledNegative,
      cameraMotion: moveInEffect,
      loras: loraPayload(loraStack),
      preset: modeForRequest,
      ...(rackResolution ? { resolution: rackResolution } : { aspectRatio: videoAspect }),
      seed: item.seed,
      cfg: cfgInEffect,
      denoisingStrength: denoiseInEffect,
      ...videoOptions,
      ...(frames ? { frames } : {}),
      // the rack's first frame, or the slot's still, is image_start; with neither the run is text-to-video
      ...(startImage ? { imageStartUrl: startImage.url } : {}),
      ...(rackForRun
        ? {
            imageEndUrl: rackForRun.imageEndUrl,
            guideFrames: rackForRun.guideFrames,
            guideMode: rackForRun.guideMode,
            guideRaw: isRawGuideFamily(family),
            ...(rackForRun.guideFrames && takesOutpaint(family)
              ? { outpaintEnabled, outpaintFitAspect, outpaintMargins }
              : {}),
          }
        : {}),
      ...referenceFields(selectedModel?.engine_family ?? null, rackRefs, rackRefSize, imagesRefused),
      continuation: continuationFields(continueChoice),
      ...(qualityRefused ? {} : { quality: qualityState }),
    });
    return item.id;
  };

  /**
   * Run the prompt list as a batch (Z-381): the shots go through `handleGenerate` - the same single-job door a
   * click uses - one at a time, each waiting for the one before it to settle. A stop, a guard spill or a failure
   * ends the batch with that shot's own sentence; nothing after it is sent.
   */
  const runBatchList = async () => {
    const expanded = expandBatchManifest({
      mode: "prompt_list",
      promptListText: prompt,
      seed: seed ?? 0,
      seedLocked,
    });
    if (!expanded.ok) {
      // the refusal is the manifest's own sentence, shown where the queue would be
      useStudioStore.getState().startBatch([{ prompt: expanded.refusal, seed: 0 }]);
      return;
    }
    useStudioStore.getState().startBatch(expanded.shots);
    let current: string | null = null;
    const outcome = await runBatch(expanded.shots, {
      start: async (shot, index) => {
        useStudioStore.getState().setBatchPosition(index);
        current = handleGenerate(shot.prompt, shot.seed);
        return current !== null;
      },
      settled: async () => (current === null ? { kind: "failed", detail: null } : waitSettled(current)),
      stillWanted: () => useStudioStore.getState().batch !== null,
    });
    const sentence = batchOutcomeSentence(outcome, expanded.shots.length);
    useStudioStore.getState().haltBatch(
      sentence ?? (outcome.finished ? `Batch finished: ${expanded.shots.length} shots` : "The batch did not finish.")
    );
  };

  /** Animate to Video: branch the conditioned still into a video run. Returns whether a run started. */
  const handleAnimate = (): boolean => {
    if (!conditioning?.url) return false;
    // Only a newly typed prompt is composed. An inherited one (the branch's own) already carries the look it was
    // made with — composing it again would append the same clause twice.
    const typed = prompt.trim();
    const text = typed ? composeStyledPrompt(typed, styleIds) : conditioning.prompt;
    const styledNegative = typed ? composeStyledNegative(negativePrompt, styleIds) : negativePrompt;
    const modelId = selectVideoModel();
    // the clip runs on the video checkpoint just chosen, which has its own frame grid
    const runModel = models.find((m) => m.model_id === modelId) ?? selectedModel;
    const runClip = runModel?.clip ?? null;
    // the rack's H3 shape and length follow the checkpoint this run really lands on, not the one that was
    // selected when the chips were pressed (Animate switches the model itself)
    const runH3 = isH3Family(runModel?.engine_family ?? null);
    // the same rule the Format row reads: the picked shape, else the family's own landscape frame
    const runShape = runH3 ? sizePresetById(rackShapeId) ?? sizePresetById("832x480") : null;
    // the move and the sampling follow the checkpoint this run really lands on, not the one that was selected
    // when the button was pressed (the same rule Z-163 gave the frame)
    const runMoveRefused = routeRefusesCameraMove(runModel?.route ?? null, runModel?.engine_family ?? null);
    // the rack's refusals follow the checkpoint this run lands on too (Z-275): the deck's own `rackForRun` is
    // decided from the *selected* checkpoint, and an animate run switches the model out from under it (Z-169)
    const runGuidesRefused = routeRefusesGuides(runModel?.route ?? null, runModel?.engine_family ?? null);
    const runImagesRefused = routeRefusesImages(runModel?.route ?? null, runModel?.engine_family ?? null);
    const runQualityRefused = routeRefusesQuality(runModel?.route ?? null);
    // Z-646: refused before the item exists when the gateway would refuse it; an animate run sends the still as its
    // first frame, so H3 refuses a continuation here unless the route takes no images at all
    const runContinue = useContinuationStore.getState();
    if (continuationRefusal(runContinue, runModel?.engine_family ?? null, !runImagesRefused)) return false;
    // M458 Z-644 mirror (msg-475): the denoise this run sends (the drawer's; one the core refuses gets the job refused, Z-665)
    const runDenoise = denoisingStrength;
    if (denoiseRefusal(runDenoise, runModel?.engine_family ?? null, !runImagesRefused)) return false;
    const runRack = rack
      ? {
          ...rack,
          guideFrames: runGuidesRefused ? null : rack.guideFrames,
          guideMode: runGuidesRefused ? ("" as const) : rack.guideMode,
          imageEndUrl: runImagesRefused ? null : rack.imageEndUrl,
        }
      : rack;
    const runResolution = runShape ? `${runShape.width}x${runShape.height}` : null;
    const runBaseAspect = runShape?.aspect ?? conditioning.aspectRatio;
    const runBaseTarget = runShape
      ? { width: runShape.width, height: runShape.height }
      : resolutionForAspect(conditioning.aspectRatio);
    const runOutpaintPreview = computeOutpaintPreview({
      family: runModel?.engine_family ?? null,
      guideMode: runRack?.guideFrames ? runRack.guideMode : "",
      sourceSize: guideSourceSize,
      selectedWidth: runBaseTarget.width,
      selectedHeight: runBaseTarget.height,
      enabled: outpaintEnabled,
      fitAspect: outpaintFitAspect,
      margins: outpaintMargins,
    });
    const frames = (runH3 ? rackFrameCount : null) ?? (runClip ? clipChoice(runClip, clipSeconds, runModel?.engine_family ?? null).frames : undefined);
    const runSeed = seedLocked && seed !== null && seed >= 0 ? seed : randomSeed();
    if (!seedLocked) {
      setSeed(runSeed);
    }
    const videoOptions = {
      ...promptPlusOptions,
    };
    const item: StudioItem = {
      id: newStudioItemId(),
      type: "video",
      url: "",
      thumbnailUrl: conditioning.url,
      prompt: text,
      negativePrompt: styledNegative,
      seed: runSeed,
      aspectRatio: runOutpaintPreview?.applied
        ? `${runOutpaintPreview.outputWidth}:${runOutpaintPreview.outputHeight}`
        : runBaseAspect,
      ...(runOutpaintPreview?.applied
        ? { width: runOutpaintPreview.outputWidth, height: runOutpaintPreview.outputHeight }
        : runShape
          ? { width: runShape.width, height: runShape.height }
          : {}),
      cameraMotion: runMoveRefused ? "static" : cameraMotion,
      parentId: conditioning.itemId,
      status: "generating",
      step: 0,
      totalSteps: runSteps,
      ...(modelId ? { modelId } : {}),
      ...(frames ? { frames } : {}),
      ...videoOptions,
    };
    addItem(item);
    setConditioning(null);
    dispatchItem(item.id, {
      prompt: text,
      negativePrompt: styledNegative,
      cameraMotion: runMoveRefused ? "static" : cameraMotion,
      loras: loraPayload(loraStack),
      preset: modeForRequest,
      ...(runResolution ? { resolution: runResolution } : { aspectRatio: runBaseAspect }),
      seed: item.seed,
      // Z-665 (msg-512): the drawer's values travel on every route; a value the core refuses gets the job refused by the gateway
      cfg: cfgForRequest(cfgScale, null),
      denoisingStrength: denoisingStrength,
      ...videoOptions,
      // a picture dropped in the rack's first-frame slot is image_start; the stage's still is the fallback - and
      // Z-411: neither is stripped for a named family; a route that would refuse it gets the job refused, and the note says so
      ...(runImagesRefused ? {} : { imageStartUrl: rackStart ?? conditioning.url }),
      ...(modelId ? { modelId } : {}),
      ...(frames ? { frames } : {}),
      ...(runRack
        ? {
            imageEndUrl: runRack.imageEndUrl,
            guideFrames: runRack.guideFrames,
            guideMode: runRack.guideMode,
            guideRaw: isRawGuideFamily(runModel?.engine_family),
            ...(runRack.guideFrames && takesOutpaint(runModel?.engine_family ?? null)
              ? { outpaintEnabled, outpaintFitAspect, outpaintMargins }
              : {}),
          }
        : {}),
      ...referenceFields(runModel?.engine_family ?? null, rackRefs, rackRefSize, runImagesRefused),
      continuation: continuationFields(runContinue),
      ...(runQualityRefused ? {} : { quality: qualityState }),
    });
    return true;
  };

  const runPrimary = () => {
    // while a render runs the primary button is Stop, and Enter is not a second job
    if (runningItem) return;
    const started = animating ? handleAnimate() : handleGenerate();
    // a drawer or a sheet gets out of the way of the render it started
    const shell = useShellStore.getState();
    if (started && !canDock("inspector", shell.width)) shell.close("inspector");
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter fires, Shift+Enter breaks the line (plain Ctrl/Meta+Enter fires too).
    if (e.nativeEvent.isComposing) return;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      runPrimary();
    }
  };

  const familyName = selectedModel ? familyLabelOf(selectedModel) : null;
  const badges = precisionBadges(models, selectedModel);

  // Z-682 (Argon msg-611): a held control video the gateway would refuse on its count (5 + 17n pictures, at most 64) is
  // named before submit; while one is held, the Length row offers only the counts the rule takes.
  const controlVideoOn = h3ControlVideoActive(family, rackMode, rackGuide.length > 0);
  const controlProblem = controlVideoOn && !animating && !imageMode
    ? h3ControlCountProblem(rackGuide.filter((f) => typeof f === "string" && f.length > 0).length, clip ? clipOptions(clip, family) : null)
    : null;
  const sendDisabled = animating ? !canAnimate : !prompt.trim() || !runnable || controlProblem !== null;
  // Z-844 (NW-4/S-5): an empty prompt is refused where the owner can read WHY, not only by a
  // button that will not fire - the tooltip says it and the hint line above the button says it
  const emptyPrompt = !animating && prompt.trim() === "";
  const sendTitle = animating
    ? "Animate this still into a video (Enter)"
    : !runnable
      ? "This checkpoint has no runnable pipeline yet"
      : emptyPrompt
        ? "Type a prompt first - an empty prompt starts nothing"
        : (controlProblem ?? (imageMode ? "Generate image (Enter)" : "Generate (Enter)"));
  const sendLabel = animating ? "Animate to Video" : imageMode ? "Generate image" : "Generate";

  // What will run (or why nothing can), above the button.
  const hint = !runnable
    ? "No pipeline for this checkpoint yet"
    : emptyPrompt
      ? "Type a prompt first"
    : controlProblem !== null
      ? controlProblem
    : !stageEmpty
      ? `${items.length} in this project`
      : null;

  // The shape the format section reads out: the still's exact size, or - on video - the exact frame the run
  // will ask for. On H3 that is the derived shape, not the aspect preset: the two are different frames for
  // 16:9 (1280x720 against 832x480), and reading out the preset while sending the shape was the readout's own
  // half of the Z-163 conflict.
  const shapeReadout = shape
    ? `${imageAspect === AUTO_ASPECT ? "Auto " : ""}${shape.aspectLabel} · ${formatShape(shape.width, shape.height)}`
    : h3Shape
      ? `${h3Shape.width} × ${h3Shape.height} · 16 px snap`
      : videoPreset
        ? `${videoPreset.width} × ${videoPreset.height}`
        : null;

  // The rack's H3 length is the same choice the Length chips make, so it wins here too and both rows read the
  // count the run will really ask for.
  const snappedFrames =
    h3Run && rackFrameCount !== null
      ? rackFrameCount
      : clip
        ? clipChoice(clip, clipSeconds, family).frames
        : null;

  return (
    <>
    <aside
      className="deck"
      data-state={state}
      data-dockable={dockable}
      data-sheet={phone}
      aria-label="Inspector"
      inert={state === "hidden"}
    >
      <div className="deck-inner" data-mode={imageMode ? "image" : "video"}>
        <div className="deck-head">
          <SlidersHorizontal className="size-4 text-[var(--text-3)]" aria-hidden="true" />
          <span className="deck-title">Inspector</span>
          <span className="spacer" />
          <button
            type="button"
            className="icon-btn sm"
            onClick={() => setStudioSettingsOpen(true)}
            title="Generation settings: prompt, model, LoRA stack, sampler"
            aria-label="Open generation settings"
          >
            <Settings2 className="size-4" />
          </button>
          <button
            type="button"
            className="icon-btn sm"
            onClick={() => closePanel("inspector")}
            title="Collapse the inspector"
            aria-label="Collapse the inspector"
          >
            <PanelRightClose className="size-4" />
          </button>
        </div>

        <div className="deck-body">
          {/* Conditioning slot — the still the next Animate run starts from */}
          {conditioning && (
            <div className="target">
              <div className="target-icon">
                <img src={conditioning.url} alt="Conditioning still" draggable={false} />
              </div>
              <div className="target-text">
                <span className="what">{conditioning.prompt || "Imported still"}</span>
                <span className="sub">
                  {mode === "image"
                    ? "Reference photo - the next run is conditioned on this image"
                    : "Conditioning still - the next run starts from this frame"}
                </span>
              </div>
              <span className="spacer" />
              <button
                type="button"
                onClick={() => {
                  lastClearedRef.current = conditioning.itemId;
                  setConditioning(null);
                }}
                title={mode === "image" ? "Clear the reference photo" : "Clear the conditioning still"}
                aria-label={mode === "image" ? "Clear reference photo" : "Clear conditioning still"}
                className="icon-btn sm shrink-0"
              >
                <X className="size-4" />
              </button>
            </div>
          )}

          {/* Prompt and negative prompt */}
          <section className="deck-sec" aria-label="Prompt">
            <div className="deck-label">
              <label htmlFor="deck-prompt">Prompt</label>
              <span className="spacer" />
              {/* Prompt+ — rewrite the prompt before rendering */}
              {promptPlusState !== "none" && (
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
                  className={cn("tool sm", promptPlus && promptPlusState === "ready" && "on")}
                >
                  <Sparkles className="size-3.5" />
                  Prompt+
                </button>
              )}
              {/* Prompt+'s reasoning allowance: the family's own, none, or a brief pass (handoff Section 5) */}
              {promptPlusState !== "none" && (
                <select
                  aria-label="Prompt+ thinking"
                  value={promptPlusThinking}
                  disabled={promptPlusState !== "ready"}
                  title="Prompt+ thinking: the family's default, no reasoning pass, or a brief one (64 tokens)"
                  onChange={(e) => setPromptPlusThinking(e.target.value as PromptPlusThinking)}
                  className="cursor-pointer rounded-md border border-[var(--line)] bg-secondary px-2 py-1 text-[11px] text-[var(--text-1)]"
                >
                  <option value="default">Default thinking</option>
                  <option value="none">No thinking</option>
                  <option value="brief">Brief thinking</option>
                </select>
              )}
              {/* Advanced prompt options: type, text-only enhance, vision enhance, history & save */}
              <button
                type="button"
                aria-pressed={showAdvancedPrompt}
                title="Advanced prompt options: text-only enhance, vision enhance, prompt history & library"
                onClick={() => setShowAdvancedPrompt((v) => !v)}
                className={cn("tool sm", showAdvancedPrompt && "on")}
              >
                <SlidersHorizontal className="size-3.5" />
                Advanced
              </button>
            </div>
            <textarea
              id="deck-prompt"
              ref={setPromptRef}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                imageMode ? "Describe the image you want to see..." : "Describe what you want to see..."
              }
              rows={4}
              aria-label="Prompt"
              className="field prompt-field"
            />
            {/* The rewrite, docked under the field it belongs to (Z-159): editable, acceptable, copyable,
                saveable, dismissable. Accepting is the only thing that touches the prompt field. */}
            {enhanceDraft && (
              <EnhancedPromptCard
                draft={enhanceDraft}
                prompt={prompt}
                busy={isEnhancingPrompt}
                onChange={(text) => setEnhanceDraft((d) => (d ? { ...d, text } : d))}
                onAccept={handleAcceptDraft}
                onSave={handleSaveDraft}
                onDismiss={() => {
                  setEnhanceDraft(null);
                  setEnhanceSavedNote(null);
                }}
                onRerun={() => void handleEnhance(enhanceMode)}
                savedNote={enhanceSavedNote}
              />
            )}
            {/* A failed rewrite says so here rather than inside the Advanced drawer: the drawer can be
                closed, and a silent failure is what a greyed-out button looks like from the outside
                (Z-161). */}
            {enhanceError && (
              <p className="deck-note" role="alert" style={{ color: "var(--danger, #ef4444)" }}>
                {enhanceError}
              </p>
            )}
            {enhanceUnchanged && (
              <p className="deck-note" role="status">
                Prompt+ left the prompt unchanged; the words as typed are what will be used.
              </p>
            )}
            {/* Advanced Prompt Drawer / Panel */}
            {showAdvancedPrompt && (
              <div className="deck-rewrite" style={{ padding: "10px", gap: "8px" }}>
                <div className="deck-label">
                  <span style={{ fontWeight: 600 }}>Prompt Tools</span>
                  <span className="spacer" />
                  <button
                    type="button"
                    className="tool sm"
                    title="Focus prompt box to type"
                    onClick={() => promptRef.current?.focus()}
                  >
                    Type prompt
                  </button>
                </div>

                <div className="deck-row" style={{ flexWrap: "wrap", gap: "6px" }}>
                  <button
                    type="button"
                    className="tool sm"
                    disabled={!canEnhance({ busy: isEnhancingPrompt, hasPrompt: !!prompt.trim(), mode: "text", hasImage: hasControlImage })}
                    title="Generate an enhanced description from your prompt text"
                    onClick={() => handleEnhance("text")}
                  >
                    {isEnhancingPrompt && enhanceMode === "text" ? (
                      <Loader2 className="size-3.5 animate-spin" />
                    ) : (
                      <Wand2 className="size-3.5" />
                    )}
                    {enhanceActionLabel({ busy: isEnhancingPrompt && enhanceMode === "text", mode: "text", stale: enhanceStale })}
                  </button>

                  <button
                    type="button"
                    className="tool sm"
                    disabled={!canEnhance({ busy: isEnhancingPrompt, hasPrompt: !!prompt.trim(), mode: "text_image", hasImage: hasControlImage })}
                    title={
                      hasControlImage
                        ? "Generate an enhanced prompt describing the control/start image and text"
                        : "Requires a control/start image or photo on stage"
                    }
                    onClick={() => handleEnhance("text_image")}
                  >
                    {isEnhancingPrompt && enhanceMode === "text_image" ? (
                      <Loader2 className="size-3.5 animate-spin" />
                    ) : (
                      <ImageIcon className="size-3.5" />
                    )}
                    {enhanceActionLabel({ busy: isEnhancingPrompt && enhanceMode === "text_image", mode: "text_image", stale: enhanceStale })}
                  </button>

                  <button
                    type="button"
                    className="tool sm"
                    disabled={!prompt.trim()}
                    title="Save the current prompt in the prompt library"
                    onClick={handleSaveCurrentPrompt}
                  >
                    <Bookmark className="size-3.5" />
                    Save prompt
                  </button>
                </div>

                {/* Z-387: a rewrite in flight says how long it has been open. A spinner alone was the whole
                    defect - two minutes of a dead button is indistinguishable from a hang. */}
                {isEnhancingPrompt && (
                  <p className="deck-note" role="status" data-enhance-wait>
                    {enhanceWaitText(enhanceElapsedMs, enhanceFirstAttempt)}
                  </p>
                )}
                {!isEnhancingPrompt && firstUseWarning(enhanceFirstAttempt) !== null && (
                  <p className="deck-note" data-enhance-first-use>
                    {firstUseWarning(enhanceFirstAttempt)}
                  </p>
                )}

                {savePromptStatus && (
                  <p className="deck-note" style={{ color: "var(--accent, #10b981)" }}>
                    {savePromptStatus}
                  </p>
                )}

                {/* Last prompt used section */}
                {lastUsedPrompt && (
                  <div style={{ marginTop: "4px", borderTop: "1px solid var(--border-2)", paddingTop: "6px" }}>
                    <div className="deck-label">
                      <span style={{ fontSize: "11px", color: "var(--text-3)" }}>Last prompt used</span>
                      <span className="spacer" />
                      <button
                        type="button"
                        className="tool sm"
                        title="Reuse last prompt"
                        onClick={() => setPrompt(lastUsedPrompt)}
                      >
                        <RotateCcw className="size-3" />
                        Reuse
                      </button>
                      <button
                        type="button"
                        className="tool sm"
                        title="Save last prompt to library"
                        onClick={handleSaveLastPrompt}
                      >
                        <Bookmark className="size-3" />
                        Save
                      </button>
                    </div>
                    <p className="deck-rewrite-text" title={lastUsedPrompt}>
                      {lastUsedPrompt}
                    </p>
                  </div>
                )}

                {/* Saved Prompts Library quick access */}
                {savedPrompts.length > 0 && (
                  <div style={{ marginTop: "4px", borderTop: "1px solid var(--border-2)", paddingTop: "6px" }}>
                    <div className="deck-label">
                      <span style={{ fontSize: "11px", color: "var(--text-3)" }}>Saved prompts ({savedPrompts.length})</span>
                    </div>
                    <div style={{ maxHeight: "120px", overflowY: "auto", display: "flex", flexDirection: "column", gap: "4px" }}>
                      {savedPrompts.map((p) => (
                        <div
                          key={p.id}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            fontSize: "11.5px",
                            padding: "4px 8px",
                            borderRadius: "6px",
                            background: "var(--surface-2)",
                            gap: "8px",
                          }}
                        >
                          <button
                            type="button"
                            style={{
                              textAlign: "left",
                              overflow: "hidden",
                              textOverflow: "ellipsis",
                              whiteSpace: "nowrap",
                              flex: 1,
                              background: "none",
                              border: "none",
                              cursor: "pointer",
                              color: "inherit",
                              padding: 0,
                            }}
                            title={p.prompt}
                            onClick={() => setPrompt(p.prompt)}
                          >
                            <span style={{ fontWeight: 500 }}>{p.title}</span>
                            <span style={{ opacity: 0.65, marginLeft: "6px" }}>{p.prompt}</span>
                          </button>
                          <button
                            type="button"
                            className="icon-btn xs"
                            title="Delete"
                            style={{ width: "20px", height: "20px", padding: 0 }}
                            onClick={() => deletePrompt(p.id)}
                          >
                            <X className="size-3" />
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
            {/* Prompt+ armed: say what it will do and what it costs, before the run rather than after.
                The cost is the last rewrite this stage measured, when there is one: a fixed range went
                stale the moment the decode path changed (Z-155), and the engine times it anyway. */}
            {promptPlus && promptPlusState === "ready" && !rewrittenPrompt && (
              <p className="deck-note" role="status">
                Prompt+ will rewrite this before drawing. The rewrite is a language-model step of its own
                {lastRewriteSeconds !== null ? ` (the last one here took ${formatSeconds(lastRewriteSeconds)})` : ""}
                , and the shot shows what it wrote.
              </p>
            )}
            {/* What Prompt+ wrote for the shot on the stage: the one thing the prompt field cannot show,
                because the field keeps the words the user typed */}
            {rewrittenPrompt && (
              <div className="deck-rewrite">
                <div className="deck-label">
                  <span>Prompt+ wrote</span>
                  <span className="spacer" />
                  <button
                    type="button"
                    className="tool sm"
                    title="Put this text in the prompt field, to edit it and render from it"
                    onClick={() => {
                      // Z-647: "Use as prompt" is an accept door too; clear the toggle in the same action.
                      setPrompt(rewrittenPrompt);
                      setPromptPlus(false);
                    }}
                  >
                    Use as prompt
                  </button>
                </div>
                <p className="deck-rewrite-text" title={rewrittenPrompt}>
                  {rewrittenPrompt}
                </p>
                {rewrittenSeconds !== null && (
                  <p className="deck-note" title="How long the rewrite took, as the engine timed it">
                    Rewritten in {formatSeconds(rewrittenSeconds)}.
                  </p>
                )}
              </div>
            )}
            <div className="deck-label">
              <label htmlFor="deck-negative">Negative prompt</label>
            </div>
            <textarea
              id="deck-negative"
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              placeholder="Styles and artifacts to avoid..."
              rows={2}
              aria-label="Negative prompt"
              className="field"
            />
            {negativeNotUsed(selectedModel?.route ?? null, family) && (
              <p className="deck-note" data-negative-not-used>
                {NEGATIVE_NOT_USED_NOTE}
              </p>
            )}
            <div className="deck-row">
              <AddPhotoButton variant="composer" />
              <span className="deck-hint">Add a photo to animate or repaint (or drop one on the stage)</span>
            </div>
          </section>

          {/* Style matrix (Z-032): the curated aesthetic chips */}
          <StyleMatrix />

          {/* LoRA stack (Z-031): up to three adapters, each with its own weight */}
          <LoraDrawer />

          {/* Model card, the checkpoint list behind it, and the precision badges */}
          <section className="deck-sec" aria-label="Model">
            <div className="deck-label">
              <span>Model</span>
            </div>
            <button
              type="button"
              aria-expanded={modelListOpen}
              onClick={() => setModelListOpen((v) => !v)}
              title={selectedModel ? selectedModel.model_id : "Select a checkpoint"}
              className={cn("model-card", modelListOpen && "on")}
            >
              <span
                aria-hidden="true"
                className={cn(
                  "size-1.5 shrink-0 rounded-full",
                  selectedModel ? "bg-telemetry-emerald" : "bg-[var(--text-3)]"
                )}
              />
              <span className="model-text">
                <span className="model-family">{familyName ?? "Select a checkpoint"}</span>
                {selectedModel && <span className="model-id">{selectedModel.model_id}</span>}
              </span>
              <ChevronDown
                className={cn(
                  "size-3.5 shrink-0 text-[var(--text-3)] transition-transform duration-200",
                  modelListOpen && "rotate-180"
                )}
              />
            </button>
            {modelListOpen && (
              <div className="model-panel">
                <ModelSelector fetchOnMount={false} />
              </div>
            )}
            <div className="deck-label sub">
              <span>Precision</span>
            </div>
            <div className="chips" role="group" aria-label="Precision">
              {badges.badges.map((badge) => (
                <button
                  key={badge.precision}
                  type="button"
                  aria-pressed={badge.state === "active"}
                  disabled={badge.state === "absent"}
                  data-state={badge.state}
                  data-precision={badge.precision}
                  title={
                    badge.state === "active"
                      ? `${badge.model?.model_id ?? "This checkpoint"} runs in ${badge.precision}`
                      : badge.model
                        ? `Switch to ${badge.model.model_id} (${badge.precision})`
                        : `No ${badge.precision} checkpoint of ${familyName ?? "this model"} is installed`
                  }
                  onClick={() => {
                    if (badge.state === "available" && badge.model) selectModel(badge.model.model_id);
                  }}
                  className={cn("tool prec", badge.state === "active" && "on")}
                >
                  {/* the colour rides on the label, not the pill: `.tool.on` sets its own text colour */}
                  <span className={cn(badge.state === "active" && PRECISION_TEXT_TONE[badge.precision])}>
                    {badge.precision}
                  </span>
                </button>
              ))}
              {badges.other && (
                <span className="tool prec on" title={`${selectedModel?.model_id ?? "This checkpoint"} runs in ${badges.other}`}>
                  {badges.other}
                </span>
              )}
            </div>

            {/* Fast & Quality (Z-187/D4): the gateway expands the mode before it routes, so this row sends a name
                and never a recipe. Shown only where the family publishes `fast` - a one-choice row would be a
                control that cannot do anything. */}
            {fastAvailable && (
              <>
                <div className="deck-label sub">
                  <span>Mode</span>
                </div>
                <div className="chips" role="radiogroup" aria-label="Studio mode">
                  <button
                    type="button"
                    role="radio"
                    aria-checked={modeForRequest !== "fast"}
                    aria-label="Quality mode"
                    data-studio-mode="quality"
                    title={`${familyName ?? "This family"}'s base recipe: its own step count and no recipe adapters`}
                    onClick={() => setStudioPreset(null)}
                    className={cn("tool sm", modeForRequest !== "fast" && "on")}
                  >
                    Quality
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={modeForRequest === "fast"}
                    aria-label="Fast mode"
                    data-studio-mode="fast"
                    title={`${familyName ?? "This family"}'s fast recipe, applied wherever you have not set a value of your own`}
                    onClick={() => setStudioPreset("fast")}
                    className={cn("tool sm", modeForRequest === "fast" && "on")}
                  >
                    Fast
                  </button>
                </div>
                <p className="deck-note" role="note" data-studio-mode-note={modeForRequest ?? "quality"}>
                  {modeForRequest === "fast"
                    ? `Fast applies ${familyName ?? "this family"}'s own fast recipe wherever you have not set a value of your own; anything you set yourself still wins, and the receipt names what it applied.`
                    : `Quality is ${familyName ?? "this family"}'s base recipe: its own step count and no recipe adapters.`}
                </p>
              </>
            )}
          </section>

          {/* Saved setups (Z-166): name what is set up here, and put it back in one click */}
          <PresetManager current={presetConfig} onApply={onApplyPreset} />

          {/* Format: aspect ratio, and for stills the quality tier and RGBA */}
          <section className="deck-sec" aria-label="Format">
            <div className="deck-label">
              <span>Format</span>
              <span className="spacer" />
              {shapeReadout && <span className="deck-meta">{shapeReadout}</span>}
              {outpaintPreview?.applied && (
                <span className="deck-meta" data-format-outpaint-readout>
                  {" · "}outpaint {outpaintPreview.outputWidth} × {outpaintPreview.outputHeight}
                </span>
              )}
            </div>
            {imageMode ? (
              <>
                <div role="radiogroup" aria-label="Aspect ratio" className="chips">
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
                <div className="deck-label sub">
                  <span>Resolution</span>
                </div>
                <div role="radiogroup" aria-label="Resolution" className="chips">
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
                  {/* RGBA — keep the generated alpha channel (PNG with transparency) */}
                  {rgbaState !== "none" && (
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
                </div>
              </>
            ) : h3Run ? (
              /* H3's frame, and the only control that sets it (Z-163). The three shapes are the ones the
                 family renders (both sides on the 16 px snap); 1:1, 4:3 and 2.39:1 are not offered because H3
                 has no preset for them and the request sends the shape, so an aspect chip could only have been
                 a claim the run would not keep. Same store as the run: one choice, one row. */
              <div role="radiogroup" aria-label="Frame shape" className="chips">
                {H3_SIZE_PRESETS.map((preset) => {
                  const active = preset.id === h3Shape?.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      data-shape={preset.id}
                      title={`${preset.title} (${preset.aspect}, both sides a multiple of 16)`}
                      onClick={() => {
                        setRackShape(preset.id);
                        // the composer's aspect follows the shape, so the shot's own label matches its pixels
                        setAspect(preset.aspect);
                      }}
                      className={cn("tool", active && "on")}
                    >
                      {preset.label}
                      <span className="chip-sub">{preset.aspect}</span>
                    </button>
                  );
                })}
              </div>
            ) : (
              /* 1-click aspect chips: optimal gfx1100 token shapes (video) */
              <div role="radiogroup" aria-label="Aspect ratio" className="chips">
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
          </section>

          {/* Guidance, Denoising, Seed & Attention */}
          <section className="deck-sec" aria-label="Guidance and sampling">
            <div className="deck-label">
              <span>Guidance &amp; Noise</span>
              <span className="spacer" />
              <span className="deck-meta">CFG {cfgShown.text} · Denoise {denoiseInEffect.toFixed(2)}</span>
            </div>
            <div className="space-y-2">
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] text-[var(--text-2)]">
                  <span>Guidance Scale (CFG)</span>
                  {/* "auto" is a state, not a number: the family's own guidance (Wan 3.5, Sulphur 4.0, 1.0
                      elsewhere). Clicking the readout gives the choice back once a scale has been picked. */}
                  {cfgShown.auto ? (
                    <span className="font-mono text-[var(--text-1)]" title="the checkpoint family's own guidance">
                      {cfgShown.text}
                    </span>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setCfgScale(null)}
                      title="Use the checkpoint family's own guidance"
                      className="cursor-pointer font-mono text-[var(--text-1)] underline decoration-dotted underline-offset-2 hover:text-[var(--text-0)]"
                    >
                      {cfgShown.text}
                    </button>
                  )}
                </div>
                <input
                  type="range"
                  min={0.0}
                  max={12.0}
                  step={0.5}
                  value={cfgInEffect}
                  onChange={(e) => setCfgScale(Number(e.target.value))}
                  aria-label="Guidance scale (CFG)"
                  className="h-1 w-full cursor-pointer rounded-full bg-secondary accent-primary"
                />
              </div>

              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] text-[var(--text-2)]">
                  <span>Denoising Strength</span>
                  <span className="font-mono text-[var(--text-1)]">{denoiseInEffect.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={1.0}
                  step={0.05}
                  value={denoiseInEffect}
                  onChange={(e) => setDenoisingStrength(Number(e.target.value))}
                  aria-label="Denoising strength"
                  className="h-1 w-full cursor-pointer rounded-full bg-secondary accent-primary"
                />
              </div>
            </div>

            {samplerOffered && (
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] text-[var(--text-2)]">
                  <span>Sampler</span>
                  <span className="font-mono text-[var(--text-1)]" data-sampler-route="legacy">
                    {samplerChoices.find((c) => c.value === samplerShown)?.label ?? "the family's own"}
                  </span>
                </div>
                <select
                  value={samplerShown}
                  onChange={(e) => setSampler(e.target.value === "" ? null : e.target.value)}
                  aria-label="Sampler"
                  className="w-full cursor-pointer rounded-md border border-[var(--line)] bg-secondary px-2 py-1 text-[11px] text-[var(--text-1)]"
                >
                  {/* "no choice" is the family's own sampler: the word the gateway applies when the key is absent */}
                  <option value="">the family&rsquo;s own</option>
                  {samplerChoices.map((choice) => (
                    <option key={choice.value} value={choice.value}>
                      {choice.label}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {samplingNote !== null && (
              <p className="deck-note" role="note" data-sampling-worker-route>
                {samplingNote}
              </p>
            )}

            {denoiseNotice !== null && (
              <p className="deck-note" role="alert">
                {denoiseNotice}
              </p>
            )}

            {recipeShown.text !== null && (
              <p className="deck-note" role="note">
                No choice runs this family&rsquo;s own sampler: {recipeShown.text}.
              </p>
            )}

            <div className="deck-label sub mt-2">
              <span>Seed</span>
              <span className="spacer" />
              <span className="deck-meta">{seedLocked ? "Locked" : "Randomize"}</span>
            </div>
            {seedClampNote !== null && (
              <p className="deck-note" role="status">{seedClampNote}</p>
            )}
            <div className="flex items-center gap-1.5">
              <input
                type="number"
                min={0}
                max={SEED_MAX}
                placeholder="Random seed"
                value={seed ?? ""}
                onChange={(e) => {
                  // Z-844 (NW-5): a seed outside 0..2^31-1 is clamped to the range it runs in, and the
                  // row SAYS so - the field used to rewrite -5 as 0 in silence
                  const parsed = parseSeedInput(e.target.value);
                  setSeed(parsed.value);
                  setSeedClampNote(seedClampSentence(parsed.clampedFrom));
                }}
                className="field flex-1 font-mono text-xs"
                aria-label="Seed"
              />
              <button
                type="button"
                className="tool sm"
                title="Roll random seed"
                onClick={() => setSeed(randomSeed())}
              >
                <Dice5 className="size-3.5" />
              </button>
              <button
                type="button"
                className={cn("tool sm", seedLocked && "on")}
                title={seedLocked ? "Seed locked: will reuse across generations" : "Seed unlocked: randomizes each run"}
                onClick={() => setSeedLocked(!seedLocked)}
              >
                {seedLocked ? <Lock className="size-3.5 text-amber-500" /> : <Unlock className="size-3.5" />}
              </button>
            </div>

            <div className="deck-label sub mt-2">
              <span>Attention Mode</span>
            </div>
            <div className="chips" role="radiogroup" aria-label="Attention backend">
              {attentionModes().map((modeOpt) => {
                // The family and the platform travel into the label: an LTX checkpoint's Auto must never read
                // Veda (Z-389), and the chip is where the owner reads the selection.
                const label = attentionChipLabel(modeOpt.id, family, attentionPlatform);
                return (
                  <button
                    key={modeOpt.id}
                    type="button"
                    role="radio"
                    aria-checked={chosenAttentionId === modeOpt.id}
                    aria-label={label}
                    title={`${label} - ${attentionHint(modeOpt.id)}`}
                    onClick={() => void setAttention(modeOpt.id)}
                    className={cn("tool sm", chosenAttentionId === modeOpt.id && "on")}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
            {attentionRefusal !== null && (
              <p className="deck-note" role="note" data-deck-attention-refused={chosenAttentionId}>
                {attentionRefusal}
              </p>
            )}
          </section>

          {/* Z-383 Advanced Quality Controls (Studio Parity Gap 4 of 5): route-gated honesty */}
          {!qualityRefused && (
            <section className="deck-sec" aria-label="Quality controls">
              <div className="deck-label">
                <span>Advanced Quality</span>
                <span className="spacer" />
                <span className="deck-meta">Controls no core route takes</span>
              </div>
              <div className="space-y-2">
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] text-[var(--text-2)]">
                    <span>Perturbation</span>
                    <span className="font-mono text-[var(--text-1)]">{(qualityState.perturbation ?? 0).toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.0}
                    max={1.0}
                    step={0.05}
                    value={qualityState.perturbation ?? 0}
                    onChange={(e) => updateQuality("perturbation", Number(e.target.value))}
                    aria-label="Perturbation"
                    className="h-1 w-full cursor-pointer rounded-full bg-secondary accent-primary"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] text-[var(--text-2)]">
                    <span>Uncertainty Threshold</span>
                    <span className="font-mono text-[var(--text-1)]">{(qualityState.uncertainty_threshold ?? 0).toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.0}
                    max={1.0}
                    step={0.05}
                    value={qualityState.uncertainty_threshold ?? 0}
                    onChange={(e) => updateQuality("uncertainty_threshold", Number(e.target.value))}
                    aria-label="Uncertainty threshold"
                    className="h-1 w-full cursor-pointer rounded-full bg-secondary accent-primary"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] text-[var(--text-2)]">
                    <span>Extra Frames</span>
                    <span className="font-mono text-[var(--text-1)]">{qualityState.extra_frames ?? 0}f</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={16}
                    step={1}
                    value={qualityState.extra_frames ?? 0}
                    onChange={(e) => updateQuality("extra_frames", parseInt(e.target.value, 10) || 0)}
                    aria-label="Extra frames"
                    className="h-1 w-full cursor-pointer rounded-full bg-secondary accent-primary"
                  />
                </div>

                <div className="deck-label sub mt-2">
                  <span>Guiding &amp; Refinement</span>
                </div>
                <div className="flex items-center gap-1.5 pt-1">
                  <button
                    type="button"
                    aria-pressed={Boolean(qualityState.cfg_star)}
                    onClick={() => updateQuality("cfg_star", !qualityState.cfg_star)}
                    className={cn("tool sm", qualityState.cfg_star && "on")}
                    title="CFG-star quality guidance"
                  >
                    CFG*
                  </button>
                  <button
                    type="button"
                    aria-pressed={Boolean(qualityState.apg)}
                    onClick={() => updateQuality("apg", !qualityState.apg)}
                    className={cn("tool sm", qualityState.apg && "on")}
                    title="APG (Adaptive Projected Guidance)"
                  >
                    APG
                  </button>
                  <button
                    type="button"
                    aria-pressed={Boolean(qualityState.self_refiner)}
                    onClick={() => updateQuality("self_refiner", !qualityState.self_refiner)}
                    className={cn("tool sm", qualityState.self_refiner && "on")}
                    title="Self-Refiner post-pass"
                  >
                    Self-Refiner
                  </button>
                </div>

                <div className="deck-label sub mt-2">
                  <span>Step Range</span>
                  <span className="spacer" />
                  <span className="deck-meta">
                    {qualityState.step_range ? `${qualityState.step_range[0]} – ${qualityState.step_range[1]}` : "Full schedule"}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <input
                    type="number"
                    min={0}
                    max={100}
                    placeholder="Start"
                    value={qualityState.step_range ? qualityState.step_range[0] : ""}
                    onChange={(e) => {
                      const val = e.target.value === "" ? null : Math.max(0, parseInt(e.target.value, 10) || 0);
                      if (val === null) {
                        updateQuality("step_range", null);
                      } else {
                        const end = qualityState.step_range ? qualityState.step_range[1] : Math.max(val, 20);
                        updateQuality("step_range", [val, Math.max(val, end)]);
                      }
                    }}
                    className="field flex-1 font-mono text-xs"
                    aria-label="Step range start"
                  />
                  <span className="text-xs text-[var(--text-3)]">&ndash;</span>
                  <input
                    type="number"
                    min={0}
                    max={100}
                    placeholder="End"
                    value={qualityState.step_range ? qualityState.step_range[1] : ""}
                    onChange={(e) => {
                      const val = e.target.value === "" ? null : Math.max(0, parseInt(e.target.value, 10) || 0);
                      if (val === null) {
                        updateQuality("step_range", null);
                      } else {
                        const start = qualityState.step_range ? qualityState.step_range[0] : 0;
                        updateQuality("step_range", [Math.min(start, val), val]);
                      }
                    }}
                    className="field flex-1 font-mono text-xs"
                    aria-label="Step range end"
                  />
                  {qualityState.step_range && (
                    <button
                      type="button"
                      className="tool sm"
                      title="Reset step range"
                      onClick={() => updateQuality("step_range", null)}
                    >
                      Reset
                    </button>
                  )}
                </div>
              </div>
            </section>
          )}

          {/* Length — how long the clip runs: seconds the director asks for, frames the engine renders */}
          {!imageMode && clip && snappedFrames !== null && (
            <section className="deck-sec" aria-label="Clip length">
              <div className="deck-label">
                <span>Length</span>
                <span className="spacer" />
                <span className="deck-meta">{describeClip(clip, snappedFrames)}</span>
              </div>
              <div role="radiogroup" aria-label="Clip length" className="chips">
                {clipOptions(clip, family).map((option) => {
                  const active = option.frames === snappedFrames;
                  // Z-682: a held control video takes only the counts the rule takes; the others are named, not offered
                  const capped = h3ControlChipCapped(controlVideoOn, option.frames);
                  return (
                    <button
                      key={option.frames}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      disabled={capped}
                      title={capped
                        ? `${option.preset} s is ${option.frames} frames: a held control video takes ${H3_CONTROL_PICTURE_COUNTS.join(", ")} pictures`
                        : `${option.preset} s - ${describeClip(clip, option.frames)} (${formatSeconds(option.seconds)})`}
                      onClick={() => {
                        setClipSeconds(option.preset);
                        // the rack's H3 chips are the same choice, so they are kept on the count this row picks
                        setRackFrames(option.frames);
                      }}
                      className={cn("tool", "length", active && "on")}
                    >
                      {Number.isInteger(option.preset) ? `${option.preset} s` : formatSeconds(option.seconds)}
                      <span className="length-f">{option.frames}f</span>
                    </button>
                  );
                })}
              </div>
              <p className="deck-note">
                {familyName ?? "This checkpoint"} renders {describeGrid(clip)}; this family is rated{" "}
                {lengthEnvelope.span}. The chip names the length asked for; the clip runs the nearest count this
                grid allows. Longer clips take longer to render.
              </p>
              {controlVideoOn && (
                <p className="deck-note" role="note" data-length-control-rule>
                  {h3ControlLengthNote(clip ? clipOptions(clip, family) : null)}
                </p>
              )}
            </section>
          )}

          {/* Krea 2 Edit, Style Reference & Pose Control */}
          {imageMode && (
            <KreaConditioningPanel
              family={selectedModel?.engine_family ?? null}
              posePvState={kreaPosePvState}
            />
          )}

          {/* Spatial outpainting for image models that support it (Qwen Image 2.1) when a still is attached */}
          {imageMode && takesOutpaint(family) && imageConditioningUrl && (
            <section className="deck-sec" aria-label="Spatial outpainting">
              <SpatialOutpaintPanel sourceSize={imageSourceSize} preview={outpaintPreview} />
            </section>
          )}

          {/* Conditioning rack (Z-051): last frame, control clip, guide mode — what a video run follows */}
          {!imageMode && (
            <ConditioningRack
              family={selectedModel?.engine_family ?? null}
              frames={snappedFrames}
              fps={clip?.fps ?? null}
              clip={clip}
              firstFrameUrl={conditioning?.url ?? null}
              route={selectedModel?.route ?? null}
              selectedWidth={selectedTargetWidth}
              selectedHeight={selectedTargetHeight}
            />
          )}

          {/* Z-646 Continue Video (msg-472): beside the conditioning rack; the run refuses what the gateway would */}
          {!imageMode && (
            <ContinuePanel
              family={selectedModel?.engine_family ?? null}
              hasStartImage={!imagesRefused && Boolean(rackStart || conditioning?.url)}
              route={selectedModel?.route ?? null}
            />
          )}

          {/* Camera motion pills — visible while a still is conditioned */}
          {animating && (
            <section className="deck-sec" aria-label="Camera motion">
              <div className="deck-label">
                <span>Camera motion</span>
                {moveRefused && (
                  <>
                    <span className="spacer" />
                    <span className="deck-meta">not on this route</span>
                  </>
                )}
              </div>
              <div role="radiogroup" aria-label="Camera motion" className="chips">
                {MOTION_PILLS.map((pill) => {
                  const isActive = moveInEffect === pill.id;
                  const Icon = pill.icon;
                  return (
                    <button
                      key={pill.id}
                      type="button"
                      aria-pressed={isActive}
                      disabled={moveRefused}
                      title={
                        moveRefused
                          ? `The core refuses it: ${cameraMoveRefusal(pill.id)}`
                          : `Camera motion: ${pill.label}`
                      }
                      onClick={() => setCameraMotion(pill.id)}
                      className={cn("tool", isActive && "on")}
                    >
                      <Icon className="size-3.5" />
                      {pill.label}
                    </button>
                  );
                })}
              </div>
              {moveRefused && (
                <p className="deck-note" role="note">
                  {selectedModel?.model_id ?? "This checkpoint"} has no engine family on record, so the run cannot tell
                  which moves its route takes: it asks for a still camera.{" "}
                  {cameraMoveRefusal(cameraMotion)}
                </p>
              )}
              {!moveRefused && moveWorkerNote !== null && (
                <p className="deck-note" role="note">
                  {moveWorkerNote}
                </p>
              )}
            </section>
          )}
        </div>

        <div className="deck-foot">
          <BatchStrip className="mb-2 w-full" />
          {hint && <span className="plan-hint">{hint}</span>}
          {batchLines > 1 && !runningItem && (
            <button
              type="button"
              onClick={() => void runBatchList()}
              title={`Run ${batchLines} prompts one after another through the single-job door`}
              className="generate"
            >
              Run {batchLines} shots
            </button>
          )}
          {runningItem ? (
            /* the primary action of a running render: stop it, without unloading the model */
            <button
              type="button"
              onClick={() => void stopGeneration(runningItem.id)}
              title="Stop this render - the engine drops the job and keeps the model resident"
              className="generate stop"
            >
              <Square size={13} strokeWidth={2.6} fill="currentColor" aria-hidden="true" />
              {STOP_LABEL}
            </button>
          ) : (
            <button
              type="button"
              onClick={runPrimary}
              disabled={sendDisabled}
              title={sendTitle}
              className="generate"
            >
              <ArrowUp size={16} strokeWidth={2.4} aria-hidden="true" />
              {sendLabel}
            </button>
          )}
          <span className="deck-keys">
            {runningItem
              ? "Stopping frees the engine for the next shot - the weights stay resident"
              : "Enter generates - Shift+Enter starts a new line"}
          </span>
        </div>
      </div>
    </aside>
    {/* Generation settings drawer (Z-665 follow-on, owner word 23:01; Argon msg-594 cut the dead controls). Duplicates of the
        deck, bound to the same stores: Prompt, Negative prompt, Format (aspect), Model, LoRA weights and removal, CFG, Steps.
        Cut, not mounted: TeaCache ON/OFF and Threshold (gateway.ts sends teacache false on every job), LoRA ON/OFF (the LoRA
        store has no enabled flag), and the two ControlImagePanels, ControlNet Reference and Face Likeness (no job reads them).
        The CFG and Steps sliders show the family's own value when the store holds null, and a moved slider sets an explicit
        value. */}
    <StudioSettingsDrawer
      open={studioSettingsOpen}
      onClose={() => setStudioSettingsOpen(false)}
      prompt={prompt}
      onPromptChange={setPrompt}
      aspectId={ASPECT_RATIOS.find((a) => a.label === aspect)?.id}
      onAspectChange={(a) => setAspect(a.label)}
      loras={loraStack.map((entry) => ({ name: entry.id, weight: entry.weight, enabled: true }))}
      onLoraWeightChange={(i, w) => {
        const entry = loraStack[i];
        if (entry) setStackWeight(entry.id, w);
      }}
      onLoraRemove={(i) => {
        const entry = loraStack[i];
        if (entry) removeStackEntry(entry.id);
      }}
      negativePrompt={negativePrompt}
      onNegativePromptChange={setNegativePrompt}
      cfgScale={cfgScale ?? 0}
      onCfgScaleChange={(v) => setCfgScale(v > 0 ? v : null)}
      steps={steps ?? familyStepCount ?? 4}
      onStepsChange={setSteps}
    />
    </>
  );
}
