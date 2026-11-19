import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type DragEvent as ReactDragEvent,
} from "react";
import {
  AlertTriangle,
  Brush,
  Check,
  Clapperboard,
  ClipboardPaste,
  Copy,
  Download,
  Film,
  ImagePlus,
  Maximize2,
  Minus,
  PenLine,
  Plus,
  RefreshCw,
  Square,
  TextCursorInput,
} from "lucide-react";
import { requestInpaintEditor } from "@/components/inpaint/InpaintEditor";
import { AddPhotoButton } from "./AddPhotoButton";
import { HeroMedia } from "./HeroMedia";
import { LatentHero } from "./LatentHero";
import { UpscaleButton } from "./UpscaleButton";
import {
  dispatchGenerate,
  dispatchUpscale,
  FAST_UPSCALE_EDGE,
  FAST_UPSCALE_SCALE,
  resolutionForAspect,
} from "@/lib/gateway";
import { stopGeneration } from "@/lib/stopJob";
import { reattachShot } from "@/lib/reattachRun";
import { CORE_DISCONNECT_CODE, retryReadiness, type CoreDisconnect } from "@/lib/coreDisconnect";
import { failureFaceOf } from "@/lib/failureFace";
import { counterLabel, type DevelopSample } from "@/lib/develop";
import { barFraction, phaseLine, type JobSample } from "@/lib/longJob";
import { useElapsedClock, useJobProgress, useStallReading } from "@/lib/useLongJob";
import { formatTook } from "@/lib/jobClock";
import { copyText, promptToReuse } from "@/lib/reusePrompt";
import {
  provenanceDetail,
  provenanceLabel,
  provenanceOf,
  receiptRows,
  type ShotProvenance,
} from "@/lib/engineProvenance";
import {
  attentionBadge,
  formatMs,
  phaseShare,
  phaseWall,
  readAttentionNote,
  stepHistoryNote,
  stepReadout,
  wallLabel,
  wallSourceNote,
  withLiveSteps,
} from "@/lib/shotTiming";
import { noticeLabel } from "@/lib/jobFeatures";
import {
  presetAdapterTitle,
  presetLabel,
  presetRows,
  type PresetOutcome,
} from "@/lib/presetOutcome";
import { geometryNote, type CoreGeometry } from "@/lib/geometryOutcome";
import { focusPrompt } from "@/lib/promptFocus";
import { longestEdge, upscaleLabel } from "@/lib/upscaleChoice";
import { sanitizeExportFilename } from "@/lib/routeLimits";
import { useDevelopProgress } from "@/lib/useDevelopProgress";
import { useFit } from "@/lib/useFit";
import { useShellMode } from "@/lib/useShell";
import { useStageView } from "@/lib/useStageView";
import { useComposerStore } from "@/store/useComposerStore";
import { useModelStore } from "@/store/useModelStore";
import { useEngineStore } from "@/store/useEngineStore";
import { useReelStore } from "@/store/useReelStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import { useShellStore } from "@/store/useShellStore";
import {
  randomSeed,
  useStudioStore,
  type StudioItem,
} from "@/store/useStudioStore";
import { useZethusStore } from "@/store/useZethusStore";
import { CAMERA_MOTION_LABELS } from "@/types/canvas";
import { cn } from "@/lib/utils";
import { isRunningStatus } from "@/lib/telemetryPhase";
import { dragHasFiles, ingestImageBatch, isAcceptedImageFile } from "./ingest";

/** Phases during which the running job owns the hero stage (one list, in `lib/telemetryPhase`). */

/** Pixel shape of an item: the exact one a still was rendered at, else its aspect preset's. */
function shapeOfItem(item: StudioItem): { width: number; height: number } {
  if (item.width && item.height) return { width: item.width, height: item.height };
  return resolutionForAspect(item.aspectRatio);
}

/**
 * Clean filename stem for stage downloads — whitespace-folded prompt slice,
 * falling back to the item id, so the anchor filename reads
 * `zethus_{title}_{seed}.mp4` / `.png`.
 */
function downloadStem(item: StudioItem): string {
  const custom = sanitizeExportFilename(item.customFilename || item.filename);
  if (custom) return custom;
  const stem = (item.prompt || item.id)
    .replace(/[\\/:*?"<>|]/g, " ")
    .trim()
    .replace(/\s+/g, "_");
  return stem.slice(0, 40) || "shot";
}

/**
 * The prompt Prompt+ wrote for a shot: its full text on hover, copied to the clipboard on click.
 */
function PromptPlusChip({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1600);
    return () => window.clearTimeout(timer);
  }, [copied]);
  return (
    <button
      type="button"
      className="mode"
      title={`Prompt+ wrote this prompt (click to copy):\n\n${text}`}
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(
          () => setCopied(true),
          () => undefined
        );
      }}
    >
      {copied ? "Copied" : "Prompt+"}
    </button>
  );
}

/**
 * The shot's receipt (Z-119 / Z-134): which engine rendered it, in one word, and - on a click - where each
 * component of the pipeline ran, what the run cost phase by phase, and which attention backend the family
 * really resolved to. `Native` is the core end to end, `Hybrid` is the core with part of the pipeline still on
 * the Python compatibility path, `Worker` is the Python worker alone. The breakdown is the only place the split
 * is spelled out, so a hybrid shot says exactly which components were native instead of leaving the word to
 * imply that all of them were.
 *
 * A shot the gateway never described shows nothing: no pill, no popover, no claim. The same rule governs the
 * timing: a phase the job did not report is not drawn as a zero, and a job that reported no step time shows no
 * step line - the receipt never turns "unknown" into a number.
 */
function ShotReceipt({
  provenance,
  liveSteps = [],
  liveAttention = null,
  preset = null,
  geometry = null,
}: {
  provenance: ShotProvenance;
  /** The running job's step history, for the live s/step readout (empty once it has finished). */
  liveSteps?: number[];
  /** The running job's own `attention_resolved`, when the socket has carried it. */
  liveAttention?: string | null;
  /** What a Studio preset did to this run, from the job's own record (Z-247); null when it carried no word. */
  preset?: PresetOutcome | null;
  /** What the core's geometry rule did to the size asked for (Z-272); null when the job recorded none. */
  geometry?: CoreGeometry | null;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLSpanElement>(null);
  const label = provenanceLabel(provenance);
  const rows = receiptRows(provenance);
  // The live history is the freshest figure while a job runs; the stored timing is what it reported.
  const timing = withLiveSteps(provenance.timing ?? null, liveSteps);
  const step = timing ? stepReadout(timing) : null;
  // A history that is not one sample per step gets no figure at all, and says why instead of printing a median of
  // phase chunks (Z-247: a 4-step wan22 run reports 14 samples, and its denoise steps are 6.3 s, not the 3.3 s a
  // median of the tail would give).
  const stepNote = timing ? stepHistoryNote(timing) : null;
  const attention = attentionBadge(liveAttention ?? provenance.attentionResolved);
  // Why `auto` picked what ran: on a family with a dense mode the native core declines the sparse path at every
  // length until the quality gate and runs dense Flash (d15edd7); on FastH3 Omni, which declares no dense mode,
  // auto is its VSA (a0aa46a) and the reason says so. Without this line a badge reading "Flash" beside a panel set
  // to "Auto" looks like a bug.
  const attentionNote = provenance.attentionNote ?? null;
  // The phases do not overlap: the end-to-end is stamped when the core hands back the latent and the post-stage
  // runs after it, so `phaseWall` puts the phases that fall outside that figure back on the clock. The bars and
  // the total row then describe the whole job instead of a total smaller than its own parts - and where the
  // receipt carries the runner's own `end_to_end_s` (dispatch to terminal), that measurement wins over the sum,
  // because the front of a job (dispatch to the core's first work, 34.1 s on the Z-147 exit run) is in no phase at
  // all. The gateway stamps no such clock, so on a job the Studio runs the figure is the derived one and the row is
  // named for that rather than called a wall clock (`wallLabel`, `wallSourceNote`).
  const wall = timing ? phaseWall(timing) : null;
  const wallName = wall ? wallLabel(wall) : "";
  const wallNote = wall ? wallSourceNote(wall) : null;
  const phaseBasis = wall?.wallMs ?? null;
  // The preset row (Z-247): the Mode control has promised since 07c7728 that "the receipt names what it applied",
  // and this is the receipt. The rows come from the job's own record, never from the setting that asked for it -
  // a run whose gateway did not expand the word says so instead of echoing the choice back.
  const presetLines = preset ? presetRows(preset) : [];
  // The geometry line (Z-272): the core requires each side on its family's grid (64 for LTX, 32 for H3) and the
  // gateway rounds up before the pre-stage, so the Studio's 16:9 (832x480) is served as 832x512 on a native LTX
  // family. The size table is the user's choice, not a measurement - this line is the measurement.
  const geometryText = geometry ? geometryNote(geometry) : null;
  // A shot can have a step time and no component routes (an older gateway, a still); the popover opens for
  // anything there is to show rather than only for the route list.
  const hasDetail =
    rows.length > 0 || step !== null || attention !== null || preset !== null || stepNote !== null || geometryText !== null;

  // Close the receipt when a click lands anywhere outside it, like the hardware flyout.
  useEffect(() => {
    if (!open) return;
    const onDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", onDown);
    return () => window.removeEventListener("pointerdown", onDown);
  }, [open]);

  if (label === null) return null;

  return (
    <span ref={rootRef} className="relative inline-flex shrink-0">
      <button
        type="button"
        className="mode prov"
        data-provenance={provenance.executionMode}
        aria-expanded={hasDetail ? open : undefined}
        aria-haspopup={hasDetail ? "dialog" : undefined}
        title={provenanceDetail(provenance)}
        onClick={hasDetail ? () => setOpen((value) => !value) : undefined}
      >
        {label}
        {hasDetail && (
          <span className="prov-caret" aria-hidden="true">
            {open ? "▴" : "▾"}
          </span>
        )}
      </button>

      {open && hasDetail && (
        <div role="dialog" aria-label="Shot receipt" className="receipt">
          <div className="receipt-head">
            <span className="receipt-title">Shot receipt</span>
            {attention && (
              <span className="receipt-attn" data-attn={attention.mode} title="Attention backend this family resolved to">
                {attention.label}
              </span>
            )}
            <span className="receipt-mode" data-provenance={provenance.executionMode}>
              {label}
            </span>
          </div>
          {provenance.routeReason && <p className="receipt-reason">{provenance.routeReason}</p>}

          {attentionNote && (
            <p className="receipt-attn-note" title={attentionNote.reason ?? undefined}>
              {attentionNote.requested === "auto" && attentionNote.ran ? (
                <>
                  <span className="receipt-attn-auto">auto → {attentionNote.ran}</span>
                  {attentionNote.budgetTiles !== null && (
                    <span className="receipt-attn-budget">
                      {attentionNote.budgetTiles.toFixed(1)} key tiles per query tile
                    </span>
                  )}
                  {attentionNote.reason && <span className="receipt-attn-why">{attentionNote.reason}</span>}
                </>
              ) : (
                attentionNote.reason ?? null
              )}
            </p>
          )}

          {step && (
            <div className="receipt-step">
              <span className="receipt-step-value">{step.value}</span>
              <span className="receipt-step-label">{step.caption}</span>
            </div>
          )}

          {stepNote !== null && (
            <p className="receipt-phase-note" data-step-note="mixed-history">
              {stepNote}
            </p>
          )}

          {preset !== null && (
            <div
              className="receipt-preset"
              data-shot-preset={preset.name}
              data-preset-applied={preset.applied ? "yes" : "no"}
              title={[preset.notes.join("\n"), presetAdapterTitle(preset)].filter((s) => s.length > 0).join("\n") || undefined}
            >
              <span className="receipt-preset-name">{presetLabel(preset)}</span>
              {presetLines.map((line) => (
                <span key={line.key} className="receipt-preset-line" data-preset-row={line.key}>
                  {line.text}
                </span>
              ))}
            </div>
          )}

          {geometryText !== null && geometry !== null && (
            <p
              className="receipt-phase-note"
              data-shot-geometry={geometry.served}
              data-geometry-asked={geometry.requested}
              data-geometry-grid={geometry.multiple ?? undefined}
            >
              {geometryText}
            </p>
          )}

          {timing && timing.phases.length > 0 && (
            <ul className="receipt-phases" aria-label="Phase breakdown">
              {timing.phases.map((phase) => (
                <li key={phase.key} className="receipt-phase" data-phase={phase.key}>
                  <span className="receipt-phase-name">{phase.label}</span>
                  <span className="receipt-phase-ms">{formatMs(phase.ms)}</span>
                  <span className="receipt-phase-bar" aria-hidden="true">
                    <span style={{ width: `${Math.round(phaseShare(phase, phaseBasis) * 100)}%` }} />
                  </span>
                </li>
              ))}
              {timing && wall && wall.wallMs !== null && (
                <li
                  className="receipt-phase receipt-phase-total"
                  data-wall={wall.measured ? "measured" : "derived"}
                  title={
                    wall.measured
                      ? `the job's measured clock, dispatch to terminal: ${formatMs(wall.wallMs)}${
                          timing.totalMs !== null ? `, of which the core's own figures cover ${formatMs(timing.totalMs)}` : ""
                        }`
                      : wall.outside.length > 0
                        ? `the core's clock plus the post-stage: ${formatMs(timing.totalMs ?? 0)} to latent export, then ${formatMs(wall.outsideMs)} after it`
                        : "the core's own end-to-end figure; the front of the job is in no phase"
                  }
                >
                  <span className="receipt-phase-name">{wallName}</span>
                  <span className="receipt-phase-ms">{formatMs(wall.wallMs)}</span>
                  <span className="receipt-phase-bar" aria-hidden="true" />
                </li>
              )}
              {wallNote !== null && (
                <li className="receipt-phase-note" data-phase-note="source">
                  {wallNote}
                </li>
              )}
              {timing && wall && wall.outside.length > 0 && timing.totalMs !== null && (
                <li className="receipt-phase-note">
                  end to end {formatMs(timing.totalMs)} stops at latent export;{" "}
                  {wall.outside.map((phase) => phase.label).join(", ")} run after it
                </li>
              )}
              {timing && wall && wall.beforeMs > 0 && (
                <li className="receipt-phase-note" data-phase-note="before">
                  {timing.firstStepMs !== null
                    ? `the first progress event lands ${formatMs(timing.firstStepMs)} after dispatch${
                        timing.dispatchToStartedMs !== null ? ` (${formatMs(timing.dispatchToStartedMs)} to started)` : ""
                      }, outside every phase`
                    : `${formatMs(wall.beforeMs)} of the job sits outside the phase figures`}
                </li>
              )}
            </ul>
          )}

          {rows.length > 0 && (
            <ul className="receipt-rows">
              {rows.map((row) => (
                <li key={row.component} className="receipt-row" data-where={row.compatibility ? "compat" : "native"}>
                  <span className="receipt-component">{row.component}</span>
                  <span className="receipt-where">{row.where}</span>
                </li>
              ))}
            </ul>
          )}
          {provenance.kernelIds && provenance.kernelIds.length > 0 && (
            <p className="receipt-kernels" title={provenance.kernelIds.join("\n")}>
              {provenance.kernelIds.length} kernel id
              {provenance.kernelIds.length === 1 ? "" : "s"}: {provenance.kernelIds.join(", ")}
            </p>
          )}
          <button type="button" className="receipt-close" onClick={() => setOpen(false)}>
            Close
          </button>
        </div>
      )}
    </span>
  );
}

/**
 * Hero Stage — the central creative surface, laid out like a print on paper.
 *
 * A radial ambient glow sits behind the media (`.stage::before`). The active
 * item renders inside a `useFit`-measured `.image-box` that bounds the frame
 * exactly — no letterbox void — carrying the deep print shadow and the 14px
 * corner radius. While the item generates, the live 10 fps latent stream
 * fills that same box and develops (blur and colour ease off with the step
 * counter, "Step 12/20 · 6.98 s/it"); the finished result is decoded first,
 * then hatches open over the last preview, so nothing pops in. Under the
 * media sits the `.stage-bar`: a meta line (shot number, mode, prompt,
 * dims) and the `.actions` card with the per-item pipeline moves (Animate to
 * Video, Inpaint, Upscale, Regenerate, Download). Inpaint opens the
 * shell-level mask brush over the still or the clip's current frame.
 *
 * Ingestion: drag-and-drop of PNG / JPG / WEBP onto the stage (or Ctrl+V
 * while it holds focus) appends image items to the session timeline.
 */
export function Stage({ className }: { className?: string }) {
  const activeItem = useStudioStore((s) =>
    s.items.find((i) => i.id === s.activeItemId)
  );
  const itemIndex = useStudioStore((s) =>
    s.items.findIndex((i) => i.id === s.activeItemId)
  );
  const createBranchFromActive = useStudioStore(
    (s) => s.createBranchFromActive
  );
  const updateItem = useStudioStore((s) => s.updateItem);
  const steps = useSettingsStore((s) => s.steps);

  const telemetry = useZethusStore((s) => s.telemetry);
  // The receipt's live figures (Z-134): the step history behind the converged s/step, and the backend this
  // job's family resolved to, which the worker stamps on the job's own first event (Z-132).
  const stepTimes = useZethusStore((s) => s.stepTimes);

  const containerRef = useRef<HTMLDivElement>(null);
  const heroVideoRef = useRef<HTMLVideoElement>(null);
  const dragDepthRef = useRef(0);
  const [dropArmed, setDropArmed] = useState(false);
  // "Ask again" on a shot whose re-attach went unanswered (Z-300): a re-read in flight, so the button cannot be
  // pressed twice and the panel can say it is asking rather than look inert.
  const [asking, setAsking] = useState(false);

  const live = telemetry !== null && isRunningStatus(telemetry.status);
  const generating = activeItem?.status === "generating";

  // The frame geometry of the active media: the image-box hugs it exactly. One box carries the
  // live preview, the reveal and the finished result, so nothing jumps when a render lands.
  const media = activeItem ? shapeOfItem(activeItem) : null;
  const { ref: fitRef, box, viewport, el: frameEl } = useFit(media ? media.width / media.height : 1);
  const shell = useShellMode();

  // The still's own pixel size, once it has loaded: zoom reads "100%" when one picture pixel is one screen pixel.
  const [measured, setMeasured] = useState<{ id: string; width: number; height: number } | null>(null);
  const natural =
    measured !== null && measured.id === activeItem?.id
      ? { width: measured.width, height: measured.height }
      : null;

  // A result that has just finished rendering hatches open over the last preview. Worked out while
  // rendering (not in an effect) so the first frame of the finished item already carries the
  // reveal instead of flashing the plain result. Switching items drops it.
  const activeId = activeItem?.id ?? null;
  const [lastSeen, setLastSeen] = useState<{ id: string | null; generating: boolean }>({
    id: null,
    generating: false,
  });
  const [revealId, setRevealId] = useState<string | null>(null);
  if (lastSeen.id !== activeId || lastSeen.generating !== generating) {
    setLastSeen({ id: activeId, generating });
    const justFinished =
      lastSeen.id === activeId &&
      lastSeen.generating &&
      !generating &&
      activeItem?.status !== "error" &&
      !!activeItem?.url;
    setRevealId(justFinished ? activeId : null);
  }
  const revealing = revealId !== null && revealId === activeId;
  const onRevealed = useCallback(() => setRevealId(null), []);

  /** Dispatch a branch and flag it as errored when the gateway refuses it. */
  const runDispatch = useCallback(
    (itemId: string, call: Parameters<typeof dispatchGenerate>[0]) => {
      void dispatchGenerate({ ...call, itemId }).then((ok) => {
        if (!ok) useStudioStore.getState().updateItem(itemId, { status: "error" });
      });
    },
    []
  );

  /** Animate to Video: load the still into the inspector's conditioning
   *  slot — the camera pills appear there and the primary CTA morphs to
   *  "Animate to Video"; dispatch happens on the inspector's terms. */
  const setConditioning = useComposerStore((s) => s.setConditioning);
  const selectVideoModel = useModelStore((s) => s.selectVideoModel);
  const handleAnimate = useCallback(
    (item: StudioItem) => {
      // This click is the animation request, so the checkpoint switch belongs here (Z-169). The deck used to
      // hop on a primed slot, but a still selected in image mode primes the same slot as a reference photo,
      // and hopping there would drop the user out of image mode without being asked.
      selectVideoModel();
      setConditioning({
        itemId: item.id,
        url: item.url,
        prompt: item.prompt,
        aspectRatio: item.aspectRatio,
      });
      // the camera pills and the Animate button are in the inspector: show it
      useShellStore.getState().open("inspector");
    },
    [selectVideoModel, setConditioning]
  );

  /** "Use prompt": the selected shot's prompt goes into the prompt box (owner msg-35), and the cursor goes there. */
  const handleUsePrompt = useCallback((item: StudioItem) => {
    const reuse = promptToReuse(item);
    if (reuse === null) return;
    useComposerStore.getState().setPrompt(reuse.prompt);
    if (reuse.negativePrompt !== null) useSettingsStore.getState().setNegativePrompt(reuse.negativePrompt);
    useShellStore.getState().open("inspector");
    focusPrompt();
  }, []);

  /** "Copy": the selected shot's prompt on the clipboard; the label says Copied for a moment. */
  const [copyOutcome, setCopyOutcome] = useState<{ id: string; ok: boolean } | null>(null);
  const handleCopyPrompt = useCallback((item: StudioItem) => {
    const reuse = promptToReuse(item);
    if (reuse === null) return;
    void copyText(reuse.prompt).then((ok) => {
      // a refused copy says so (the browser may refuse a page that has no focus), instead of looking like nothing happened
      setCopyOutcome({ id: item.id, ok });
      window.setTimeout(() => setCopyOutcome((state) => (state?.id === item.id ? null : state)), 2000);
    });
  }, []);
  const copyState = copyOutcome !== null && activeItem && copyOutcome.id === activeItem.id ? copyOutcome : null;

  /** Enlarge `source` into the item `itemId` with the fast sharp upscaler (`scale` times for a still, 2x for a
   *  clip). The picture itself is enlarged, not redrawn, so skin texture and lettering carry over. The item
   *  holds the source's proportions until the finished job reports its real size, and the factor it was asked
   *  for, which Regenerate repeats. */
  const runUpscale = useCallback(
    (itemId: string, source: StudioItem, scale: number) => {
      const shape = shapeOfItem(source);
      const factor = source.type === "video" ? FAST_UPSCALE_SCALE.video : scale;
      updateItem(itemId, {
        action: "upscale",
        scale: factor,
        status: "generating",
        failure: undefined,
        failureKind: undefined,
        step: 0,
        totalSteps: 0,
        thumbnailUrl: source.type === "image" ? source.url : source.thumbnailUrl || source.url,
        ...(source.type === "image" ? { width: shape.width, height: shape.height } : {}),
        ...(source.modelId ? { modelId: source.modelId } : {}),
      });
      void dispatchUpscale({ sourceUrl: source.url, kind: source.type, scale: factor, itemId }).then((ok) => {
        if (!ok) useStudioStore.getState().updateItem(itemId, { status: "error" });
      });
    },
    [updateItem]
  );

  /** Upscale: a new branch of this item holds the enlargement, `scale` times its size. */
  const handleUpscale = useCallback(
    (item: StudioItem, scale: number) => {
      if (!item.url) return;
      const branch = createBranchFromActive(item.type);
      if (branch) runUpscale(branch.id, item, scale);
    },
    [createBranchFromActive, runUpscale]
  );

  /** Regenerate: identical prompt and configuration under a randomized seed. An enlargement has no prompt
   *  to render from (and a size no model renders at): it repeats the upscale of its source instead. A repaint
   *  redraws the same painted area of the same picture, which is all it was made from.
   *
   *  `seedMode` is the one difference Retry Shot makes (Z-125): a shot the core dropped is retried **as it was**,
   *  same seed, because "the same shot again" is what the banner promises - Regenerate is the button that varies
   *  the seed. */
  const handleRegenerate = useCallback(
    (item: StudioItem, seedMode: "new" | "same" = "new") => {
      if (item.action === "upscale") {
        const source = useStudioStore.getState().items.find((i) => i.id === item.parentId);
        if (source?.url) runUpscale(item.id, source, item.scale ?? FAST_UPSCALE_SCALE[source.type]);
        return;
      }
      const seed = seedMode === "same" ? item.seed : randomSeed();
      if (item.action === "inpaint") {
        if (!item.inpaint) return;
        updateItem(item.id, {
          status: "generating",
          step: 0,
          totalSteps: steps ?? 0,   // unknown until the first frame; 0 hides the counter rather than inventing a denominator (Z-184)
          thumbnailUrl: item.url || item.inpaint.baseUrl,
          seed,
          failure: undefined,
          failureKind: undefined,
          promptUsed: undefined,
          promptEnhancerSeconds: undefined,
          notes: undefined,
        });
        runDispatch(item.id, {
          prompt: item.prompt,
          seed,
          ...(item.width && item.height ? { resolution: `${item.width}x${item.height}` } : {}),
          ...(item.modelId ? { modelId: item.modelId } : {}),
          maskPng: item.inpaint.maskPng,
          baseImageUrl: item.inpaint.baseUrl,
        });
        return;
      }
      updateItem(item.id, {
        status: "generating",
        step: 0,
        totalSteps: steps ?? 0,   // unknown until the first frame; 0 hides the counter rather than inventing a denominator (Z-184)
        thumbnailUrl: item.url,
        seed,
        failure: undefined,
        failureKind: undefined,
        promptUsed: undefined, // what the last run wrote and said belongs to that run alone
        promptEnhancerSeconds: undefined,
        notes: undefined,
      });
      // a still repeats at the exact shape it rendered at, on the model that made it
      runDispatch(item.id, {
        prompt: item.prompt,
        seed,
        ...(item.width && item.height
          ? { resolution: `${item.width}x${item.height}` }
          : { aspectRatio: item.aspectRatio }),
        ...(item.modelId ? { modelId: item.modelId } : {}),
        ...(item.frames ? { frames: item.frames } : {}),
        ...(item.promptEnhancer ? { promptEnhancer: true } : {}),
        ...(item.rgba ? { rgba: true } : {}),
      });
    },
    [updateItem, runDispatch, runUpscale, steps]
  );

  // Clipboard paste ingestion (Ctrl+V) — appends image items to the session.
  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return;
      }
      const container = containerRef.current;
      if (!container) return;
      const activeEl = document.activeElement;
      const stageFocus =
        activeEl === null ||
        activeEl === container ||
        container.contains(activeEl) ||
        activeEl === document.body;
      if (!stageFocus) return;
      const items = event.clipboardData?.items;
      if (!items) return;
      const files: File[] = [];
      for (let i = 0; i < items.length; i += 1) {
        const entry = items[i];
        if (entry.kind === "file" && entry.type.startsWith("image/")) {
          const file = entry.getAsFile();
          if (file) files.push(file);
        }
      }
      const images = files.filter(isAcceptedImageFile);
      if (images.length === 0) return;
      event.preventDefault();
      ingestImageBatch(images);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, []);

  // Desktop drag-and-drop ingestion. dragenter/dragleave fire once per DOM
  // descendant crossed; a depth counter keeps the armed veil stable.
  const onDragEnter = useCallback((event: ReactDragEvent<HTMLDivElement>) => {
    if (!dragHasFiles(event.dataTransfer)) return;
    event.preventDefault();
    dragDepthRef.current += 1;
    setDropArmed(true);
  }, []);

  const onDragOver = useCallback((event: ReactDragEvent<HTMLDivElement>) => {
    if (!dragHasFiles(event.dataTransfer)) return;
    // preventDefault on dragover is what licenses the subsequent drop.
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  }, []);

  const onDragLeave = useCallback((event: ReactDragEvent<HTMLDivElement>) => {
    if (!dragHasFiles(event.dataTransfer)) return;
    event.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setDropArmed(false);
  }, []);

  const onDrop = useCallback((event: ReactDragEvent<HTMLDivElement>) => {
    event.preventDefault();
    dragDepthRef.current = 0;
    setDropArmed(false);
    const images = Array.from(event.dataTransfer.files).filter(isAcceptedImageFile);
    if (images.length === 0) return;
    ingestImageBatch(images);
  }, []);

  /** Inpaint entry: paint over the still, or the video's current frame. */
  const handleOpenInpaint = () => {
    if (!activeItem || !activeItem.url) return;
    let base: string | null = activeItem.url;
    if (activeItem.type === "video") {
      const video = heroVideoRef.current;
      if (video && video.videoWidth > 0) {
        try {
          const canvas = document.createElement("canvas");
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
          canvas.getContext("2d")?.drawImage(video, 0, 0);
          base = canvas.toDataURL("image/png");
        } catch {
          base = activeItem.thumbnailUrl || activeItem.url; // cross-origin frame taints the capture
        }
      } else {
        base = activeItem.thumbnailUrl || activeItem.url;
      }
    }
    requestInpaintEditor(activeItem.id, base);
  };

  /** Download the item's rendered media straight from the stage. */
  const handleDownload = () => {
    if (!activeItem?.url) return;
    const anchor = document.createElement("a");
    anchor.href = activeItem.url;
    const ext = activeItem.type === "video" ? "mp4" : "png";
    const custom = sanitizeExportFilename(activeItem.customFilename || activeItem.filename);
    anchor.download = custom
      ? (custom.toLowerCase().endsWith(`.${ext}`) ? custom : `${custom}.${ext}`)
      : `zethus_${downloadStem(activeItem)}_${activeItem.seed}.${ext}`;
    anchor.rel = "noopener";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  };

  // Single-job hardware lock: the running telemetry belongs to whichever
  // item is generating — prefer it over the item's last persisted fields.
  const step = live ? telemetry!.step : (activeItem?.step ?? 0);
  const totalSteps = live ? telemetry!.total_steps : (activeItem?.totalSteps ?? 0);
  const stepTime = live ? telemetry!.step_time_s : 0;
  // How developed the picture is follows the denoising steps alone, and only ever forward: loading
  // counts text-encoder layers, decoding counts VAE tiles, a second pass restarts its counter.
  const developSample: DevelopSample | null = live
    ? { status: telemetry!.status, step, totalSteps }
    : generating && totalSteps > 0
      ? { status: "denoising", step, totalSteps }
      : null;
  const developProgress = useDevelopProgress(generating ? activeId : null, developSample);
  // The bar is the whole job, not the pass (Z-341): the wire restarts `step` and `total_steps` at every pass, so
  // dividing one by the other sat at 100 % for the whole of stage 2. This accumulates the passes it has seen.
  const jobSample: JobSample | null =
    live && telemetry
      ? {
          status: telemetry.status,
          phase: telemetry.phase,
          passNo: telemetry.pass_no,
          step,
          totalSteps,
        }
      : generating && totalSteps > 0
        ? { status: "denoising", step, totalSteps }
        : null;
  const jobProgress = useJobProgress(generating ? activeId : null, jobSample);
  const progressPct = barFraction(jobProgress, generating) * 100;
  const jobPhase = phaseLine(jobProgress, jobSample);
  // A wire that stops speaking under a running job is the one failure no packet can report: the store keeps the
  // last reading, so the Studio said "generating" with nothing moving. This turns that silence into a sentence.
  const stall = useStallReading(generating);
  // How long this has been going (Z-346). A 30-second clip is 10 to 35 minutes of waiting, and until now the stage
  // showed a bar and no time at all - the wire's `eta_s` is absent on the core route, so there was nothing to show.
  // The clock runs through a stall on purpose: silence is exactly when the owner wants to know how long it has been.
  const clock = useElapsedClock(generating);

  const hasMedia = !!activeItem?.url;
  const canAnimate = activeItem?.type === "image" && hasMedia;
  // The reel sequencer (Z-029) takes finished clips: a still has no length to cut, and a clip with no file has
  // nothing to join.
  const addToReel = useReelStore((s) => s.addClip);
  const onReel = useReelStore((s) => (activeItem ? s.clips.some((c) => c.itemId === activeItem.id) : false));
  const canStageOnReel = activeItem?.type === "video" && hasMedia;
  // A finished still can be zoomed and panned; a clip keeps its native controls at the fitted size.
  const zoomable = activeItem?.type === "image" && hasMedia && !generating;
  const stageView = useStageView({
    el: frameEl,
    viewport: { width: viewport.width, height: viewport.height },
    box: { width: box.w, height: box.h },
    natural,
    resetKey: activeId,
    enabled: zoomable,
  });
  // A result already at the upscaler's largest size cannot grow (an import's real size is unknown, so it is let through).
  const atUpscaleLimit =
    !!activeItem && !!media && Math.max(media.width, media.height) >= FAST_UPSCALE_EDGE[activeItem.type];
  // An enlargement is repeated from the shot it came from; without that shot there is nothing to repeat.
  const isUpscale = activeItem?.action === "upscale";
  // A repaint can only be repeated from the picture and mask it was made from.
  const isInpaint = activeItem?.action === "inpaint";
  const upscaleSource = useStudioStore((s) =>
    activeItem?.action === "upscale" ? s.items.find((i) => i.id === activeItem.parentId) : undefined
  );
  // The bar keeps its place while a render runs (hidden, not removed), so the media box
  // never resizes when the result lands.
  const showBar = !!activeItem;
  const modeLabel = !activeItem
    ? null
    : activeItem.action === "upscale"
      ? upscaleLabel(
          activeItem.scale,
          longestEdge(upscaleSource),
          activeItem.status === "completed" ? longestEdge(activeItem) : undefined
        )
      : activeItem.action === "inpaint"
        ? "Repainted"
        : activeItem.type === "image"
          ? "Still"
          : activeItem.cameraMotion
            ? CAMERA_MOTION_LABELS[
                activeItem.cameraMotion as keyof typeof CAMERA_MOTION_LABELS
              ]
            : "Clip";
  const notice = activeItem
    ? noticeLabel(!!activeItem.promptEnhancer, activeItem.promptUsed, activeItem.notes)
    : null;
  // Which engine rendered this shot, when the gateway said (Z-119). Absent means no pill, never a guess.
  const receipt = activeItem ? provenanceOf(activeItem) : null;
  // A shot the native core dropped (Z-125): the banner keeps the worker's words and offers Retry Shot, which only
  // arms once the gateway reports the core connected again - a dead button would just fail the same way twice.
  const engine = useEngineStore((s) => s.engine);
  const disconnect: CoreDisconnect | null =
    activeItem?.failureKind === "core_disconnect"
      ? { code: CORE_DISCONNECT_CODE, message: activeItem.failure ?? "The native core disconnected." }
      : null;
  const readiness = retryReadiness(disconnect, engine.coreConnected);
  // What the failure face says, from the one module that owns the wording (Z-307 / Z-310).
  const failureFace = activeItem ? failureFaceOf(activeItem) : null;
  const zoomedBox: CSSProperties | undefined = stageView.transform
    ? { position: "absolute", left: 0, top: 0, transformOrigin: "0 0", transform: stageView.transform }
    : undefined;

  return (
    <section
      ref={containerRef}
      tabIndex={0}
      aria-label="Stage"
      className={cn("stage", className)}
      onDragEnter={onDragEnter}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
      onKeyDown={(event) => void stageView.onKey(event)}
    >
      {!activeItem ? (
        <div className="empty">
          <h1>What should we make?</h1>
          <p>
            Describe a new image or video in the inspector, or bring an asset in to animate it.
          </p>
          <div className="empty-actions">
            {/* where the inspector is folded away or a drawer, this opens it with the cursor in the prompt */}
            {shell.inspector !== "docked" && (
              <button type="button" className="add-photo" onClick={() => focusPrompt()}>
                <PenLine size={16} aria-hidden="true" />
                Write a prompt
              </button>
            )}
            <AddPhotoButton variant="stage" />
          </div>
          <div className="hint">
            <span>
              <ImagePlus size={14} /> Drop images here
            </span>
            <span>
              <ClipboardPaste size={14} /> Paste with Ctrl+V
            </span>
          </div>
        </div>
      ) : generating || (activeItem.status !== "error" && activeItem.url) ? (
        <div
          className={cn(
            "stage-frame",
            zoomable && "zoomable",
            stageView.zoomed && "zoomed",
            stageView.panning && "panning"
          )}
          ref={fitRef}
          {...(zoomable ? stageView.handlers : {})}
        >
          <div
            className="image-box"
            style={{
              width: box.w || undefined,
              height: box.h || undefined,
              // zoomed in, the box is placed by the view; fitted, the frame's own centring places it
              ...zoomedBox,
            }}
          >
            {(generating || revealing) && (
              <LatentHero
                key={activeItem.id}
                posterUrl={activeItem.thumbnailUrl || undefined}
                progress={generating ? developProgress : 1}
                quiet={!generating}
              />
            )}
            {!generating && activeItem.url && (
              <HeroMedia
                key={`${activeItem.id}:${activeItem.url}`}
                item={activeItem}
                reveal={revealing}
                onRevealed={onRevealed}
                videoRef={heroVideoRef}
                onMeasured={(size) => setMeasured({ id: activeItem.id, ...size })}
              />
            )}
          </div>

          {/* Zoom controls: out, the zoom as a percentage of the picture's own pixels (a click goes between
              fit and one to one), in, fit. A touch screen pinches instead and keeps only the readout and fit. */}
          {zoomable && (
            <div className="stage-zoom" data-stage-ui role="group" aria-label="Zoom">
              <button
                type="button"
                className="zbtn"
                onClick={stageView.zoomOut}
                aria-label="Zoom out"
                title="Zoom out (-)"
              >
                <Minus className="size-3.5" />
              </button>
              <button
                type="button"
                className="zread"
                onClick={stageView.toggleActual}
                title="Switch between fit and one to one (1)"
              >
                {stageView.percent === null ? (stageView.zoomed ? "Zoomed" : "Fit") : `${stageView.percent}%`}
              </button>
              <button
                type="button"
                className="zbtn"
                onClick={stageView.zoomIn}
                aria-label="Zoom in"
                title="Zoom in (+)"
              >
                <Plus className="size-3.5" />
              </button>
              <button
                type="button"
                className="zfit"
                onClick={stageView.fit}
                disabled={!stageView.zoomed}
                aria-label="Fit to the stage"
                title="Fit to the stage (0)"
              >
                <Maximize2 className="size-3.5" />
              </button>
            </div>
          )}
        </div>
      ) : activeItem.status === "cancelled" ? (
        <div className="stage-frame">
          <div className="failed">
            <Square className="size-4 text-[var(--text-3)]" aria-hidden="true" />
            <strong>Stopped</strong>
            <p className="text-xs">
              You stopped this render before the engine finished it. Regenerate runs it again with the same
              prompt - the model stays loaded.
            </p>
          </div>
        </div>
      ) : activeItem.status === "error" && failureFace !== null ? (
        <div className="stage-frame">
          <div className="failed">
            {/* The tone, not the status, says whether this was a failed render (Z-307 / Z-310 / Z-300): a 409, a
                guard stop and an unanswered re-attach are neutral, because nothing was rendered and nothing was
                wrong with the request. Every string is the face module's, so the four kinds cannot drift apart. */}
            {failureFace.tone === "crimson" ? (
              <AlertTriangle className="size-5 text-telemetry-crimson" />
            ) : activeItem.failureKind === "reattach_unknown" ? (
              /* Z-300's third state keeps main's grey warning glyph: "we do not know whether it finished" is not a
                 stop, and Square is the user-stop face's own glyph two branches above. The other neutral faces
                 (busy, vram_violation) keep Square. */
              <AlertTriangle className="size-5 text-[var(--text-3)]" aria-hidden="true" />
            ) : (
              <Square className="size-4 text-[var(--text-3)]" aria-hidden="true" />
            )}
            <strong>{failureFace.heading}</strong>
            <p className="text-xs">{failureFace.sentence}</p>
            {failureFace.detail !== null && (
              <p className="max-w-full break-words font-mono text-[10px] leading-relaxed text-[var(--text-3)]">
                {failureFace.detail}
              </p>
            )}
          </div>
        </div>
      ) : (
        <div className="stage-frame">
          <div className="failed">
            <Clapperboard className="size-5 text-[var(--text-3)]" />
            <strong>Awaiting render</strong>
            <p className="text-xs">
              {activeItem.prompt || `Framed at ${activeItem.aspectRatio}`}
            </p>
          </div>
        </div>
      )}

      {/* Armed drop veil while a desktop file drag sweeps the stage */}
      {dropArmed && (
        <div className="pointer-events-none absolute inset-3 z-30 rounded-xl border-2 border-dashed border-primary/70 bg-primary/5" aria-hidden="true" />
      )}

      {/* Hairline progress edge across the top of the live stream */}
      {generating && (
        <div className="pointer-events-none absolute inset-x-6 top-0 z-10 h-0.5 bg-white/10">
          <div
            className="h-full bg-telemetry-cyan transition-[width] duration-300"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      )}

      {/* Live badge + step counter — the running job's pace */}
      {generating && (
        <span className="pointer-events-none absolute left-8 top-4 z-10 flex items-center gap-1.5 rounded-full border border-white/10 bg-black/50 px-2 py-0.5 font-mono text-[9px] font-semibold tracking-wider text-white/80 backdrop-blur-md">
          <span className="size-1.5 animate-pulse rounded-full bg-telemetry-cyan" />
          LIVE
        </span>
      )}
      {/* A wire that stopped speaking under a running job (Z-341). No packet can report this - the store keeps the
          last reading - so the sentence is the only thing that tells the truth: nothing is moving. */}
      {stall.stalled && stall.sentence !== null && (
        <div
          role="status"
          data-stall-silent-s={Math.floor(stall.silentS)}
          className="pointer-events-none absolute left-8 top-14 z-20 max-w-[min(30rem,72%)] rounded-md border border-telemetry-amber/40 bg-black/70 px-2.5 py-1.5 font-mono text-[10px] leading-relaxed text-telemetry-amber backdrop-blur-md"
        >
          {stall.sentence}
        </div>
      )}

      {generating && (
        <div className="absolute right-8 top-4 z-10 flex items-center gap-1.5">
          {(totalSteps > 0 || live) && (
            <span className="pointer-events-none rounded-full border border-white/10 bg-black/50 px-2.5 py-1 font-mono text-[10px] font-semibold tabular-nums tracking-wider text-white/85 backdrop-blur-md">
              {counterLabel(live ? telemetry!.status : "denoising", step, totalSteps)}
              {live && telemetry!.status === "denoising" && stepTime > 0
                ? ` · ${stepTime.toFixed(2)} s/it`
                : ""}
              {/* How long the render has been going (Z-346), in the same pill as the counter: the bar says how far,
                  this says how long. The word says what the number measures - a re-attached job reads WATCHING,
                  because the start it counts from is the page's, not the job's. */}
              {clock.label !== null ? ` · ${clock.label}` : ""}
            </span>
          )}
          {/* Which pass the counter belongs to (Z-341): a second pass counts from 1 again, and the counter alone
              cannot say so. */}
          {jobPhase !== null && (
            <span
              data-job-phase={jobProgress.pass}
              className="pointer-events-none rounded-full border border-white/10 bg-black/50 px-2.5 py-1 font-mono text-[10px] font-semibold tabular-nums tracking-wider text-white/70 backdrop-blur-md"
            >
              {jobPhase}
            </span>
          )}
          {/* Stop, in the corner of the card that is developing (the job stops, the model stays hot) */}
          <button
            type="button"
            onClick={() => {
              if (activeItem) void stopGeneration(activeItem.id);
            }}
            title="Stop this render - the engine drops the job and keeps the model resident"
            aria-label="Stop the render"
            className="stage-stop"
          >
            <Square size={9} strokeWidth={2.8} fill="currentColor" aria-hidden="true" />
            Stop
          </button>
        </div>
      )}

      {/* The native core dropped this shot (Z-125): the worker's own words, and the one action that can fix it. */}
      {disconnect !== null && activeItem && (
        <div className="stage-recover" role="alert" data-core-disconnect="true">
          <span className="stage-recover-icon" aria-hidden="true">
            <AlertTriangle className="size-4" />
          </span>
          <span className="stage-recover-text">
            <strong>The native core dropped this shot</strong>
            <span className="stage-recover-why" title={disconnect.message}>
              {disconnect.message}
            </span>
            <span className="stage-recover-note">{readiness.reason}</span>
          </span>
          <button
            type="button"
            className="stage-recover-act"
            disabled={!readiness.enabled}
            onClick={() => handleRegenerate(activeItem, "same")}
            title={readiness.reason}
          >
            <RefreshCw className="size-3.5" aria-hidden="true" />
            {readiness.label}
          </button>
        </div>
      )}

      {/* The page load could not get an answer about this shot's job (Z-300): the sentence says which read failed
          and after how long, and the one action offered is to ask again - a re-read of the gateway, never a
          re-dispatch, because the job may still be rendering on the core. */}
      {activeItem?.failureKind === "reattach_unknown" && (
        <div className="stage-recover" role="alert" data-reattach-unknown="true">
          <span className="stage-recover-icon" aria-hidden="true">
            <AlertTriangle className="size-4" />
          </span>
          <span className="stage-recover-text">
            <strong>The gateway did not say what became of this shot</strong>
            <span className="stage-recover-why" title={activeItem.failure}>
              {activeItem.failure}
            </span>
            <span className="stage-recover-note">
              Asking again only reads: this shot is not sent a second time, so a job still rendering on the core
              cannot be started twice.
            </span>
          </span>
          <button
            type="button"
            className="stage-recover-act"
            disabled={asking}
            onClick={() => {
              setAsking(true);
              void reattachShot(activeItem).finally(() => setAsking(false));
            }}
            title="Ask the gateway again what became of this shot"
          >
            <RefreshCw className="size-3.5" aria-hidden="true" />
            {asking ? "Asking…" : "Ask again"}
          </button>
        </div>
      )}

      {/* Stage bar — meta line, then the actions card */}
      {showBar && activeItem && (
        <div
          className={cn("stage-bar", generating && "pending")}
          aria-hidden={generating || undefined}
        >
          <div className="stage-meta">
            <span className="ver">#{itemIndex + 1}</span>
            {modeLabel && <span className="mode">{modeLabel}</span>}
            {receipt && (
              <ShotReceipt
                provenance={receipt}
                liveSteps={live ? stepTimes : []}
                liveAttention={live ? telemetry?.attention_resolved ?? null : null}
                preset={activeItem.preset ?? null}
                geometry={activeItem.geometry ?? null}
              />
            )}
            {activeItem.promptUsed && <PromptPlusChip text={activeItem.promptUsed} />}
            {notice && (
              <span className="mode note" title={(activeItem.notes ?? []).join("\n")}>
                {notice}
              </span>
            )}
            <span className="stage-prompt" title={activeItem.prompt}>
              {activeItem.prompt || "Untitled shot"}
            </span>
            <span className="dims">
              {media ? `${media.width}×${media.height}` : activeItem.aspectRatio}
            </span>
            {activeItem.status === "completed" && typeof activeItem.tookS === "number" && (
              <span className="dims" data-took-s={activeItem.tookS} title="How long this render took, from the click to the finished clip">
                took {formatTook(activeItem.tookS)}
              </span>
            )}
          </div>
          <div className="actions">
            <button
              type="button"
              onClick={() => handleAnimate(activeItem)}
              disabled={!canAnimate}
              title={
                canAnimate
                  ? "Load this still into the inspector to animate it"
                  : "Select a completed still to animate it"
              }
              className="act"
            >
              <Clapperboard className="size-4" />
              <span className="act-label">Animate to Video</span>
            </button>
            <button
              type="button"
              onClick={handleOpenInpaint}
              disabled={!hasMedia}
              title={hasMedia ? "Paint an inpaint mask in place" : "Complete a render first"}
              className="act"
            >
              <Brush className="size-4" />
              <span className="act-label">Inpaint</span>
            </button>
            <button
              type="button"
              onClick={() => addToReel(activeItem)}
              disabled={!canStageOnReel || onReel}
              title={
                onReel
                  ? "This clip is already on the reel"
                  : canStageOnReel
                    ? "Stage this clip on the reel sequencer (bottom of the stage)"
                    : "Only a finished clip can go on the reel"
              }
              className="act"
            >
              <Film className="size-4" />
              <span className="act-label">{onReel ? "On reel" : "Add to reel"}</span>
            </button>
            <UpscaleButton
              kind={activeItem.type}
              size={activeItem.width && activeItem.height ? { width: activeItem.width, height: activeItem.height } : null}
              hasMedia={hasMedia}
              atLimit={atUpscaleLimit}
              onUpscale={(scale) => handleUpscale(activeItem, scale)}
            />
            <button
              type="button"
              onClick={() => handleRegenerate(activeItem)}
              disabled={(isUpscale && !upscaleSource?.url) || (isInpaint && !activeItem.inpaint)}
              title={
                isUpscale
                  ? upscaleSource?.url
                    ? "Repeat the upscale of the shot it came from"
                    : "The shot this was enlarged from is gone"
                  : isInpaint
                    ? "Redraw the same painted area again with a new seed"
                    : "Regenerate this shot with the current prompt"
              }
              className="act"
            >
              <RefreshCw className="size-4" />
              <span className="act-label">Regenerate</span>
            </button>
            <button
              type="button"
              onClick={() => handleUsePrompt(activeItem)}
              disabled={promptToReuse(activeItem) === null}
              title="Use prompt: put this shot's prompt in the prompt box"
              aria-label="Use this shot's prompt"
              className="act"
              data-use-prompt="true"
            >
              <TextCursorInput className="size-4" />
            </button>
            <button
              type="button"
              onClick={() => handleCopyPrompt(activeItem)}
              disabled={promptToReuse(activeItem) === null}
              title={
                copyState === null
                  ? "Copy this shot's prompt to the clipboard"
                  : copyState.ok
                    ? "Copied"
                    : "The browser refused the copy - use Use prompt, then copy from the prompt box"
              }
              aria-label={copyState === null ? "Copy this shot's prompt" : copyState.ok ? "Prompt copied" : "Copy refused"}
              className="act"
              data-copy-prompt="true"
              data-copy-state={copyState === null ? "idle" : copyState.ok ? "copied" : "refused"}
            >
              {copyState === null ? <Copy className="size-4" /> : copyState.ok ? <Check className="size-4" /> : <AlertTriangle className="size-4" />}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              disabled={!hasMedia}
              title={hasMedia ? "Download the rendered media" : "Complete a render first"}
              className="act"
            >
              <Download className="size-4" />
              <span className="act-label">Download</span>
            </button>
          </div>
        </div>
      )}

      <span className="sr-only" aria-live="polite">
        {activeItem
          ? `${activeItem.prompt || activeItem.id} on stage, ${activeItem.type === "image" ? "image" : "video"} item`
          : "Stage empty, awaiting a new shot"}
      </span>
    </section>
  );
}
