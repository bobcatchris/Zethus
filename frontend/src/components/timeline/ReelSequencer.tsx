/**
 * Reel sequencer (BOARD Z-029, trim handles + audio badge Z-124): a collapsible tray under the timeline where the
 * session's clips are put in order, trimmed, and joined into one MP4.
 *
 * It is a view over `useReelStore` and `lib/reel.ts`: the store holds the cut, the library decides every number
 * the tray prints and the payload it sends, so the readout and the export can never disagree. Adding is per
 * shot ("Add to reel" on the Stage's clip actions and on each timeline frame), and the tray itself is the only
 * place the order and the trims are changed.
 *
 * The trim is a bar with two handles rather than two number fields: the whole clip is the track, the part that
 * plays is the lit window between the handles, and dragging one moves it on a whole frame (`frameAtFraction`).
 * Both handles are sliders, so the keyboard moves them too (arrows one frame, Shift+arrows ten). Nothing about
 * the file changes — a trim is only the frame range the exporter is told to read.
 *
 * The waveform under the bar is the clip's own audio, decoded in the browser (`lib/waveform.ts`), and the tray's
 * `AUDIO n/m` badge is the measured truth about what the join will do with it: `exporter.concat_clips` keeps
 * audio only when every clip has it, and joins a mixed reel picture-only rather than inventing a silent track.
 */
import { useEffect, useRef, useState } from "react";
import type {
  KeyboardEvent as ReactKeyboardEvent,
  PointerEvent as ReactPointerEvent,
} from "react";
import {
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  Download,
  Film,
  Loader2,
  Trash2,
} from "lucide-react";
import { cn } from "@/lib/utils";
import {
  REEL_FPS_CHOICES, clipFrames, clipSeconds, concatPayload, describeReel, frameAtFraction,
  interpolatesAt, reelAudioSummary, trimWindow,
  type ClipAudioState,
  type ReelClip,
} from "@/lib/reel";
import { loadWaveform, type Waveform } from "@/lib/waveform";
import { dispatchConcatExport } from "@/lib/gateway";
import { useReelStore } from "@/store/useReelStore";

type ExportPhase =
  | { state: "idle" }
  | { state: "running" }
  | { state: "done"; url: string; seconds?: number; frames?: number }
  | { state: "failed"; error: string };

/** How each clip's audio measured, and the waveform to draw; a clip with no entry yet is still being read. */
type ClipWaves = Record<string, Waveform>;

/**
 * Measure every clip on the reel once, keyed by the clip's file. The key is the URL list, not the clips array, so
 * moving a clip or dragging a handle does not re-decode anything.
 */
function useClipWaves(clips: readonly ReelClip[]): ClipWaves {
  const [waves, setWaves] = useState<ClipWaves>({});
  const signature = clips.map((clip) => `${clip.id}:${clip.url}`).join("|");
  useEffect(() => {
    let live = true;
    if (clips.length === 0) {
      setWaves({});
      return;
    }
    const next: ClipWaves = {};
    let left = clips.length;
    for (const clip of clips) {
      void loadWaveform(clip.url).then((waveform) => {
        next[clip.id] = waveform;
        left -= 1;
        if (live && left === 0) setWaves({ ...next });
      });
    }
    return () => {
      live = false;
    };
    // `signature` covers every field the measurement depends on (id + file)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature]);
  return waves;
}

export function ReelSequencer({ className }: { className?: string }) {
  const clips = useReelStore((s) => s.clips);
  const moveClip = useReelStore((s) => s.moveClip);
  const removeClip = useReelStore((s) => s.removeClip);
  const setTrim = useReelStore((s) => s.setTrim);
  const clear = useReelStore((s) => s.clear);
  const exportFps = useReelStore((s) => s.exportFps);
  const setExportFps = useReelStore((s) => s.setExportFps);
  const [open, setOpen] = useState(false);
  const [exported, setExported] = useState<ExportPhase>({ state: "idle" });

  const interpolated = interpolatesAt(exportFps);
  const waves = useClipWaves(clips);
  const audioStates: Record<string, ClipAudioState> = {};
  for (const [clipId, wave] of Object.entries(waves)) audioStates[clipId] = wave.state;
  const audio = reelAudioSummary(clips, audioStates);

  const runExport = async () => {
    if (clips.length === 0 || exported.state === "running") return;
    setExported({ state: "running" });
    const answer = await dispatchConcatExport(concatPayload(clips, exportFps));
    setExported(
      answer.ok && answer.url
        ? { state: "done", url: answer.url, seconds: answer.seconds, frames: answer.frames }
        : { state: "failed", error: answer.error ?? "the gateway gave no file" }
    );
  };

  return (
    <section
      className={cn("reel", open && "open", className)}
      aria-label="Reel sequencer"
      data-open={open ? "true" : "false"}
    >
      <div className="reel-head">
        <button
          type="button"
          className="reel-toggle"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
          title={open ? "Fold the reel sequencer away" : "Open the reel sequencer"}
        >
          <Film className="size-3.5" aria-hidden="true" />
          <span className="reel-title">Reel Sequencer</span>
          <span className="reel-readout" data-reel-readout>
            {describeReel(clips, exportFps)}
          </span>
          <ChevronDown className={cn("size-3.5 reel-chevron", open && "up")} aria-hidden="true" />
        </button>
        <div className="reel-actions">
          {/* What the join will do with the sound, measured from the files rather than assumed (Z-124). */}
          {clips.length > 0 && (
            <span
              className={cn("reel-audio", `is-${audio.mode}`)}
              data-reel-audio={audio.mode}
              title={audio.detail}
            >
              {audio.label}
            </span>
          )}
          {/* The export rate (Z-033, 24 / 48 / 60 since Z-124): above 30 fps the exporter invents the frames. */}
          <div className="reel-fps" role="radiogroup" aria-label="Export frame rate">
            {REEL_FPS_CHOICES.map((fps) => (
              <button
                key={fps}
                type="button"
                role="radio"
                aria-checked={exportFps === fps}
                className={cn("reel-fps-chip", exportFps === fps && "on")}
                title={
                  interpolatesAt(fps)
                    ? `${fps} fps - the exporter interpolates the frames between (CPU ffmpeg, slower)`
                    : `Export at ${fps} fps, the clips' own rate`
                }
                onClick={() => setExportFps(fps)}
              >
                {fps}
              </button>
            ))}
            <span className="reel-fps-unit">{interpolated ? "fps · interpolated" : "fps"}</span>
          </div>
          {clips.length > 0 && (
            <button type="button" className="reel-clear" onClick={clear} title="Empty the reel">
              Clear
            </button>
          )}
          <button
            type="button"
            className="reel-export"
            onClick={() => void runExport()}
            disabled={clips.length === 0 || exported.state === "running"}
            title={
              clips.length === 0
                ? "Add a clip from the timeline first"
                : `Join ${clips.length} clip${clips.length === 1 ? "" : "s"} into one MP4`
            }
          >
            {exported.state === "running" ? (
              <Loader2 className="size-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Download className="size-3.5" aria-hidden="true" />
            )}
            {exported.state === "running" ? "Joining..." : "Export reel"}
          </button>
        </div>
      </div>

      {open && (
        <div className="reel-body">
          {clips.length === 0 ? (
            <p className="reel-empty">
              No clips yet. Render a clip, then use <strong>Add to reel</strong> on the Stage or on a timeline
              frame to stage it here.
            </p>
          ) : (
            <ol className="reel-track" aria-label="Reel sequence">
              {clips.map((clip, index) => (
                <ReelCard
                  key={clip.id}
                  clip={clip}
                  index={index}
                  last={index === clips.length - 1}
                  wave={waves[clip.id]}
                  onMove={(direction) => moveClip(clip.id, direction)}
                  onRemove={() => removeClip(clip.id)}
                  onTrim={(start, end) => setTrim(clip.id, start, end)}
                />
              ))}
            </ol>
          )}

          {exported.state === "done" && (
            <p className="reel-result" role="status">
              Joined into{" "}
              <a href={exported.url} target="_blank" rel="noreferrer">
                {exported.url.split("/").pop()}
              </a>
              {typeof exported.seconds === "number" ? ` · ${exported.seconds.toFixed(1)}s` : ""}
              {typeof exported.frames === "number" ? ` · ${exported.frames} frames` : ""}
              {audio.mode === "picture_only" ? " · picture only" : ""}
            </p>
          )}
          {exported.state === "failed" && (
            <p className="reel-result failed" role="alert">
              {exported.error}
            </p>
          )}
        </div>
      )}
    </section>
  );
}

interface ReelCardProps {
  clip: ReelClip;
  index: number;
  last: boolean;
  /** The clip's measured audio, once the decode has answered. */
  wave: Waveform | undefined;
  onMove: (direction: -1 | 1) => void;
  onRemove: () => void;
  onTrim: (startFrame: number, endFrame: number) => void;
}

/** How far an arrow key moves a handle: one frame, or ten with Shift. */
const KEY_STEP = { plain: 1, shift: 10 } as const;

function ReelCard({ clip, index, last, wave, onMove, onRemove, onTrim }: ReelCardProps) {
  const frames = clipFrames(clip);
  const seconds = clipSeconds(clip);
  const { startPct, endPct } = trimWindow(clip);
  const barRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState<"in" | "out" | null>(null);
  const trimmed = clip.startFrame !== 0 || clip.endFrame !== clip.frames;
  const peaks = wave !== undefined && wave.state === "audio" ? wave.peaks : [];
  const hasWave = peaks.length > 0;

  /** The frame under a pointer, from the bar's own geometry. */
  const frameAt = (clientX: number): number | null => {
    const rect = barRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return null;
    return frameAtFraction(clip.frames, (clientX - rect.left) / rect.width);
  };

  const startDrag = (which: "in" | "out") => (event: ReactPointerEvent<HTMLElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture?.(event.pointerId);
    setDragging(which);
  };

  const moveDrag = (event: ReactPointerEvent<HTMLElement>) => {
    if (dragging === null) return;
    const frame = frameAt(event.clientX);
    if (frame === null) return;
    if (dragging === "in") onTrim(frame, clip.endFrame);
    else onTrim(clip.startFrame, frame);
  };

  const endDrag = (event: ReactPointerEvent<HTMLElement>) => {
    event.currentTarget.releasePointerCapture?.(event.pointerId);
    setDragging(null);
  };

  const nudge = (which: "in" | "out") => (event: ReactKeyboardEvent<HTMLElement>) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const step = (event.shiftKey ? KEY_STEP.shift : KEY_STEP.plain) * (event.key === "ArrowLeft" ? -1 : 1);
    if (which === "in") onTrim(clip.startFrame + step, clip.endFrame);
    else onTrim(clip.startFrame, clip.endFrame + step);
  };

  return (
    <li className="reel-clip" data-reel-clip={clip.id} data-dragging={dragging ?? undefined}>
      <span className="reel-index">{index + 1}</span>
      <span className="reel-thumb">
        {clip.thumbnailUrl ? (
          <img src={clip.thumbnailUrl} alt="" loading="lazy" />
        ) : (
          <Film className="size-3.5" aria-hidden="true" />
        )}
      </span>
      <span className="reel-meta">
        <span className="reel-prompt" title={clip.prompt}>
          {clip.prompt || "Untitled clip"}
        </span>
        <span className="reel-length" data-reel-length>
          {frames} frames · {seconds.toFixed(1)}s
          {trimmed ? ` · in ${clip.startFrame} out ${clip.endFrame}` : ""}
        </span>
      </span>

      {/* The trim bar: the whole clip is the track, the lit window is what plays, the handles move it. */}
      <div
        className="reel-trimbar"
        ref={barRef}
        data-trim-bar={clip.id}
        data-frames={clip.frames}
        onPointerMove={moveDrag}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        {hasWave ? (
          <svg
            className="reel-wave"
            viewBox={`0 0 ${peaks.length} 100`}
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            {peaks.map((peak, at) => (
              <rect
                key={at}
                x={at}
                y={50 - Math.max(1, peak * 50)}
                width={0.85}
                height={Math.max(1.5, peak * 100)}
              />
            ))}
          </svg>
        ) : (
          <span className="reel-wave-flat" aria-hidden="true" />
        )}
        <span
          className="reel-window"
          style={{ left: `${startPct}%`, width: `${Math.max(0, endPct - startPct)}%` }}
          aria-hidden="true"
        />
        <div
          className="reel-handle in"
          role="slider"
          tabIndex={0}
          aria-label={`Trim in for clip ${index + 1}`}
          aria-valuemin={0}
          aria-valuemax={clip.frames}
          aria-valuenow={clip.startFrame}
          aria-valuetext={`frame ${clip.startFrame} of ${clip.frames}`}
          title={`In: frame ${clip.startFrame} (drag, or arrow keys; Shift for ten)`}
          style={{ left: `${startPct}%` }}
          onPointerDown={startDrag("in")}
          onKeyDown={nudge("in")}
        />
        <div
          className="reel-handle out"
          role="slider"
          tabIndex={0}
          aria-label={`Trim out for clip ${index + 1}`}
          aria-valuemin={0}
          aria-valuemax={clip.frames}
          aria-valuenow={clip.endFrame}
          aria-valuetext={`frame ${clip.endFrame} of ${clip.frames}`}
          title={`Out: frame ${clip.endFrame} (drag, or arrow keys; Shift for ten)`}
          style={{ left: `${endPct}%` }}
          onPointerDown={startDrag("out")}
          onKeyDown={nudge("out")}
        />
      </div>

      <span className="reel-buttons">
        <button
          type="button"
          onClick={() => onMove(-1)}
          disabled={index === 0}
          aria-label={`Move clip ${index + 1} left`}
          title="Move left"
        >
          <ArrowLeft className="size-3.5" />
        </button>
        <button
          type="button"
          onClick={() => onMove(1)}
          disabled={last}
          aria-label={`Move clip ${index + 1} right`}
          title="Move right"
        >
          <ArrowRight className="size-3.5" />
        </button>
        <button
          type="button"
          onClick={onRemove}
          aria-label={`Remove clip ${index + 1}`}
          title="Remove from the reel"
        >
          <Trash2 className="size-3.5" />
        </button>
      </span>
    </li>
  );
}

export default ReelSequencer;
