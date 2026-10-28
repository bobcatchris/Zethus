/**
 * Reel sequencer (BOARD Z-029): a collapsible tray under the timeline where the session's clips are put in order,
 * trimmed, and joined into one MP4.
 *
 * It is a view over `useReelStore` and `lib/reel.ts`: the store holds the cut, the library decides every number
 * the tray prints and the payload it sends, so the readout and the export can never disagree. Adding is per
 * shot ("Add to reel" on the Stage's clip actions and on each timeline frame), and the tray itself is the only
 * place the order and the trims are changed.
 */
import { useState } from "react";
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
  REEL_FPS_CHOICES, clipFrames, clipSeconds, concatPayload, describeReel, interpolatesAt,
  type ReelClip,
} from "@/lib/reel";
import { dispatchConcatExport } from "@/lib/gateway";
import { useReelStore } from "@/store/useReelStore";

type ExportPhase =
  | { state: "idle" }
  | { state: "running" }
  | { state: "done"; url: string; seconds?: number; frames?: number }
  | { state: "failed"; error: string };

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
          {/* The export rate (Z-033): 60 asks the exporter to invent the frames between the clip's own. */}
          <div className="reel-fps" role="radiogroup" aria-label="Export frame rate">
            {REEL_FPS_CHOICES.map((fps) => (
              <button
                key={fps}
                type="button"
                role="radio"
                aria-checked={exportFps === fps}
                className={cn("reel-fps-chip", exportFps === fps && "on")}
                title={
                  fps === 60
                    ? "60 fps - the exporter interpolates the frames between (CPU ffmpeg, slower)"
                    : `Export at ${fps} fps`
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
  onMove: (direction: -1 | 1) => void;
  onRemove: () => void;
  onTrim: (startFrame: number, endFrame: number) => void;
}

function ReelCard({ clip, index, last, onMove, onRemove, onTrim }: ReelCardProps) {
  const frames = clipFrames(clip);
  const seconds = clipSeconds(clip);
  return (
    <li className="reel-clip" data-reel-clip={clip.id}>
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
          {clip.startFrame !== 0 || clip.endFrame !== clip.frames ? " (trimmed)" : ""}
        </span>
      </span>
      <span className="reel-trim">
        <label>
          <span>in</span>
          <input
            type="number"
            min={0}
            max={clip.endFrame - 1}
            value={clip.startFrame}
            aria-label={`Trim in for clip ${index + 1}`}
            onChange={(e) => onTrim(Number(e.target.value), clip.endFrame)}
          />
        </label>
        <label>
          <span>out</span>
          <input
            type="number"
            min={clip.startFrame + 1}
            max={clip.frames}
            value={clip.endFrame}
            aria-label={`Trim out for clip ${index + 1}`}
            onChange={(e) => onTrim(clip.startFrame, Number(e.target.value))}
          />
        </label>
      </span>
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
