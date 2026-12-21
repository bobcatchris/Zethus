// Z-646 Continue Video (M458, msg-472 placement): the Animate deck's continue choice, beside the conditioning rack.
// The source is an upload, the last output video, or a video path (a Reel clip's URL counts), with the truncate field.
// The refusals are the gateway's own (`continuationRefusal`), shown before a run is sent.
import { useRef } from "react";
import { useReelStore } from "@/store/useReelStore";
import { useContinuationStore } from "@/store/useContinuationStore";
import { continuationRefusal, continueWired } from "@/lib/continuation";
import { cn } from "@/lib/utils";
import { routeIsCore, workerRunNote } from "@/lib/routeLimits";
import type { ModelRoute } from "@/types/zethus";

interface ContinuePanelProps {
  /** The engine family the run lands on (the selected checkpoint's). */
  family: string | null;
  /** True when the run carries a first frame (a start image), which H3 refuses beside a continuation. */
  hasStartImage: boolean;
  /** The selected checkpoint's route: on a core route the gateway refuses a continue video, and the panel's note says so. */
  route?: Pick<ModelRoute, "mode"> | null;
}

/** Read a file as a data URL (the gateway takes base64 or a data URL). */
function readAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("could not read the video"));
    reader.readAsDataURL(file);
  });
}

const SOURCES: ReadonlyArray<{ id: "none" | "upload" | "last" | "path"; label: string }> = [
  { id: "none", label: "None" },
  { id: "upload", label: "Upload" },
  { id: "last", label: "Last output" },
  { id: "path", label: "Path or reel" },
];

export function ContinuePanel({ family, hasStartImage, route = null }: ContinuePanelProps) {
  const choice = useContinuationStore();
  const clips = useReelStore((s) => s.clips);
  const fileRef = useRef<HTMLInputElement>(null);

  const refusal = continuationRefusal(choice, family, hasStartImage);
  const wired = continueWired(family);
  // A continue video is never taken by the native core: on a core route the gateway refuses the job, and the note says so.
  const continueOnWorker = choice.source !== "none" && wired && routeIsCore(route);

  const pick = (id: "none" | "upload" | "last" | "path") => {
    if (id === "upload") {
      fileRef.current?.click();
      return;
    }
    choice.setSource(id);
  };

  const onFile = async (file: File | undefined) => {
    if (!file) return;
    choice.setUpload(await readAsDataUrl(file), file.name);
  };

  return (
    <section className="deck-sec" aria-label="Continue video">
      <div className="deck-label">
        <span>Continue video</span>
      </div>
      <div role="radiogroup" aria-label="Continuation source" className="flex flex-wrap gap-1">
        {SOURCES.map((s) => {
          const active = choice.source === s.id;
          return (
            <button
              key={s.id}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => pick(s.id)}
              className={cn(
                "rounded border px-2 py-0.5 text-[10px]",
                active ? "border-primary/60 bg-primary/25" : "border-border bg-secondary",
              )}
            >
              {s.label}
            </button>
          );
        })}
      </div>
      <input
        ref={fileRef}
        type="file"
        accept="video/*"
        className="hidden"
        aria-label="Video to continue"
        onChange={(e) => {
          void onFile(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      {choice.source === "upload" && choice.uploadName && (
        <p className="deck-note">Continuing {choice.uploadName}.</p>
      )}
      {choice.source === "path" && (
        <div className="flex flex-col gap-1">
          <input
            aria-label="Continuation video path"
            className="rounded border border-border bg-secondary px-2 py-1 text-[11px]"
            placeholder="/outputs/videos/…"
            value={choice.videoPath ?? ""}
            onChange={(e) => choice.setVideoPath(e.target.value)}
          />
          {clips.length > 0 && (
            <select
              aria-label="Reel clip to continue"
              className="rounded border border-border bg-secondary px-2 py-1 text-[11px]"
              value=""
              onChange={(e) => {
                const clip = clips.find((c) => c.id === e.target.value);
                if (clip) choice.setVideoPath(clip.url);
              }}
            >
              <option value="">Take a clip from the reel…</option>
              {clips.map((c, i) => (
                <option key={c.id} value={c.id}>
                  Reel clip {i + 1}
                </option>
              ))}
            </select>
          )}
        </div>
      )}
      {choice.source !== "none" && (
        <label className="flex items-center gap-2 text-[11px]">
          <span>Truncate frames</span>
          <input
            type="number"
            aria-label="Continue truncate"
            className="w-20 rounded border border-border bg-secondary px-1 py-0.5"
            value={choice.truncate ?? 0}
            onChange={(e) => choice.setTruncate(Number(e.target.value))}
          />
          <span className="deck-note">+N keeps the first N frames, -N drops the last N, 0 keeps all</span>
        </label>
      )}
      {choice.source !== "none" && !wired && (
        <p className="deck-note">This family has no continuation leg yet; Continue Video runs on the H3 and LTX families.</p>
      )}
      {continueOnWorker && (
        <p className="deck-note" data-continue-worker-note>
          {workerRunNote("the native core does not take a continuation video")}
        </p>
      )}
      {refusal && choice.source !== "none" && wired && (
        <p role="alert" className="deck-note">{refusal}</p>
      )}
    </section>
  );
}
