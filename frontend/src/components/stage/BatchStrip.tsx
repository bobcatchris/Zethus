/**
 * The batch strip (Z-381): what the Studio is running through a manifest, and where it is.
 *
 * A batch is a queue over the single-job door, so the stage has to say what the queue is doing while one shot
 * renders: the position ("Shot 3 of 12"), how many shots are waiting, the next prompts by their first words, and
 * the sentence the batch stopped with - the guard's own words when the GPU was the reason (Z-307).
 *
 * It renders nothing when there is no batch, so the ordinary single-shot stage is unchanged.
 */

import { Layers, X } from "lucide-react";
import { batchPositionLabel } from "@/lib/batchManifest";
import { useStudioStore } from "@/store/useStudioStore";
import { cn } from "@/lib/utils";

/** The first words of a prompt, so three waiting shots fit on one line. */
function preview(prompt: string): string {
  const flat = prompt.replace(/\s+/g, " ").trim();
  return flat.length > 48 ? `${flat.slice(0, 45)}…` : flat;
}

export function BatchStrip({ className }: { className?: string }) {
  const batch = useStudioStore((s) => s.batch);
  const clearBatch = useStudioStore((s) => s.clearBatch);
  if (batch === null) return null;

  const waiting = Math.max(0, batch.total - batch.index);
  const next = batch.shots.slice(batch.index, batch.index + 3).map((shot) => shot.prompt);
  const stopped = batch.sentence !== null;

  return (
    <div
      data-batch-strip=""
      data-batch-position={`${batch.index}|${batch.total}`}
      role="status"
      aria-live="polite"
      className={cn(
        "flex items-center gap-2 rounded-md border px-2.5 py-1.5 font-mono text-[10px]",
        stopped
          ? "border-[var(--hud-alarm-border)] bg-[var(--hud-alarm-bg)] text-[var(--hud-alarm-text)]"
          : "border-border bg-card/80 text-muted-foreground",
        className
      )}
    >
      <Layers className="h-3 w-3 shrink-0" aria-hidden="true" />
      <span className="font-semibold text-foreground">{batchPositionLabel(batch.index, batch.total)}</span>
      {stopped ? (
        <span className="min-w-0 flex-1 truncate" title={batch.sentence ?? ""}>
          {batch.sentence}
        </span>
      ) : (
        <>
          <span className="shrink-0">{waiting === 0 ? "last shot" : `${waiting} waiting`}</span>
          {next.length > 0 && (
            <span className="flex min-w-0 flex-1 items-center gap-1 overflow-hidden">
              {next.map((prompt, i) => (
                <span key={i} className="truncate rounded bg-secondary/70 px-1 py-0.5" title={prompt}>
                  {preview(prompt)}
                </span>
              ))}
            </span>
          )}
        </>
      )}
      <button
        type="button"
        onClick={clearBatch}
        title={stopped ? "Dismiss this batch" : "Hide this batch's strip (the queue keeps running)"}
        className="ml-auto shrink-0 rounded p-0.5 hover:bg-secondary"
      >
        <X className="h-3 w-3" aria-hidden="true" />
      </button>
    </div>
  );
}

export default BatchStrip;
