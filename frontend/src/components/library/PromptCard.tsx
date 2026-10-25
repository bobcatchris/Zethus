import { Bookmark, Clapperboard, Trash2, CornerDownLeft } from "lucide-react";
import type { CameraMotion, SavedPrompt } from "@/types/canvas";
import { cn } from "@/lib/utils";

/** Display labels for edge/node camera motions (shared vocabulary). */
export const CAMERA_MOTION_LABELS: Record<CameraMotion, string> = {
  static: "Static",
  pan_left: "Pan Left",
  pan_right: "Pan Right",
  tilt_up: "Tilt Up",
  tilt_down: "Tilt Down",
  zoom_in: "Zoom In",
  zoom_out: "Zoom Out",
  orbit_left: "Orbit Left",
  orbit_right: "Orbit Right",
};

interface PromptCardProps {
  prompt: SavedPrompt;
  /** Whether "Apply to Selection" is available (a canvas node is selected). */
  canApply: boolean;
  /** Marks the prompt currently loaded on the selected node, if any. */
  isApplied?: boolean;
  onApply: (prompt: SavedPrompt) => void;
  onToggleBookmark: (id: string) => void;
  onDelete: (id: string) => void;
}

export function PromptCard({
  prompt,
  canApply,
  isApplied = false,
  onApply,
  onToggleBookmark,
  onDelete,
}: PromptCardProps) {
  return (
    <div
      className={cn(
        "flex flex-col gap-2.5 rounded-xl border bg-card/80 p-3 transition-colors",
        isApplied
          ? "border-primary/50 shadow-neon-cyan"
          : "border-border hover:border-primary/30"
      )}
    >
      {/* Title row */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="truncate text-[13px] font-semibold text-foreground">
            {prompt.title}
          </h3>
          <div className="mt-0.5 flex flex-wrap items-center gap-1 font-mono text-[9px] text-muted-foreground">
            <span className="rounded border border-border bg-secondary/60 px-1 py-px">
              {prompt.aspectRatio}
            </span>
            {prompt.cameraMotion && (
              <span className="flex items-center gap-0.5 rounded border border-border bg-secondary/60 px-1 py-px">
                <Clapperboard className="h-2.5 w-2.5" />
                {CAMERA_MOTION_LABELS[prompt.cameraMotion]}
              </span>
            )}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-0.5">
          <button
            onClick={() => onToggleBookmark(prompt.id)}
            title={
              prompt.isBookmarked ? "Remove bookmark" : "Bookmark this prompt"
            }
            className={cn(
              "cursor-pointer rounded p-1 transition-colors",
              prompt.isBookmarked
                ? "text-amber-400 hover:text-amber-300"
                : "text-muted-foreground/60 hover:text-foreground"
            )}
          >
            <Bookmark
              className="h-3.5 w-3.5"
              fill={prompt.isBookmarked ? "currentColor" : "none"}
            />
          </button>
          <button
            onClick={() => onDelete(prompt.id)}
            title="Delete prompt"
            className="cursor-pointer rounded p-1 text-muted-foreground/60 transition-colors hover:text-destructive"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Prompt body */}
      <p className="line-clamp-2 text-[11px] leading-relaxed text-muted-foreground">
        {prompt.prompt}
      </p>

      {/* Tags */}
      {prompt.tags.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {prompt.tags.map((tag) => (
            <span
              key={tag}
              className="rounded-full border border-border/70 bg-secondary/50 px-1.5 py-px text-[9px] font-medium text-muted-foreground"
            >
              {tag}
            </span>
          ))}
        </div>
      )}

      {/* Actions */}
      <button
        onClick={() => onApply(prompt)}
        disabled={!canApply}
        title={
          canApply
            ? "Load this prompt into the selected canvas node"
            : "Select a canvas node first"
        }
        className={cn(
          "mt-auto flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-[10px] font-semibold tracking-wide transition-colors",
          canApply
            ? "cursor-pointer border-primary/40 bg-primary/10 text-primary hover:bg-primary/20"
            : "cursor-not-allowed border-border bg-secondary/40 text-muted-foreground/50"
        )}
      >
        <CornerDownLeft className="h-3 w-3" />
        {isApplied ? "APPLIED TO SELECTION" : "APPLY TO SELECTION"}
      </button>
    </div>
  );
}
