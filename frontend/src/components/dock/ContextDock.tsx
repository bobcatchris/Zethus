// Context-aware bottom dock shell.
//
// The dock morphs to match the canvas selection:
// - Video node selected -> VideoPlaybackDock (transport, 0-124 scrubber, waveform)
// - Image node selected -> ImageToolsDock (Animate to Video, aspect, motion)
// - No selection        -> master prompt well (Generate via Ctrl+Enter, Library)
//
// Fully controlled and store-agnostic: the shell routes node mutations and
// transport upward so the future canvas store stays the single owner of state.
import { ArrowUpRight, Bookmark } from "lucide-react";
import { ImageToolsDock } from "./ImageToolsDock";
import { VideoPlaybackDock } from "./VideoPlaybackDock";
import type {
  AspectRatioConfig,
  CameraMotion,
  CanvasNode,
} from "@/types/canvas";
import { cn } from "@/lib/utils";

export interface ContextDockProps {
  /** Currently selected canvas node; null shows the master prompt well. */
  selectedNode: CanvasNode | null;

  // --- Case C: master prompt well ---
  prompt: string;
  onPromptChange: (prompt: string) => void;
  onGenerate: (prompt: string) => void;
  onOpenLibrary: () => void;

  // --- Node mutation routing (Cases A/B) ---
  onNodeAspectChange?: (nodeId: string, preset: AspectRatioConfig) => void;
  onNodeCameraMotionChange?: (nodeId: string, motion: CameraMotion) => void;
  onAnimateToVideo?: (node: CanvasNode) => void;

  // --- Case A transport passthrough ---
  frameCount?: number;
  fps?: number;
  currentFrame?: number;
  onFrameChange?: (frame: number) => void;

  /** Hide without unmounting (Cinema Zen Mode). */
  hidden?: boolean;
  className?: string;
}

export function ContextDock({
  selectedNode,
  prompt,
  onPromptChange,
  onGenerate,
  onOpenLibrary,
  onNodeAspectChange,
  onNodeCameraMotionChange,
  onAnimateToVideo,
  frameCount,
  fps,
  currentFrame,
  onFrameChange,
  hidden = false,
  className,
}: ContextDockProps) {
  const generate = () => {
    if (prompt.trim()) onGenerate(prompt);
  };

  const handlePromptKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      generate();
    }
  };

  const autoGrow = (e: React.FormEvent<HTMLTextAreaElement>) => {
    const el = e.currentTarget;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 128)}px`;
  };

  return (
    <div
      className={cn(
        "fixed bottom-6 left-1/2 z-50 w-full max-w-4xl -translate-x-1/2 select-none px-4 transition-all duration-300",
        hidden ? "pointer-events-none translate-y-8 opacity-0" : "opacity-100",
        className,
      )}
    >
      <div className="relative flex flex-col gap-2.5 rounded-2xl border border-white/10 bg-studio-900/80 p-3 shadow-2xl backdrop-blur-xl transition-all focus-within:border-primary/50">
        {/* Context tag — what the dock is currently bound to */}
        <span className="absolute -top-2 left-4 rounded-full border border-border/70 bg-studio-900 px-2 py-0.5 font-mono text-[8px] uppercase tracking-widest text-muted-foreground">
          {selectedNode
            ? `${selectedNode.type === "video" ? "Video" : "Image"} Node`
            : "Prompt"}
        </span>

        {selectedNode?.type === "video" ? (
          // Case A: video node selected
          <VideoPlaybackDock
            node={selectedNode}
            frameCount={frameCount}
            fps={fps}
            currentFrame={currentFrame}
            onFrameChange={onFrameChange}
          />
        ) : selectedNode?.type === "image" ? (
          // Case B: image node selected
          <ImageToolsDock
            node={selectedNode}
            onAnimateToVideo={(node) => onAnimateToVideo?.(node)}
            onAspectChange={onNodeAspectChange}
            onCameraMotionChange={onNodeCameraMotionChange}
          />
        ) : (
          // Case C: no selection — master prompt well
          <div className="flex items-center gap-3">
            <textarea
              value={prompt}
              onChange={(e) => onPromptChange(e.target.value)}
              onInput={autoGrow}
              onKeyDown={handlePromptKeyDown}
              placeholder="Describe your scene in cinematic detail... (Ctrl + Enter to create)"
              rows={1}
              aria-label="Master prompt"
              className="max-h-32 flex-1 resize-none border-0 bg-transparent py-2.5 text-sm text-foreground outline-none placeholder:text-muted-foreground/60 focus:ring-0"
            />
            <button
              type="button"
              onClick={onOpenLibrary}
              title="Open Prompt Library"
              className="flex h-11 shrink-0 cursor-pointer items-center gap-1.5 rounded-xl border border-white/10 bg-studio-850/80 px-3 text-xs font-medium text-muted-foreground transition-colors hover:border-primary/50 hover:text-foreground"
            >
              <Bookmark className="h-3.5 w-3.5" />
              Library
            </button>
            <button
              type="button"
              onClick={generate}
              disabled={!prompt.trim()}
              title="Generate (Ctrl + Enter)"
              className="flex h-11 shrink-0 cursor-pointer items-center gap-2 rounded-xl bg-primary px-5 font-semibold tracking-wide text-primary-foreground shadow-neon-cyan transition-all hover:bg-primary/90 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <span className="text-xs">Generate</span>
              <ArrowUpRight className="h-4 w-4" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
