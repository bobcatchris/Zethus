// One-click visual aspect ratio tiles for the Context Dock.
// Each tile draws a proportional wireframe of the frame, the aspect label and
// the exact pixel resolution from the shared canvas contract. Geometry comes
// from ASPECT_RATIO_PRESETS (types/canvas.ts); the tile copy is dock-specific.
import type { AspectRatioConfig, AspectRatioPreset } from "@/types/canvas";
import { ASPECT_RATIO_PRESETS } from "@/types/canvas";
import { cn } from "@/lib/utils";

const TILE_SUBTITLES: Record<AspectRatioPreset, string> = {
  "16:9": "Standard Cinema",
  "9:16": "Mobile / Social",
  "1:1": "Balanced Focus",
  "4:3": "Retro Film",
  "2.39:1": "Widescreen Scope",
};

/** Longest wireframe side in px; the other side scales proportionally. */
const WIREFRAME_MAX_PX = 34;

export interface ResolutionSelectorProps {
  /** Currently active preset (selected node's ratio, or creation default). */
  selected?: AspectRatioPreset;
  /** Fired on tile click — parent routes it to the active node or defaults. */
  onSelect: (preset: AspectRatioConfig) => void;
  className?: string;
}

export function ResolutionSelector({
  selected,
  onSelect,
  className,
}: ResolutionSelectorProps) {
  return (
    <div
      role="radiogroup"
      aria-label="Aspect ratio"
      className={cn("flex items-stretch gap-1.5", className)}
    >
      {ASPECT_RATIO_PRESETS.map((preset) => {
        const isActive = preset.label === selected;
        const scale = WIREFRAME_MAX_PX / Math.max(preset.width, preset.height);
        const boxW = Math.max(6, Math.round(preset.width * scale));
        const boxH = Math.max(6, Math.round(preset.height * scale));
        return (
          <button
            key={preset.label}
            type="button"
            role="radio"
            aria-checked={isActive}
            title={`${preset.label} - ${TILE_SUBTITLES[preset.label]} (${preset.width}x${preset.height})`}
            onClick={() => onSelect(preset)}
            className={cn(
              "flex w-[86px] cursor-pointer flex-col items-center justify-between gap-1.5 rounded-lg border px-1.5 py-2 transition-colors",
              isActive
                ? "border-primary/60 bg-primary/10 text-primary shadow-neon-cyan"
                : "border-white/5 bg-studio-850/80 text-muted-foreground hover:border-primary/40 hover:text-foreground",
            )}
          >
            {/* Proportional frame wireframe */}
            <span
              aria-hidden="true"
              className={cn(
                "rounded-[2px] border-[1.5px] border-current",
                isActive ? "opacity-100" : "opacity-60",
              )}
              style={{ width: boxW, height: boxH }}
            />
            <span className="text-[11px] font-semibold leading-none">
              {preset.label}
            </span>
            <span className="font-mono text-[9px] leading-none opacity-80">
              {preset.width}x{preset.height}
            </span>
            <span className="text-[8px] leading-none opacity-60">
              {TILE_SUBTITLES[preset.label]}
            </span>
          </button>
        );
      })}
    </div>
  );
}
