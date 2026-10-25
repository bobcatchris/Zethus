// Tools dock for a selected image node: "Animate to Video" trigger, 1-click
// aspect transform tiles, and camera motion direction pills (vocabulary from
// the shared CameraMotion contract in types/canvas.ts).
import type { ComponentType } from "react";
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Camera,
  Film,
  Image as ImageIcon,
  MoveRight,
  RotateCcw,
  RotateCw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { ResolutionSelector } from "./ResolutionSelector";
import type { AspectRatioConfig, CameraMotion, CanvasNode } from "@/types/canvas";
import { cn } from "@/lib/utils";

interface MotionPillDef {
  id: CameraMotion;
  label: string;
  icon: ComponentType<{ className?: string }>;
}

const MOTION_PILLS: MotionPillDef[] = [
  { id: "static", label: "Static", icon: Camera },
  { id: "pan_left", label: "Pan Left", icon: ArrowLeft },
  { id: "pan_right", label: "Pan Right", icon: ArrowRight },
  { id: "tilt_up", label: "Tilt Up", icon: ArrowUp },
  { id: "tilt_down", label: "Tilt Down", icon: ArrowDown },
  { id: "zoom_in", label: "Zoom In", icon: ZoomIn },
  { id: "zoom_out", label: "Zoom Out", icon: ZoomOut },
  { id: "orbit_left", label: "Orbit Left", icon: RotateCcw },
  { id: "orbit_right", label: "Orbit Right", icon: RotateCw },
];

export interface ImageToolsDockProps {
  node: CanvasNode;
  /** "Animate to Video" — spawn a video node driven by this image. */
  onAnimateToVideo: (node: CanvasNode) => void;
  /** Aspect transform: retarget the node's ratio + resolution in one click. */
  onAspectChange?: (nodeId: string, preset: AspectRatioConfig) => void;
  onCameraMotionChange?: (nodeId: string, motion: CameraMotion) => void;
  className?: string;
}

export function ImageToolsDock({
  node,
  onAnimateToVideo,
  onAspectChange,
  onCameraMotionChange,
  className,
}: ImageToolsDockProps) {
  return (
    <div className={className}>
      <div className="mb-1.5 flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <ImageIcon className="h-3.5 w-3.5 shrink-0 text-primary" />
          <span className="truncate text-xs font-medium text-foreground">
            {node.title}
          </span>
          <span className="shrink-0 rounded border border-border/60 bg-secondary/60 px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-muted-foreground">
            Image Node
          </span>
        </div>
        <button
          type="button"
          onClick={() => onAnimateToVideo(node)}
          title="Animate this image into a video node"
          className="flex shrink-0 cursor-pointer items-center gap-1.5 rounded-lg bg-primary px-3 py-1.5 text-[11px] font-semibold tracking-wide text-primary-foreground shadow-neon-cyan transition-all hover:bg-primary/90"
        >
          <Film className="h-3.5 w-3.5" />
          Animate to Video
          <MoveRight className="h-3 w-3 opacity-70" />
        </button>
      </div>

      {/* Aspect transform */}
      <div className="mb-1.5 flex items-center gap-2">
        <span className="text-[9px] font-semibold uppercase tracking-widest text-muted-foreground">
          Aspect
        </span>
        <span className="h-px flex-1 bg-border/60" />
      </div>
      <ResolutionSelector
        selected={node.aspectRatio}
        onSelect={(preset) => onAspectChange?.(node.id, preset)}
      />

      {/* Camera motion direction */}
      <div className="mb-1.5 mt-2.5 flex items-center gap-2">
        <span className="text-[9px] font-semibold uppercase tracking-widest text-muted-foreground">
          Camera Motion
        </span>
        <span className="h-px flex-1 bg-border/60" />
      </div>
      <div className="flex flex-wrap gap-1">
        {MOTION_PILLS.map((pill) => {
          const isActive = node.cameraMotion === pill.id;
          const Icon = pill.icon;
          return (
            <button
              key={pill.id}
              type="button"
              aria-pressed={isActive}
              title={`Camera motion: ${pill.label}`}
              onClick={() => onCameraMotionChange?.(node.id, pill.id)}
              className={cn(
                "flex cursor-pointer items-center gap-1 rounded-full border px-2 py-1 font-mono text-[10px] transition-colors",
                isActive
                  ? "border-primary/60 bg-primary/10 text-primary"
                  : "border-white/5 bg-studio-850/80 text-muted-foreground hover:border-primary/40 hover:text-foreground",
              )}
            >
              <Icon className="h-3 w-3" />
              {pill.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
