import type { ReactNode } from "react";
import {
  Camera,
  MoveHorizontal,
  MoveVertical,
  Orbit,
  ZoomIn,
} from "lucide-react";
import type { CameraMotion, CanvasNode, NodeStatus } from "@/types/canvas";
import { cn } from "@/lib/utils";

const STATUS_META: Record<NodeStatus, { label: string; dot: string; text: string }> = {
  idle: { label: "Idle", dot: "bg-muted-foreground/50", text: "text-muted-foreground" },
  generating: {
    label: "Generating",
    dot: "bg-telemetry-cyan animate-pulse",
    text: "text-telemetry-cyan",
  },
  completed: {
    label: "Complete",
    dot: "bg-telemetry-emerald",
    text: "text-[var(--hud-safe-text)]",
  },
  error: {
    label: "Error",
    dot: "bg-telemetry-crimson animate-pulse",
    text: "text-[var(--hud-alarm-text)]",
  },
};

const CAMERA_MOTION_META: Record<CameraMotion, { label: string; icon: typeof Camera }> = {
  static: { label: "Static", icon: Camera },
  pan_left: { label: "Pan Left", icon: MoveHorizontal },
  pan_right: { label: "Pan Right", icon: MoveHorizontal },
  tilt_up: { label: "Tilt Up", icon: MoveVertical },
  tilt_down: { label: "Tilt Down", icon: MoveVertical },
  zoom_in: { label: "Zoom In", icon: ZoomIn },
  zoom_out: { label: "Zoom Out", icon: ZoomIn },
  orbit_left: { label: "Orbit Left", icon: Orbit },
  orbit_right: { label: "Orbit Right", icon: Orbit },
};

interface NodeHeaderProps {
  node: CanvasNode;
  /** Extra controls pinned to the right edge of the title row. */
  actions?: ReactNode;
  /** Show the step/time strip; defaults to whenever the node is generating. */
  showProgress?: boolean;
}

/**
 * Compact status bar shared by image and video nodes: status dot, title,
 * camera-motion chip, resolution tile badge ("16:9 832x480"), seed, and the
 * step/iteration strip while a job is running.
 */
export function NodeHeader({ node, actions, showProgress }: NodeHeaderProps) {
  const status = STATUS_META[node.status];
  const camera = node.cameraMotion
    ? CAMERA_MOTION_META[node.cameraMotion]
    : null;
  const CameraIcon = camera?.icon;
  const generating = node.status === "generating";
  const derivedPct =
    node.totalSteps > 0 ? (node.currentStep / node.totalSteps) * 100 : 0;
  const pct = Math.max(node.progressPct, derivedPct);

  return (
    <div className="shrink-0 border-b border-border/60">
      <div className="flex h-8 items-center gap-1.5 px-2">
        <span
          className={cn("size-1.5 shrink-0 rounded-full", status.dot)}
          title={status.label}
        />
        <span
          className="truncate text-[11px] font-medium text-foreground"
          title={node.title}
        >
          {node.title}
        </span>
        {camera !== null && CameraIcon !== undefined && (
          <span
            className="flex shrink-0 items-center gap-1 rounded bg-secondary px-1 py-0.5 text-[9px] font-medium text-muted-foreground"
            title={`Camera motion: ${camera.label}`}
          >
            <CameraIcon className="size-2.5" />
            {camera.label}
          </span>
        )}
        <span className="ml-auto flex shrink-0 items-center gap-1">
          <span className="whitespace-nowrap rounded bg-secondary px-1 py-0.5 font-mono text-[9px] tabular-nums text-muted-foreground">
            {node.aspectRatio} {node.resolution.width}x{node.resolution.height}
          </span>
          <span className="whitespace-nowrap rounded bg-secondary px-1 py-0.5 font-mono text-[9px] tabular-nums text-muted-foreground">
            #{node.seed}
          </span>
          {actions}
        </span>
      </div>

      {(showProgress ?? generating) && (
        <div className="space-y-1 px-2 pb-1.5">
          <div className="flex items-center justify-between font-mono text-[9px] tabular-nums text-muted-foreground">
            <span className={status.text}>
              Step {node.currentStep}/{node.totalSteps}
            </span>
            {node.stepTimeS > 0 && <span>{node.stepTimeS.toFixed(2)} s/it</span>}
          </div>
          <div className="h-0.5 overflow-hidden rounded-full bg-secondary">
            <div
              className="h-full rounded-full bg-telemetry-cyan transition-[width] duration-300"
              style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
            />
          </div>
        </div>
      )}
    </div>
  );
}
