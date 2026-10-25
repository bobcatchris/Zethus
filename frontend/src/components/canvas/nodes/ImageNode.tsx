import { Copy, Film, ZoomIn } from "lucide-react";
import type { CameraMotion, CanvasNode } from "@/types/canvas";
import { useCanvasStore } from "@/store/useCanvasStore";
import { NodeCard } from "./NodeCard";
import { NodeHeader } from "./NodeHeader";

const UPSCALE_LIMIT = 2048;
const DUPLICATE_OFFSET = 32;

/**
 * Auto Camera PoV Adaptation for image-to-video branching.
 *
 * Portrait stills (9:16) are framed for vertical drift — tilt_down on even
 * seeds, zoom_in on odd; landscape stills (16:9) get a horizontal sweep —
 * pan_right on even seeds, orbit_left on odd. Seed parity keeps the pick
 * deterministic per node instead of changing between renders.
 */
export function defaultCameraMotionFor(node: CanvasNode): CameraMotion {
  if (node.aspectRatio === "9:16") {
    return node.seed % 2 === 0 ? "tilt_down" : "zoom_in";
  }
  if (node.aspectRatio === "16:9") {
    return node.seed % 2 === 0 ? "pan_right" : "orbit_left";
  }
  return "static";
}

/**
 * Still-image node: aspect-preserving preview, resolution tile badge and seed
 * in the header, and the Animate to Video / Upscale / Duplicate action row.
 * Animate branches the still into a video node (positioned to the right,
 * edge-connected, start-frame conditioned) with an aspect-derived camera
 * motion.
 */
export function ImageNode({ node }: { node: CanvasNode }) {
  const selected = useCanvasStore((s) => s.selectedNodeId === node.id);
  const createImageToVideoBranch = useCanvasStore((s) => s.createImageToVideoBranch);
  const addNode = useCanvasStore((s) => s.addNode);
  const updateNode = useCanvasStore((s) => s.updateNode);

  const handleAnimate = () => {
    createImageToVideoBranch(node.id, defaultCameraMotionFor(node));
  };

  const handleUpscale = () => {
    updateNode(node.id, {
      resolution: {
        width: Math.min(UPSCALE_LIMIT, node.resolution.width * 2),
        height: Math.min(UPSCALE_LIMIT, node.resolution.height * 2),
      },
    });
  };

  const handleDuplicate = () => {
    const { id: _id, createdAt: _createdAt, ...draft } = node;
    addNode({
      ...draft,
      x: node.x + DUPLICATE_OFFSET,
      y: node.y + DUPLICATE_OFFSET,
    });
  };

  const iconAction =
    "flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-border bg-secondary/60 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground";

  return (
    <NodeCard node={node} selected={selected}>
      <NodeHeader node={node} />

      <div className="flex min-h-0 flex-1 items-center justify-center bg-[var(--canvas-matte)] p-1.5">
        {node.mediaUrl ? (
          <img
            src={node.mediaUrl}
            alt={node.title}
            draggable={false}
            className="pointer-events-none max-h-full max-w-full object-contain"
            style={{
              aspectRatio: `${node.resolution.width} / ${node.resolution.height}`,
            }}
          />
        ) : (
          <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground/70">
            Empty still
          </span>
        )}
      </div>

      <div className="flex shrink-0 items-center gap-1.5 border-t border-border/60 p-1.5">
        <button
          type="button"
          onClick={handleAnimate}
          className="flex h-7 flex-1 items-center justify-center gap-1.5 rounded-md bg-primary/15 px-2 text-[10px] font-semibold text-primary transition-colors hover:bg-primary/25"
          title="Branch this still into an image-to-video node"
        >
          <Film className="size-3 shrink-0" />
          Animate to Video
        </button>
        <button
          type="button"
          onClick={handleUpscale}
          className={iconAction}
          title="Upscale resolution 2x"
          aria-label="Upscale"
        >
          <ZoomIn className="size-3.5" />
        </button>
        <button
          type="button"
          onClick={handleDuplicate}
          className={iconAction}
          title="Duplicate node"
          aria-label="Duplicate"
        >
          <Copy className="size-3.5" />
        </button>
      </div>
    </NodeCard>
  );
}
