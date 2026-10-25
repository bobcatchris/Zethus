import { memo, useMemo } from "react";
import type { CanvasEdge, CanvasNode, CameraMotion } from "@/types/canvas";

/**
 * Bezier connection layer of the spatial canvas.
 *
 * Edges are drawn in world coordinates inside the transformed layer, anchored
 * to the right-center of the source node and the left-center of the target —
 * the reading direction of an image-to-video branch graph. The cubic control
 * points extend horizontally by half the node gap (minimum 48 world units) so
 * short and long branches get the same gentle S-curve with no kinks when a
 * target sits above or below its source.
 *
 * Image-to-video branches additionally carry their camera motion label at the
 * bezier's parametric midpoint. Labels are counter-scaled by 1/zoom so they
 * read at a constant screen size no matter how far the viewport is zoomed.
 */

/** Minimum horizontal control-point offset (world units). */
const MIN_CONTROL_OFFSET = 48;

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

interface BezierPath {
  d: string;
  midX: number;
  midY: number;
}

/** Cubic bezier from source right-center to target left-center + its midpoint. */
function buildPath(source: CanvasNode, target: CanvasNode): BezierPath {
  const x1 = source.x + source.width;
  const y1 = source.y + source.height / 2;
  const x2 = target.x;
  const y2 = target.y + target.height / 2;
  const offset = Math.max(MIN_CONTROL_OFFSET, Math.abs(x2 - x1) / 2);
  const c1x = x1 + offset;
  const c2x = x2 - offset;

  // Parametric midpoint of a cubic bezier with P0=(x1,y1), C1, C2, P3.
  const midX = 0.125 * x1 + 0.375 * c1x + 0.375 * c2x + 0.125 * x2;
  const midY = 0.125 * y1 + 0.375 * y1 + 0.375 * y2 + 0.125 * y2;

  return {
    d: `M ${x1} ${y1} C ${c1x} ${y1}, ${c2x} ${y2}, ${x2} ${y2}`,
    midX,
    midY,
  };
}

interface ConnectionLinesProps {
  nodes: CanvasNode[];
  edges: CanvasEdge[];
  /** Current zoom, used to counter-scale labels to a constant screen size. */
  zoom: number;
  /** Node whose edges render highlighted (the selected node's branch). */
  activeNodeId?: string | null;
}

export const ConnectionLines = memo(function ConnectionLines({
  nodes,
  edges,
  zoom,
  activeNodeId = null,
}: ConnectionLinesProps) {
  const nodeById = useMemo(() => {
    const map = new Map<string, CanvasNode>();
    for (const node of nodes) map.set(node.id, node);
    return map;
  }, [nodes]);

  const rendered = useMemo(() => {
    return edges.flatMap((edge) => {
      const source = nodeById.get(edge.sourceNodeId);
      const target = nodeById.get(edge.targetNodeId);
      if (!source || !target) return [];
      // Only image-to-video branches carry a camera motion label.
      const isImageToVideo = source.type === "image" && target.type === "video";
      const label = isImageToVideo && edge.cameraMotion !== "static"
        ? CAMERA_MOTION_LABELS[edge.cameraMotion]
        : null;
      return [{ edge, path: buildPath(source, target), label }];
    });
  }, [edges, nodeById]);

  const invZoom = 1 / zoom;
  // Label band metrics are screen-constant: the <g> counter-scales by 1/zoom,
  // so these pixel values hold at any viewport zoom.
  const LABEL_CHAR_PX = 6.6;
  const LABEL_PAD_X = 8;
  const LABEL_HEIGHT = 22;

  return (
    <svg
      aria-hidden="true"
      className="pointer-events-none absolute left-0 top-0 overflow-visible"
      width={1}
      height={1}
      viewBox="0 0 1 1"
    >
      {rendered.map(({ edge, path }) => {
        const active =
          activeNodeId !== null &&
          (edge.sourceNodeId === activeNodeId || edge.targetNodeId === activeNodeId);
        return (
          <path
            key={edge.id}
            d={path.d}
            fill="none"
            stroke={active ? "var(--studio-700)" : "var(--studio-800)"}
            strokeWidth={active ? 2.5 * invZoom : 1.75 * invZoom}
            strokeLinecap="round"
          />
        );
      })}
      {rendered.map(({ edge, path, label }) =>
        label ? (
          <g
            key={`${edge.id}-label`}
            transform={`translate(${path.midX} ${path.midY}) scale(${invZoom})`}
          >
            <rect
              x={-(label.length * LABEL_CHAR_PX + LABEL_PAD_X)}
              y={-LABEL_HEIGHT / 2}
              width={label.length * LABEL_CHAR_PX + LABEL_PAD_X * 2}
              height={LABEL_HEIGHT}
              rx={LABEL_HEIGHT / 2}
              fill="var(--background)"
              stroke="var(--studio-800)"
              strokeWidth={1}
            />
            <text
              x={0}
              y={0}
              textAnchor="middle"
              dominantBaseline="central"
              fill="var(--foreground)"
              fontSize={11}
              fontFamily="var(--font-sans, sans-serif)"
              fontWeight={500}
              style={{ userSelect: "none" }}
            >
              {label}
            </text>
          </g>
        ) : null,
      )}
    </svg>
  );
});
