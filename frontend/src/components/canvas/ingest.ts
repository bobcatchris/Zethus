import { useCanvasStore, NODE_DEFAULT_SIZE } from "@/store/useCanvasStore";
import {
  ASPECT_RATIO_PRESETS,
  type AspectRatioPreset,
  type CanvasNode,
} from "@/types/canvas";

/**
 * Desktop ingestion for the spatial canvas: drag-and-drop from Explorer and
 * clipboard paste both funnel through `ingestImageAt`, which mints a
 * completed image node at a world position with a local object-URL preview.
 *
 * The card is created immediately with the default footprint so the canvas
 * reacts on the same frame; once the decode thread reports the bitmap's
 * natural size the node's resolution, aspect preset, and card box are
 * refined to match the source (clamped so a 4K still never covers the
 * stage, floored so a 64 px icon never collapses the card).
 */

/** Mime types accepted from Explorer drops and clipboard paste. */
const ACCEPTED_MIME = new Set(["image/png", "image/jpeg", "image/webp"]);
/** Extension fallback for files whose OS mime lookup came back empty. */
const ACCEPTED_EXTENSION = /\.(png|jpe?g|webp)$/i;
/** Upper bound (world units) for the longest edge of an ingested card. */
const MAX_INGEST_EDGE = 320;
/** Floor (world units) so tiny sources never collapse the card. */
const MIN_INGEST_EDGE = 160;
/** Longest derived node title before truncation. */
const TITLE_LIMIT = 48;
const DEFAULT_TITLE = "Pasted Image";

/** Stagger (world units) between cards created in one multi-file ingest. */
export const INGEST_CASCADE = 28;

export function isAcceptedImageFile(file: File): boolean {
  return ACCEPTED_MIME.has(file.type) || ACCEPTED_EXTENSION.test(file.name);
}

/** True when a live drag payload carries files (only `types` is readable mid-drag). */
export function dragHasFiles(dataTransfer: DataTransfer | null): boolean {
  return (
    dataTransfer !== null && Array.from(dataTransfer.types).includes("Files")
  );
}

/**
 * Nearest supported aspect preset by log-ratio distance — a 1920x1080 drop
 * snaps to 16:9, a phone screenshot to 9:16, without inventing new presets.
 */
export function closestAspectPreset(width: number, height: number): AspectRatioPreset {
  const ratio = width / Math.max(1, height);
  let best = ASPECT_RATIO_PRESETS[0];
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const preset of ASPECT_RATIO_PRESETS) {
    const distance = Math.abs(Math.log(ratio / (preset.width / preset.height)));
    if (distance < bestDistance) {
      bestDistance = distance;
      best = preset;
    }
  }
  return best.label;
}

function titleFromFileName(name: string): string {
  const stem = name.replace(/\.[^.]+$/, "").trim();
  if (stem.length === 0) return DEFAULT_TITLE;
  return stem.length > TITLE_LIMIT ? `${stem.slice(0, TITLE_LIMIT - 3)}...` : stem;
}

/** Refine the node's resolution, aspect preset, and card box from the bitmap. */
function refineNodeFromBitmap(nodeId: string, url: string): void {
  const image = new Image();
  image.decoding = "async";
  image.onload = () => {
    const store = useCanvasStore.getState();
    const node = store.nodes.find((n) => n.id === nodeId);
    if (!node) return;
    const width = image.naturalWidth || node.resolution.width;
    const height = image.naturalHeight || node.resolution.height;
    const scale = Math.min(1, MAX_INGEST_EDGE / Math.max(width, height));
    store.updateNode(nodeId, {
      aspectRatio: closestAspectPreset(width, height),
      resolution: { width, height },
      width: Math.max(MIN_INGEST_EDGE, Math.round(width * scale)),
      height: Math.max(MIN_INGEST_EDGE, Math.round(height * scale)),
    });
  };
  image.src = url;
}

/**
 * Mint a completed image node for `file` with its top-left at the given
 * world position (callers pre-center the default footprint on the cursor)
 * and select it so the ContextDock morphs to image tools immediately.
 * Returns null when the file is not an accepted image format.
 */
export function ingestImageAt(file: File, worldX: number, worldY: number): CanvasNode | null {
  if (!isAcceptedImageFile(file)) return null;
  const previewUrl = URL.createObjectURL(file);
  const node = useCanvasStore.getState().addNode({
    type: "image",
    x: worldX,
    y: worldY,
    title: titleFromFileName(file.name),
    status: "completed",
    progressPct: 100,
    mediaUrl: previewUrl,
  });
  useCanvasStore.getState().selectNode(node.id);
  refineNodeFromBitmap(node.id, previewUrl);
  return node;
}

/** Half-extents of the default image card, for centering on a cursor point. */
export const IMAGE_CARD_HALF = {
  width: NODE_DEFAULT_SIZE.image.width / 2,
  height: NODE_DEFAULT_SIZE.image.height / 2,
};

/**
 * Ingest a batch centered on one world point, cascading extras down-right so
 * simultaneous drops stay distinguishable. Returns the created nodes.
 */
export function ingestImageBatch(files: ReadonlyArray<File>, centerX: number, centerY: number): CanvasNode[] {
  const created: CanvasNode[] = [];
  files.forEach((file, index) => {
    const node = ingestImageAt(
      file,
      centerX - IMAGE_CARD_HALF.width + index * INGEST_CASCADE,
      centerY - IMAGE_CARD_HALF.height + index * INGEST_CASCADE,
    );
    if (node) created.push(node);
  });
  return created;
}
