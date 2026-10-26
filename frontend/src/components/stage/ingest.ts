import {
  newStudioItemId,
  randomSeed,
  useStudioStore,
  type StudioItem,
} from "@/store/useStudioStore";
import { ASPECT_RATIO_PRESETS, type AspectRatioPreset } from "@/types/canvas";

/**
 * Ingestion for the hero Stage: drag-and-drop from Explorer, clipboard paste
 * and the Add photo file picker (the way in on a phone) all funnel through
 * `ingestImage`, which appends a completed image item to the session timeline
 * with a local object-URL preview and selects it so the Stage shows it
 * full-size immediately.
 *
 * Once the decode thread reports the bitmap's natural size, the item's
 * aspect preset is refined to match the source.
 */

/** Mime types accepted from Explorer drops, clipboard paste and the file picker. */
const ACCEPTED_MIME = new Set(["image/png", "image/jpeg", "image/webp"]);
/**
 * The picker's `accept` list. Listing exactly these types (not `image/*`) filters a desktop dialog to
 * them, still offers a phone's camera next to its gallery, and makes iOS hand over a HEIC photo as JPEG.
 */
export const PICKER_ACCEPT = "image/png,image/jpeg,image/webp";
/** Extension fallback for files whose OS mime lookup came back empty. */
const ACCEPTED_EXTENSION = /\.(png|jpe?g|webp)$/i;
/** Longest derived item label before truncation. */
const TITLE_LIMIT = 48;
const DEFAULT_TITLE = "Pasted Image";
/** A phone names a camera shot "image.jpg"; as a label that says nothing. */
const GENERIC_STEM = /^(image|photo)\d*$/i;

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
  if (GENERIC_STEM.test(stem)) return "Photo";
  return stem.length > TITLE_LIMIT ? `${stem.slice(0, TITLE_LIMIT - 3)}...` : stem;
}

/** Refine the item's aspect preset from the decoded bitmap. */
function refineItemFromBitmap(itemId: string, url: string): void {
  const image = new Image();
  image.decoding = "async";
  image.onload = () => {
    const store = useStudioStore.getState();
    if (!store.items.some((i) => i.id === itemId)) return;
    store.updateItem(itemId, {
      aspectRatio: closestAspectPreset(image.naturalWidth, image.naturalHeight),
    });
  };
  image.src = url;
}

/**
 * Append a completed image item for `file` and select it so the Stage and
 * action bar react on the same frame. Returns null when the file is not an
 * accepted image format.
 */
export function ingestImage(file: File): StudioItem | null {
  if (!isAcceptedImageFile(file)) return null;
  const previewUrl = URL.createObjectURL(file);
  const item: StudioItem = {
    id: newStudioItemId(),
    type: "image",
    url: previewUrl,
    thumbnailUrl: previewUrl,
    prompt: titleFromFileName(file.name),
    seed: randomSeed(),
    aspectRatio: "1:1",
    status: "completed",
  };
  const store = useStudioStore.getState();
  store.addItem(item);
  refineItemFromBitmap(item.id, previewUrl);
  return item;
}

/** Ingest a batch in listing order; each accepted file appends + selects. */
export function ingestImageBatch(files: ReadonlyArray<File>): StudioItem[] {
  return files
    .map((file) => ingestImage(file))
    .filter((item): item is StudioItem => item !== null);
}
