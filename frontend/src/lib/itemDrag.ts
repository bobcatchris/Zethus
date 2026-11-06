// Z-651 drag and drop (M458 mission item 9): a gallery or stage thumbnail is a drag source; the three control inputs
// (the rack's picture slots, the rack's control clip slot, the Control Image panel) read it as well as an OS file.
//
// The payload is a custom MIME type carrying the item's own URL and kind. It deliberately sets no text/plain, so a
// drop on the prompt box does not paste the URL. A reader turns the URL into a File and hands it to the same handler
// an OS drop uses, so the picture and clip checks stay in one place.

/** The custom drag type. Only the Studio's own drag sources write it. */
export const ITEM_DRAG_TYPE = "application/x-zethus-item";

export interface ItemDragPayload {
  /** The item's served URL (`/outputs/...` as the catalogue and the session serve it). */
  url: string;
  type: "image" | "video";
  /** The file name the reader gives the File it builds. */
  name: string;
}

/** True when the drag carries a Studio item (the drop readers check this before they read files). */
export function dragCarriesItem(dataTransfer: DataTransfer | null | undefined): boolean {
  return !!dataTransfer && Array.from(dataTransfer.types ?? []).includes(ITEM_DRAG_TYPE);
}

/** Write the payload onto a drag. Only the custom type: see the header on why there is no text/plain. */
export function setItemDrag(dataTransfer: DataTransfer, payload: ItemDragPayload): void {
  dataTransfer.setData(ITEM_DRAG_TYPE, JSON.stringify(payload));
  dataTransfer.effectAllowed = "copy";
}

/**
 * The payload a drop carries, or null. A URL must be a served path (`/...`) or an http(s) address; anything else
 * (a `javascript:` or `data:` URL, a bad kind, a missing name) is refused, so a crafted drag cannot fetch elsewhere.
 */
export function readItemDrag(dataTransfer: DataTransfer | null | undefined): ItemDragPayload | null {
  if (!dragCarriesItem(dataTransfer)) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(dataTransfer!.getData(ITEM_DRAG_TYPE));
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;
  const { url, type, name } = parsed as Record<string, unknown>;
  const served = typeof url === "string" && ((url.startsWith("/") && !url.startsWith("//")) || /^https?:\/\//.test(url));
  if (!served) return null;
  if (type !== "image" && type !== "video") return null;
  if (typeof name !== "string" || !name.trim()) return null;
  return { url, type, name: name.trim() };
}

/** The MIME type a fetched item should carry when the server names none. */
export function mimeForItem(type: "image" | "video", url: string): string {
  const ext = url.split("?")[0].split(".").pop()?.toLowerCase() ?? "";
  if (type === "video") return ext === "webm" ? "video/webm" : "video/mp4";
  if (ext === "jpg" || ext === "jpeg") return "image/jpeg";
  if (ext === "webp") return "image/webp";
  return "image/png";
}

/** The dropped item as a File, or null when it cannot be read. The reader's own checks still decide what it accepts. */
export async function fileFromItemDrag(payload: ItemDragPayload): Promise<File | null> {
  try {
    const response = await fetch(payload.url);
    if (!response.ok) return null;
    const blob = await response.blob();
    const type = blob.type || mimeForItem(payload.type, payload.url);
    return new File([blob], payload.name, { type });
  } catch {
    return null;
  }
}
