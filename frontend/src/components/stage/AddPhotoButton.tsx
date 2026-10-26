import { useEffect, useRef, useState } from "react";
import type { ChangeEvent } from "react";
import { ImagePlus } from "lucide-react";
import { cn } from "@/lib/utils";
import { ingestImageBatch, PICKER_ACCEPT } from "./ingest";

/** How long the note about skipped files stays up, in ms. */
const NOTE_MS = 5000;

/** What to tell the user when some or all of the picked files could not be added. */
export function skippedNote(picked: number, added: number): string | null {
  if (added >= picked) return null;
  if (added === 0) {
    return picked === 1
      ? "That file is not a PNG, JPEG or WebP picture."
      : "None of those files are PNG, JPEG or WebP pictures.";
  }
  return `${picked - added} of ${picked} files were skipped: only PNG, JPEG and WebP pictures can be added.`;
}

/**
 * The file picker. It is the way to add a photo where there is no drag and drop and no clipboard to paste
 * from (a phone, whose sheet offers the camera next to the gallery), and a plain button for anyone who has
 * not found the drop target. Picked pictures join the session exactly as dropped ones do (`ingestImageBatch`),
 * so Animate, Inpaint and Upscale treat them alike.
 *
 * `stage` is the labelled button of the empty Stage; `composer` is the icon chip beside the prompt.
 */
export function AddPhotoButton({ variant }: { variant: "stage" | "composer" }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [note, setNote] = useState<string | null>(null);

  useEffect(() => {
    if (!note) return;
    const timer = window.setTimeout(() => setNote(null), NOTE_MS);
    return () => window.clearTimeout(timer);
  }, [note]);

  const onPick = (event: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files ?? []);
    event.target.value = ""; // the same file can be picked twice in a row
    if (files.length === 0) return;
    setNote(skippedNote(files.length, ingestImageBatch(files).length));
  };

  const open = () => inputRef.current?.click();

  return (
    <span className={cn("add-photo-wrap", variant === "stage" && "center")}>
      {variant === "stage" ? (
        <button type="button" className="add-photo" onClick={open} title="Add a photo from this device">
          <ImagePlus size={16} aria-hidden="true" />
          Add a photo
        </button>
      ) : (
        <button
          type="button"
          className="tool"
          onClick={open}
          title="Add a photo (you can also drop or paste an image)"
          aria-label="Add a photo"
        >
          <ImagePlus className="size-3.5" aria-hidden="true" />
        </button>
      )}
      <input ref={inputRef} type="file" accept={PICKER_ACCEPT} multiple hidden onChange={onPick} />
      {note && (
        <span className="add-photo-note" role="status">
          {note}
        </span>
      )}
    </span>
  );
}
