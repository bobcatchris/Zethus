// The FastH3 reference picker (Z-668; Argon msg-528/530). FastH3 Omni is the one family whose handler takes reference
// pictures ("Use Reference Images"): up to 9 pictures, each stood against the output at the size chosen here (50 to 400
// percent; 100 is the handler's own default). The size travels on every FastH3 job. The control image panel is not this
// picker, and it stays unused.
import { useRef } from "react";
import { ImagePlus, X } from "lucide-react";
import {
  MAX_IMAGE_REFS,
  REFERENCE_LONG_SIDE_PX,
  REFERENCE_SIZE_MAX,
  REFERENCE_SIZE_MIN,
  isStillImage,
  takesReferencePictures,
} from "@/lib/conditioning";
import { useRackStore } from "@/store/useRackStore";
import { routeIsCore, workerRunNote } from "@/lib/routeLimits";
import type { ModelRoute } from "@/types/zethus";

/**
 * Read one picture into a JPEG data URL, scaled so its longest side is at most `longSide` px: a phone photo is far
 * larger than any output, and the engine scales it down to the output anyway. A transparent area is filled white.
 * Resolves to null when the browser cannot decode the file.
 */
async function readPicture(file: File, longSide: number): Promise<string | null> {
  const bitmap = await createImageBitmap(file).catch(() => null);
  if (!bitmap) return null;
  const scale = Math.min(1, longSide / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    bitmap.close();
    return null;
  }
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas.toDataURL("image/jpeg", 0.92);
}

export interface ReferencePickerProps {
  family: string | null;
  /** The route refuses images for this checkpoint: the picker stays visible, and its controls are off. */
  disabled?: boolean;
  /** The selected checkpoint's route: the note shows only where the route does not take the pictures (no `image_refs` on the record, not forced). */
  route?: Pick<ModelRoute, "mode" | "forced" | "image_refs"> | null;
}

export function ReferencePicker({ family, disabled = false, route = null }: ReferencePickerProps) {
  const refs = useRackStore((s) => s.refImages);
  const size = useRackStore((s) => s.refSize);
  const setRefs = useRackStore((s) => s.setRefImages);
  const setSize = useRackStore((s) => s.setRefSize);
  const input = useRef<HTMLInputElement>(null);

  if (!takesReferencePictures(family)) return null;

  const full = refs.length >= MAX_IMAGE_REFS;

  const addPictures = async (files: FileList | null) => {
    if (!files) return;
    const room = MAX_IMAGE_REFS - useRackStore.getState().refImages.length;
    const picked = Array.from(files).filter((file) => isStillImage(file)).slice(0, Math.max(0, room));
    const urls: string[] = [];
    for (const file of picked) {
      const url = await readPicture(file, REFERENCE_LONG_SIDE_PX);
      if (url) urls.push(url);
    }
    if (urls.length > 0) {
      setRefs([...useRackStore.getState().refImages, ...urls].slice(0, MAX_IMAGE_REFS));
    }
  };

  return (
    <section className="rack-refs" aria-label="Reference pictures" data-reference-picker>
      <div className="chips">
        {refs.map((url, index) => (
          <span key={`${index}-${url.length}`} className="rack-chip">
            <img src={url} alt={`Reference ${index + 1}`} style={{ width: 40, height: 40, objectFit: "cover" }} />
            <button
              type="button"
              aria-label={`Remove reference ${index + 1}`}
              disabled={disabled}
              onClick={() => setRefs(refs.filter((_, at) => at !== index))}
            >
              <X size={12} />
            </button>
          </span>
        ))}
        <button
          type="button"
          className="tool sm"
          disabled={disabled || full}
          onClick={() => input.current?.click()}
          title={full ? `FastH3 takes at most ${MAX_IMAGE_REFS} reference pictures` : "Add reference pictures"}
        >
          <ImagePlus size={14} /> Add pictures
        </button>
      </div>
      <input
        ref={input}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        hidden
        onChange={(e) => {
          void addPictures(e.target.files);
          e.currentTarget.value = "";
        }}
      />
      <label className="deck-row">
        <span>Reference size</span>
        <input
          type="range"
          min={REFERENCE_SIZE_MIN}
          max={REFERENCE_SIZE_MAX}
          step={1}
          value={size}
          disabled={disabled}
          aria-label="Reference picture size"
          onChange={(e) => setSize(Number(e.target.value))}
        />
        <output>{size}%</output>
      </label>
      {/* A route that declares the pictures takes them on the core (the record's `image_refs`); any other core route makes the job
          not runnable, and the note says so. A forced route skips the gateway's decision, so no claim is made for it. */}
      {refs.length > 0 && routeIsCore(route) && route !== null && route.image_refs !== true && route.forced !== true && (
        <p className="deck-note" data-reference-worker-note>
          {workerRunNote("the native core does not take reference pictures")}
        </p>
      )}
      <p className="deck-note">
        {refs.length} of {MAX_IMAGE_REFS} pictures. Each is shown to the model in order as {"<Picture 1>"}, {"<Picture 2>"}; name one in the prompt to say what it is for. 100% is the handler's own size.
        Pictures go to the model as they are: nothing removes their background (a transparent area is filled white when it is read).
      </p>
    </section>
  );
}
