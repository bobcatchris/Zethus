// Length chip — how long the next video clip runs.
//
// The pill shows the length the selected checkpoint will really render
// ("2.1 s"); it opens a short list of presets snapped onto that checkpoint's
// frame grid, each row naming the seconds and the frames. A checkpoint that
// cannot render a preset exactly rounds it up, so two presets that land on
// the same count share a row and the list never promises a length the engine
// would change. The pick is kept as the preset that was asked for, so the
// same choice lands on the next family's own grid when the model changes.
import { useEffect, useRef, useState } from "react";
import { Check, ChevronDown, Clock } from "lucide-react";
import {
  clipOptions,
  clipSeconds,
  describeGrid,
  formatSeconds,
  snapFrames,
} from "@/lib/clipLength";
import { cn } from "@/lib/utils";
import type { ClipSpec } from "@/types/zethus";

export interface LengthChipProps {
  /** Frame grid and rate of the checkpoint that will run. */
  clip: ClipSpec;
  /** Frames the composer asks for; the chip shows what the checkpoint rounds that to. */
  requested: number;
  /** Family label for the grid note ("Wan 2.2"). */
  familyLabel: string;
  onSelect: (frames: number) => void;
}

export function LengthChip({ clip, requested, familyLabel, onSelect }: LengthChipProps) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);

  const frames = snapFrames(clip, requested);
  const seconds = formatSeconds(clipSeconds(clip, frames));
  const options = clipOptions(clip);

  // Close on an outside press or Escape, like the model popover.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return (
    <div ref={wrapRef} className="relative shrink-0">
      <button
        type="button"
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label={`Clip length ${seconds}, ${frames} frames`}
        title={`Clip length: ${frames} frames, ${seconds} at ${Number(clip.fps.toFixed(2))} fps`}
        onClick={() => setOpen((v) => !v)}
        className={cn("pill", open && "on")}
      >
        <Clock className="size-3.5" aria-hidden="true" />
        <span className="tabular-nums">{seconds}</span>
        <ChevronDown
          className={cn(
            "size-3 text-[var(--text-3)] transition-transform duration-200",
            open && "rotate-180"
          )}
        />
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Clip length"
          className="popover bottom-full left-0 mb-3 w-64 max-w-[calc(100vw-2rem)]"
        >
          <p className="px-2.5 pb-1 pt-1.5 text-[11px] font-medium uppercase tracking-wide text-[var(--text-3)]">
            Clip length
          </p>
          <div role="radiogroup" aria-label="Clip length" className="flex flex-col gap-0.5">
            {options.map((option) => {
              const active = option.frames === frames;
              return (
                <button
                  key={option.frames}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  onClick={() => {
                    onSelect(option.request);
                    setOpen(false);
                  }}
                  className={cn(
                    "flex w-full cursor-pointer items-center gap-2 rounded-[10px] px-2.5 py-1.5 text-left text-[12.5px] transition-colors",
                    active
                      ? "bg-[var(--surface-2)] text-[var(--text)]"
                      : "text-[var(--text-2)] hover:bg-[var(--surface)] hover:text-[var(--text)]"
                  )}
                >
                  <Check
                    className={cn("size-3.5 shrink-0", active ? "opacity-100" : "opacity-0")}
                    aria-hidden="true"
                  />
                  <span className="font-medium tabular-nums">
                    {formatSeconds(option.seconds)}
                  </span>
                  <span className="ml-auto text-[11.5px] tabular-nums text-[var(--text-3)]">
                    {option.frames} frames
                  </span>
                </button>
              );
            })}
          </div>
          <p className="px-2.5 pb-1.5 pt-2 text-[11px] leading-snug text-[var(--text-3)]">
            {familyLabel} renders {describeGrid(clip)}. Longer clips take longer to render.
          </p>
        </div>
      )}
    </div>
  );
}
