// Upscale — the Stage's enlarge action.
//
// A clip is enlarged 2x, so it keeps the plain button. A still can be enlarged 2x (natural skin when looked
// at closely) or 4x (the most pixels), so its button is split: the main face runs the factor last picked,
// and the caret opens the choices with the size each one makes. Picking a row runs it at once and becomes
// what the main face does from then on. The sizes in the menu follow the engine's own limit on the longest
// edge (lib/upscaleChoice.ts), so they are the pictures that will come back.

import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { Check, ChevronDown, Wand2 } from "lucide-react";
import { FAST_UPSCALE_EDGE, FAST_UPSCALE_SCALE } from "@/lib/gateway";
import { formatSize, pickOption, upscaleOptions, type UpscaleOption } from "@/lib/upscaleChoice";
import { cn } from "@/lib/utils";
import { useSettingsStore } from "@/store/useSettingsStore";

export interface UpscaleButtonProps {
  kind: "image" | "video";
  /** Pixel size of the shot when it is really known (a rendered still); null for an import not yet read. */
  size: { width: number; height: number } | null;
  hasMedia: boolean;
  /** The shot is already as large as the upscaler goes. */
  atLimit: boolean;
  /** Start the enlargement at this factor. */
  onUpscale: (scale: number) => void;
}

export function UpscaleButton({ kind, size, hasMedia, atLimit, onUpscale }: UpscaleButtonProps) {
  const preferred = useSettingsStore((s) => s.upscaleScale);
  const setPreferred = useSettingsStore((s) => s.setUpscaleScale);
  const [open, setOpen] = useState(false);
  const [shift, setShift] = useState(0);
  const wrapRef = useRef<HTMLDivElement>(null);
  const caretRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const width = size?.width ?? 0;
  const height = size?.height ?? 0;
  const options = useMemo(
    () => upscaleOptions(width > 0 && height > 0 ? { width, height } : null, FAST_UPSCALE_EDGE.image),
    [width, height]
  );
  const chosen = pickOption(options, preferred);
  const blocked = !hasMedia || atLimit || !chosen;

  // Close on an outside press or Escape, like the other popovers.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  // A menu wider than the room to its right slides left, so it never leaves the screen (a phone).
  useLayoutEffect(() => {
    if (!open) return;
    const wrap = wrapRef.current;
    const menu = menuRef.current;
    if (!wrap || !menu) return;
    const margin = 8;
    const left = wrap.getBoundingClientRect().left;
    const room = document.documentElement.clientWidth;
    setShift(Math.max(margin - left, Math.min(0, room - margin - menu.offsetWidth - left)));
  }, [open, options.length]);

  // Opening puts the keyboard on the factor in use.
  useEffect(() => {
    if (!open) return;
    const rows = menuRef.current?.querySelectorAll<HTMLButtonElement>('[role="menuitemradio"]');
    const on = menuRef.current?.querySelector<HTMLButtonElement>('[aria-checked="true"]');
    (on ?? rows?.[0])?.focus();
  }, [open]);

  if (kind === "video") {
    return (
      <button
        type="button"
        onClick={() => onUpscale(FAST_UPSCALE_SCALE.video)}
        disabled={!hasMedia || atLimit}
        title={
          !hasMedia
            ? "Complete a render first"
            : atLimit
              ? "Already at the largest size the upscaler makes"
              : `Upscale ${FAST_UPSCALE_SCALE.video}x, sharp and fast: every frame is enlarged, not redrawn`
        }
        className="act"
      >
        <Wand2 className="size-4" />
        <span className="act-label">Upscale</span>
      </button>
    );
  }

  const run = (option: UpscaleOption, remember: boolean) => {
    if (remember) setPreferred(option.scale);
    setOpen(false);
    onUpscale(option.scale);
  };

  const onMenuKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      setOpen(false);
      caretRef.current?.focus();
      return;
    }
    const rows = Array.from(
      menuRef.current?.querySelectorAll<HTMLButtonElement>('[role="menuitemradio"]') ?? []
    );
    const at = rows.indexOf(document.activeElement as HTMLButtonElement);
    const move = (to: number) => {
      e.preventDefault();
      rows[(to + rows.length) % rows.length]?.focus();
    };
    if (e.key === "ArrowDown") move(at + 1);
    else if (e.key === "ArrowUp") move(at - 1);
    else if (e.key === "Home") move(0);
    else if (e.key === "End") move(rows.length - 1);
  };

  const sizeText = chosen && formatSize(chosen) ? ` to ${formatSize(chosen)}` : "";
  const title = !hasMedia
    ? "Complete a render first"
    : atLimit
      ? "Already at the largest size the upscaler makes"
      : chosen
        ? `Upscale ${chosen.label} (${chosen.hint.toLowerCase()})${sizeText}, sharp and fast: the picture is enlarged, not redrawn`
        : "Upscale";

  return (
    <div ref={wrapRef} className="act-split">
      <button
        type="button"
        onClick={() => chosen && run(chosen, false)}
        disabled={blocked}
        title={title}
        className="act act-main"
      >
        <Wand2 className="size-4" />
        <span className="act-label">Upscale</span>
        {chosen && <span className="act-scale tabular-nums">{chosen.label}</span>}
      </button>
      <button
        ref={caretRef}
        type="button"
        onClick={() => setOpen((v) => !v)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown" && !open && !blocked) {
            e.preventDefault();
            setOpen(true);
          }
        }}
        disabled={blocked}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label="Upscale size"
        title={blocked ? title : "Choose how much to enlarge it"}
        className={cn("act act-caret", open && "active")}
      >
        <ChevronDown
          className={cn("size-3.5 transition-transform duration-200", open && "rotate-180")}
          aria-hidden="true"
        />
      </button>

      {open && (
        <div
          ref={menuRef}
          role="menu"
          aria-label="Upscale size"
          onKeyDown={onMenuKeyDown}
          style={{ left: shift }}
          className="popover bottom-full mb-3 w-80 max-w-[calc(100vw-1rem)]"
        >
          <p className="px-2.5 pb-1 pt-1.5 text-[11px] font-medium uppercase tracking-wide text-[var(--text-3)]">
            Upscale size
          </p>
          <div className="flex flex-col gap-0.5">
            {options.map((option) => {
              const active = option.scale === chosen?.scale;
              const text = formatSize(option);
              return (
                <button
                  key={option.scale}
                  type="button"
                  role="menuitemradio"
                  aria-checked={active}
                  onClick={() => run(option, true)}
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
                  <span className="min-w-9 whitespace-nowrap font-medium tabular-nums">{option.label}</span>
                  <span className="whitespace-nowrap text-[var(--text-3)]">{option.hint}</span>
                  {text && (
                    <span className="ml-auto whitespace-nowrap pl-2 text-[11.5px] tabular-nums text-[var(--text-3)]">
                      {text}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          <p className="px-2.5 pb-1.5 pt-2 text-[11px] leading-snug text-[var(--text-3)]">
            The picture is enlarged, not redrawn. 2x keeps skin natural up close; 4x gives the most pixels.
          </p>
        </div>
      )}
    </div>
  );
}
