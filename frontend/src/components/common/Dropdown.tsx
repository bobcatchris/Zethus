// A button that opens a small list under it (owner msg-59: Style as "a multi select dropdown that defaults to none").
//
// The list is placed with `position: fixed` from the button's rectangle, so the deck's scrolling column cannot clip it:
// it opens below the button, or above it when there is more room there, and scrolls inside when it is still too tall.
// A single choice calls `close()` itself; a multiple choice leaves the list open. Escape, a tap outside and a scroll of
// anything but the list close it, and Escape hands the focus back to the button.
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

/** The least distance kept between the list and the window edge, in px. */
const EDGE_PX = 8;
/** The gap between the button and its list, in px. */
const GAP_PX = 4;
/** Below this much room the list opens on the roomier side. */
const MIN_ROOM_PX = 180;

export interface DropdownProps {
  /** What is being chosen (the button's and the list's accessible name), e.g. "Style". */
  label: string;
  /** What the button says now, as plain text, e.g. "Cinematic 35mm +1". It is also read out with the label. */
  valueText: string;
  /** True when `valueText` means "nothing chosen": it is drawn quieter. */
  empty?: boolean;
  /** True when more than one row can be picked. */
  multiple?: boolean;
  disabled?: boolean;
  /** The rows. `close` shuts the list. */
  children: (close: () => void) => ReactNode;
  className?: string;
}

export function Dropdown({ label, valueText, empty = false, multiple = false, disabled = false, children, className }: DropdownProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const buttonRef = useRef<HTMLButtonElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const [open, setOpen] = useState(false);
  const [place, setPlace] = useState<CSSProperties>({});

  const close = useCallback(() => setOpen(false), []);

  const position = useCallback(() => {
    const button = buttonRef.current;
    if (!button) return;
    const rect = button.getBoundingClientRect();
    const roomBelow = window.innerHeight - rect.bottom - GAP_PX - EDGE_PX;
    const roomAbove = rect.top - GAP_PX - EDGE_PX;
    const above = roomBelow < MIN_ROOM_PX && roomAbove > roomBelow;
    setPlace(
      above
        ? { left: rect.left, width: rect.width, bottom: window.innerHeight - rect.top + GAP_PX, maxHeight: roomAbove }
        : { left: rect.left, width: rect.width, top: rect.bottom + GAP_PX, maxHeight: roomBelow },
    );
  }, []);

  useLayoutEffect(() => {
    if (open) position();
  }, [open, position]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      setOpen(false);
      buttonRef.current?.focus();
    };
    const onPointer = (event: PointerEvent) => {
      if (!wrapRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const onScroll = (event: Event) => {
      if (listRef.current && event.target instanceof Node && listRef.current.contains(event.target)) return;
      setOpen(false);
    };
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("pointerdown", onPointer);
    window.addEventListener("resize", close);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("pointerdown", onPointer);
      window.removeEventListener("resize", close);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [open, close]);

  return (
    <div ref={wrapRef} className={cn("sel-wrap", className)}>
      <button
        ref={buttonRef}
        type="button"
        className="select"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={`${label}: ${valueText}`}
        disabled={disabled}
        onClick={() => setOpen((value) => !value)}
      >
        <span className={cn("sel-text", empty && "none")}>{valueText}</span>
        <ChevronDown className={cn("size-3.5 transition-transform duration-150", open && "rotate-180")} aria-hidden="true" />
      </button>
      {open && (
        <div
          ref={listRef}
          className="menu"
          role="listbox"
          aria-label={label}
          aria-multiselectable={multiple || undefined}
          style={place}
        >
          {children(close)}
        </div>
      )}
    </div>
  );
}
