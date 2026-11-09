// A small "?" that holds the long text of a control (owner msg-59: "a lot of text on these pages can just be made into
// a question mark icon and you hover over it and you see the long text").
//
// Hover, keyboard focus or a tap opens it; Escape, leaving it, or a tap elsewhere closes it. The text stays in the page
// (hidden, not removed) so a reader and a test can still find it, and the tip is placed with `position: fixed` from the
// icon's own rectangle, so the deck's scrolling column cannot clip it and it flips above the icon near the bottom edge.
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import { cn } from "@/lib/utils";

/** The tip's width, in px (narrower on a screen that is narrower than that). */
const TIP_WIDTH_PX = 262;
/** The least distance kept between the tip and the window edge, in px. */
const EDGE_PX = 8;
/** The gap between the icon and its tip, in px. */
const GAP_PX = 6;

export interface HelpTipProps {
  /** The text behind the icon. It may carry a few inline elements; keep it to a paragraph or two. */
  children: ReactNode;
  /** The icon's accessible name (what the "?" is about), e.g. "About Precision". */
  label?: string;
  className?: string;
}

export function HelpTip({ children, label = "More information", className }: HelpTipProps) {
  const tipId = useId();
  const wrapRef = useRef<HTMLSpanElement | null>(null);
  const buttonRef = useRef<HTMLButtonElement | null>(null);
  const tipRef = useRef<HTMLSpanElement | null>(null);
  const [hover, setHover] = useState(false);
  const [focus, setFocus] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [place, setPlace] = useState<CSSProperties>({ left: EDGE_PX, top: EDGE_PX });
  const open = hover || focus || pinned;

  // Where the tip sits: centred under the icon, held inside the window, above the icon when there is no room below.
  const position = useCallback(() => {
    const button = buttonRef.current;
    if (!button) return;
    const rect = button.getBoundingClientRect();
    const width = Math.min(TIP_WIDTH_PX, window.innerWidth - 2 * EDGE_PX);
    const left = Math.min(Math.max(rect.left + rect.width / 2 - width / 2, EDGE_PX), window.innerWidth - width - EDGE_PX);
    const height = tipRef.current?.offsetHeight ?? 0;
    const below = rect.bottom + GAP_PX;
    const above = rect.top - GAP_PX - height;
    const top = below + height > window.innerHeight - EDGE_PX && above >= EDGE_PX ? above : below;
    setPlace({ left, top, width });
  }, []);

  useLayoutEffect(() => {
    if (open) position();
  }, [open, position]);

  // Closing: Escape, a tap outside, and any scroll or resize (the icon has moved from under the tip).
  useEffect(() => {
    if (!open) return;
    const close = () => {
      setHover(false);
      setFocus(false);
      setPinned(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    const onPointer = (event: PointerEvent) => {
      if (!wrapRef.current?.contains(event.target as Node)) close();
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onPointer);
    window.addEventListener("resize", close);
    window.addEventListener("scroll", close, true);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onPointer);
      window.removeEventListener("resize", close);
      window.removeEventListener("scroll", close, true);
    };
  }, [open]);

  return (
    <span
      ref={wrapRef}
      className={cn("help-wrap", className)}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
    >
      <button
        ref={buttonRef}
        type="button"
        className="help"
        aria-label={label}
        aria-describedby={tipId}
        aria-expanded={open}
        onFocus={() => setFocus(true)}
        onBlur={() => setFocus(false)}
        onClick={() => setPinned((value) => !value)}
      >
        ?
      </button>
      <span ref={tipRef} id={tipId} role="tooltip" className="help-tip" style={place} hidden={!open}>
        {children}
      </span>
    </span>
  );
}
