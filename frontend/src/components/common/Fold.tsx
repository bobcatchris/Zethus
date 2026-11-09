// A one-line row that opens its content in place: Negative prompt, More settings (owner msg-59: "more compact on the
// right side to avoid scrolling if possible").
//
// The content stays in the page while the fold is closed (hidden, not removed), so the controls inside it keep their
// state, and a test or a reader can still reach them. The open state belongs to the caller, because a row such as the
// negative prompt opens by itself when it holds text.
import { useId } from "react";
import type { ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";

export interface FoldProps {
  title: string;
  open: boolean;
  onToggle: () => void;
  /** What the closed row says on its right (e.g. "empty", "seed random"). */
  meta?: ReactNode;
  /** A HelpTip beside the title. It sits outside the toggle button: a button cannot hold a button. */
  help?: ReactNode;
  className?: string;
  children: ReactNode;
}

export function Fold({ title, open, onToggle, meta, help, className, children }: FoldProps) {
  const bodyId = useId();
  return (
    <div className={cn("fold", open && "open", className)}>
      <div className="acc-row">
        <button type="button" className="acc" aria-expanded={open} aria-controls={bodyId} onClick={onToggle}>
          <ChevronRight
            className={cn("size-3.5 shrink-0 transition-transform duration-150", open && "rotate-90")}
            aria-hidden="true"
          />
          <span>{title}</span>
        </button>
        {help}
        <span className="spacer" />
        {meta !== undefined && meta !== null && meta !== false && <span className="deck-meta">{meta}</span>}
      </div>
      <div id={bodyId} className="fold-body" hidden={!open}>
        {children}
      </div>
    </div>
  );
}
