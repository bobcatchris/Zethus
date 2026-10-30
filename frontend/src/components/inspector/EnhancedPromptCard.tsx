// The Prompt+ rewrite, docked under the prompt field (Z-159).
//
// The rewrite is shown here and nowhere else until it is accepted: an editable box holding exactly what the
// language model wrote, with Accept, Copy, Save to the library and Dismiss. Before this the answer went
// straight into the prompt field, so the user's own words were replaced with no preview and no way back.
// What it cost is the engine's own figure (`prompt_enhancer_seconds` / the enhance response's `seconds`),
// never a fixed range: Z-157 removed the last guessed number from this panel.
import { useEffect, useRef, useState } from "react";
import { Bookmark, Check, Copy, RefreshCw, Wand2, X } from "lucide-react";
import {
  acceptLabel,
  copyLabel,
  draftIsStale,
  rewriteCostNote,
  wordCount,
  type EnhanceDraft,
} from "@/lib/enhancedPrompt";
import { cn } from "@/lib/utils";

export function EnhancedPromptCard({
  draft,
  prompt,
  busy,
  onChange,
  onAccept,
  onSave,
  onDismiss,
  onRerun,
  savedNote,
}: {
  draft: EnhanceDraft;
  prompt: string;
  busy: boolean;
  onChange: (text: string) => void;
  onAccept: () => void;
  onSave: () => void;
  onDismiss: () => void;
  onRerun: () => void;
  savedNote: string | null;
}) {
  const [copied, setCopied] = useState(false);
  const copyTimer = useRef<number | null>(null);
  useEffect(() => () => {
    if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
  }, []);

  const stale = draftIsStale(draft, prompt);
  const words = wordCount(draft.text);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(draft.text);
      setCopied(true);
      if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // A browser that refuses the clipboard (insecure origin, denied permission) says so on the button
      // rather than pretending the text is on the clipboard.
      setCopied(false);
    }
  };

  return (
    <section className="enhanced-card" aria-label="Prompt+ rewrite">
      <div className="deck-label">
        <span className="flex items-center gap-1.5">
          <Wand2 className="size-3.5 text-primary" aria-hidden="true" />
          Prompt+ rewrite
        </span>
        <span className="spacer" />
        <button
          type="button"
          className="tool sm"
          title="Throw this rewrite away and keep the prompt as typed"
          onClick={onDismiss}
        >
          <X className="size-3.5" />
          Dismiss
        </button>
      </div>

      <textarea
        className="field enhanced-card-text"
        aria-label="Prompt+ rewrite, editable"
        value={draft.text}
        rows={5}
        onChange={(e) => onChange(e.target.value)}
      />

      <p className="deck-note" role="status">
        {rewriteCostNote(draft.seconds, words)}
      </p>

      {stale && (
        <p className="deck-note enhanced-card-stale" role="status">
          The prompt has changed since this rewrite. Accepting replaces your edit with a rewrite of the
          older text.
        </p>
      )}

      <div className="deck-row" style={{ flexWrap: "wrap", gap: "6px" }}>
        <button
          type="button"
          className="tool sm on"
          disabled={!draft.text.trim() || busy}
          title="Put this rewrite in the prompt field"
          onClick={onAccept}
        >
          <Check className="size-3.5" />
          {acceptLabel(draft, prompt)}
        </button>
        <button
          type="button"
          className={cn("tool sm", copied && "on")}
          title="Copy the rewrite to the clipboard"
          onClick={() => void handleCopy()}
        >
          {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
          {copyLabel(copied)}
        </button>
        <button
          type="button"
          className="tool sm"
          disabled={!draft.text.trim()}
          title="Save this rewrite in the prompt library"
          onClick={onSave}
        >
          <Bookmark className="size-3.5" />
          Save to library
        </button>
        <button
          type="button"
          className="tool sm"
          disabled={busy || !draft.source.trim()}
          title="Rewrite the prompt field's current text again"
          onClick={onRerun}
        >
          <RefreshCw className="size-3.5" />
          Re-run
        </button>
      </div>

      {savedNote && (
        <p className="deck-note" role="status" style={{ color: "var(--accent, #10b981)" }}>
          {savedNote}
        </p>
      )}
    </section>
  );
}
