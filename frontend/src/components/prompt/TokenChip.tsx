// Interactive token weighting chips — ZETHUS_DESIGN_SYSTEM.md §III (Session 3)
// Parses `(word:1.3)` syntax out of a prompt string and renders each weighted
// token as a chip whose weight is adjustable via scroll wheel, +/- buttons or
// arrow keys. Prompt text round-trips losslessly through serializePrompt().
import React, { useEffect, useRef } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";

export const TOKEN_WEIGHT_MIN = 0.1;
export const TOKEN_WEIGHT_MAX = 2.0;
export const TOKEN_WEIGHT_STEP = 0.05;

export function clampTokenWeight(weight: number): number {
  return (
    Math.round(
      Math.min(TOKEN_WEIGHT_MAX, Math.max(TOKEN_WEIGHT_MIN, weight)) * 100,
    ) / 100
  );
}

export function formatTokenWeight(weight: number): string {
  return String(Math.round(weight * 100) / 100);
}

/** Matches the A1111-style weighted-token form `(word:1.3)`. Nested parens are
 *  not supported, matching the base Wan2GP prompt behavior. */
const WEIGHTED_TOKEN_RE = /\(([^()]+?):\s*(-?\d+(?:\.\d+)?)\)/g;

export type PromptPart =
  | { kind: "text"; value: string }
  | { kind: "token"; word: string; weight: number };

export function parseWeightedPrompt(text: string): PromptPart[] {
  const parts: PromptPart[] = [];
  let last = 0;
  for (const match of text.matchAll(WEIGHTED_TOKEN_RE)) {
    const index = match.index ?? 0;
    if (index > last) {
      parts.push({ kind: "text", value: text.slice(last, index) });
    }
    parts.push({
      kind: "token",
      word: match[1],
      weight: Math.round(parseFloat(match[2]) * 100) / 100,
    });
    last = index + match[0].length;
  }
  if (last < text.length) {
    parts.push({ kind: "text", value: text.slice(last) });
  }
  return parts;
}

export function serializePrompt(parts: PromptPart[]): string {
  return parts
    .map((part) =>
      part.kind === "text"
        ? part.value
        : `(${part.word}:${formatTokenWeight(part.weight)})`,
    )
    .join("");
}

export interface TokenChipProps {
  word: string;
  weight: number;
  onWeightChange: (weight: number) => void;
  /** Fired on double-click; default resets the weight to 1.0 (neutral). */
  onReset?: () => void;
  disabled?: boolean;
}

export function TokenChip({
  word,
  weight,
  onWeightChange,
  onReset,
  disabled = false,
}: TokenChipProps) {
  const chipRef = useRef<HTMLSpanElement>(null);

  // React registers onWheel as a passive listener, so preventDefault() inside
  // JSX wheel handlers cannot stop the page from scrolling. A native
  // non-passive listener is required for the wheel-to-adjust interaction.
  useEffect(() => {
    const el = chipRef.current;
    if (!el || disabled) return;
    const handleWheel = (e: WheelEvent) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? TOKEN_WEIGHT_STEP : -TOKEN_WEIGHT_STEP;
      onWeightChange(clampTokenWeight(weight + delta));
    };
    el.addEventListener("wheel", handleWheel, { passive: false });
    return () => el.removeEventListener("wheel", handleWheel);
  }, [weight, onWeightChange, disabled]);

  const step = (direction: 1 | -1) => (e: React.MouseEvent) => {
    e.stopPropagation();
    onWeightChange(clampTokenWeight(weight + direction * TOKEN_WEIGHT_STEP));
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowUp") {
      e.preventDefault();
      onWeightChange(clampTokenWeight(weight + TOKEN_WEIGHT_STEP));
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      onWeightChange(clampTokenWeight(weight - TOKEN_WEIGHT_STEP));
    }
  };

  const handleDoubleClick = () => {
    if (onReset) onReset();
    else onWeightChange(1);
  };

  const emphasis =
    weight > 1
      ? "border-primary/60 bg-primary/10"
      : weight < 1
        ? "border-telemetry-amber/60 bg-telemetry-amber/10"
        : "border-border bg-secondary";
  const weightBadge =
    weight > 1
      ? "text-primary"
      : weight < 1
        ? "text-telemetry-amber"
        : "text-muted-foreground";

  return (
    <span
      ref={chipRef}
      role="slider"
      tabIndex={disabled ? -1 : 0}
      aria-label={`Token weight for "${word}"`}
      aria-valuemin={TOKEN_WEIGHT_MIN}
      aria-valuemax={TOKEN_WEIGHT_MAX}
      aria-valuenow={weight}
      onDoubleClick={handleDoubleClick}
      onKeyDown={handleKeyDown}
      title={`Scroll, arrows or ◂ chevrons adjust weight (double-click resets to 1.0)`}
      className={`inline-flex items-center gap-0.5 rounded-full border pl-2 pr-1 py-0.5 text-[11px] font-mono cursor-ns-resize select-none transition-colors ${emphasis} ${
        disabled ? "opacity-50 pointer-events-none" : "hover:border-primary/80"
      }`}
    >
      <span className="text-foreground/90 max-w-[160px] truncate">{word}</span>
      <span className={`font-semibold tabular-nums ${weightBadge}`}>
        {formatTokenWeight(weight)}
      </span>
      <span className="flex items-center">
        <button
          type="button"
          onClick={step(1)}
          className="p-0.5 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
          aria-label={`Increase weight of ${word}`}
        >
          <ChevronUp className="w-2.5 h-2.5" />
        </button>
        <button
          type="button"
          onClick={step(-1)}
          className="p-0.5 rounded text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
          aria-label={`Decrease weight of ${word}`}
        >
          <ChevronDown className="w-2.5 h-2.5" />
        </button>
      </span>
    </span>
  );
}
