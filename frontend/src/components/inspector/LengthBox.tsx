import { useState } from "react";
import { lengthLabel, lengthRange, typedChoice, type ClipOption } from "@/lib/clipLength";
import type { ClipSpec } from "@/types/zethus";

interface LengthBoxProps {
  clip: ClipSpec;
  family: string | null;
  /** The count the run will ask for now (what the chips and the deck's meta line already show). */
  frames: number;
  /** The longest clip the engine takes of this model on this card, in seconds, when it is a real limit (the box then reaches it past the rating). */
  limitSeconds?: number | null;
  onPick: (option: ClipOption) => void;
}

/**
 * Type a length in seconds (owner msg-35: the chips were the only way in, in 5 s steps on LTX).
 *
 * The box shows the length the run really has; typing replaces it, and Enter or leaving the box commits: the value is held
 * inside the family's rated envelope and snapped to the nearest count on the checkpoint's grid, then the box shows what it
 * became (a typed 7 on LTX comes back as 7.0, 169 frames is 7.04 s). Escape puts the old value back. Text that is not a number
 * also puts the old value back rather than guessing.
 */
export function LengthBox({ clip, family, frames, limitSeconds = null, onPick }: LengthBoxProps) {
  const range = lengthRange(family, limitSeconds);
  const current = (frames / clip.fps).toFixed(1);
  const [typed, setTyped] = useState<string | null>(null);

  const commit = () => {
    if (typed === null) return;
    const option = typedChoice(clip, typed, family, limitSeconds);
    setTyped(null);
    if (option !== null) onPick(option);
  };

  return (
    <label
      className="length-box"
      data-length-box="true"
      title={`Type any length from ${lengthLabel(range.min)} to ${lengthLabel(range.max)} s`}
    >
      <span className="length-box-label">or</span>
      <input
        type="text"
        inputMode="decimal"
        className="field length-box-input"
        value={typed ?? current}
        aria-label={`Clip length in seconds, ${lengthLabel(range.min)} to ${lengthLabel(range.max)}`}
        onFocus={(event) => event.currentTarget.select()}
        onChange={(event) => setTyped(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            commit();
            event.currentTarget.blur();
          } else if (event.key === "Escape") {
            setTyped(null);
            event.currentTarget.blur();
          }
        }}
      />
      <span className="deck-meta">s</span>
    </label>
  );
}
