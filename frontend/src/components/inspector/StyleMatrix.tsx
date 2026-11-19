/**
 * Style (BOARD Z-032; one row and a list, owner msg-59: "a multi select dropdown that defaults to none").
 *
 * A style is a toggle, not a mode: picking one adds that preset's clause to the prompt the engine receives
 * (`lib/stylePresets.ts` composes it at dispatch) and picking it again removes it. Any number can be on, and the
 * default is none. The prompt field keeps exactly what the user typed - the list never writes into it.
 *
 * It is one labelled row (`Style  [None v]`) with the five looks in a list under it, instead of a block of chips
 * that stood open all the time. The row renders no `section` of its own: the deck groups it with the other
 * one-line options.
 */
import { Check } from "lucide-react";
import { Dropdown } from "@/components/common/Dropdown";
import { HelpTip } from "@/components/common/HelpTip";
import { STYLE_PRESETS, stylePromptTokens } from "@/lib/stylePresets";
import { useComposerStore } from "@/store/useComposerStore";

export function StyleMatrix() {
  const styleIds = useComposerStore((s) => s.styleIds);
  const toggleStyle = useComposerStore((s) => s.toggleStyle);
  const clearStyles = useComposerStore((s) => s.clearStyles);

  const chosen = STYLE_PRESETS.filter((preset) => styleIds.includes(preset.id));
  const valueText =
    chosen.length === 0 ? "None" : chosen.length === 1 ? chosen[0].label : `${chosen[0].label} +${chosen.length - 1}`;

  return (
    <div className="deck-row pair" data-style-row>
      <div className="deck-label">
        <span>Style</span>
        <HelpTip label="About Style">
          <p>
            A style adds its look to the prompt the engine receives; the words you typed stay as they are. Pick any
            number, or none.
          </p>
          {chosen.length > 0 && <p title={stylePromptTokens(styleIds)}>Adds: {stylePromptTokens(styleIds)}</p>}
        </HelpTip>
      </div>
      <Dropdown label="Style" valueText={valueText} empty={chosen.length === 0} multiple>
        {() => (
          <>
            {STYLE_PRESETS.map((preset) => {
              const on = styleIds.includes(preset.id);
              return (
                <button
                  key={preset.id}
                  type="button"
                  role="option"
                  aria-selected={on}
                  title={preset.hint}
                  className={on ? "mi on" : "mi"}
                  onClick={() => toggleStyle(preset.id)}
                >
                  <span className="cb" aria-hidden="true">
                    {on ? <Check size={12} /> : null}
                  </span>
                  {preset.label}
                </button>
              );
            })}
            <div className="mi-foot">
              <span>Pick any number</span>
              <button type="button" className="tool sm" disabled={styleIds.length === 0} onClick={clearStyles}>
                Clear
              </button>
            </div>
          </>
        )}
      </Dropdown>
    </div>
  );
}
