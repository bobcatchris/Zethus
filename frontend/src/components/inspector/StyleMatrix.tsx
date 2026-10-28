/**
 * Style matrix (BOARD Z-032): the curated aesthetic chips.
 *
 * A chip is a toggle, not a mode: pressing one adds that preset's clause to the prompt the engine receives
 * (`lib/stylePresets.ts` composes it at dispatch) and pressing it again removes it. "None" clears the whole
 * row. The prompt field below keeps exactly what the user typed — the chips never write into it.
 */
import { STYLE_PRESETS, describeActiveStyles, stylePromptTokens } from "@/lib/stylePresets";
import { useComposerStore } from "@/store/useComposerStore";

export function StyleMatrix() {
  const styleIds = useComposerStore((s) => s.styleIds);
  const toggleStyle = useComposerStore((s) => s.toggleStyle);
  const clearStyles = useComposerStore((s) => s.clearStyles);

  const activeCount = styleIds.length;
  const summary = describeActiveStyles(styleIds);

  return (
    <section className="deck-sec" aria-label="Style matrix">
      <div className="deck-label">
        <span>Style matrix</span>
        <span className="spacer" />
        <span className="style-count">{activeCount > 0 ? `${activeCount} on` : "off"}</span>
      </div>
      <div className="style-grid" role="group" aria-label="Aesthetic presets">
        {STYLE_PRESETS.map((preset) => {
          const on = styleIds.includes(preset.id);
          return (
            <button
              key={preset.id}
              type="button"
              className={`tool sm style-chip${on ? " on" : ""}`}
              aria-pressed={on}
              title={preset.hint}
              onClick={() => toggleStyle(preset.id)}
            >
              {preset.label}
            </button>
          );
        })}
        <button
          type="button"
          className="tool sm style-chip none"
          onClick={clearStyles}
          disabled={activeCount === 0}
          title="Clear every style preset"
        >
          None
        </button>
      </div>
      {summary ? (
        <p className="style-note" title={stylePromptTokens(styleIds)}>
          Adds: {stylePromptTokens(styleIds)}
        </p>
      ) : (
        <p className="style-note">No preset. A chip adds its look to the prompt; your text stays as typed.</p>
      )}
    </section>
  );
}
