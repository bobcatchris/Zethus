// Saved setups (Z-166): name the current configuration, apply one in a click, export the lot as JSON.
//
// The panel owns no rules. What a preset is, what a name may be, what an import accepts and what a file looks
// like all live in `@/lib/presets`, and the list lives in `@/store/usePresetStore`; this file is the form that
// calls them. That is deliberate: the probe can judge the rules without a browser, and the panel cannot drift
// from the file format it writes.
//
// The prompt is not part of a preset (it is the shot's content, not a setting), so applying one leaves what the
// director typed alone. The panel says so, because "apply" sounding like "load everything" is the one place
// this feature could surprise someone.
import { useRef, useState } from "react";
import { Download, Save, Trash2, Upload, Wand2 } from "lucide-react";
import {
  presetFileName,
  sortPresets,
  type PresetInput,
  type UserPreset,
} from "@/lib/presets";
import { HelpTip } from "@/components/common/HelpTip";
import { usePresetStore } from "@/store/usePresetStore";
import { cn } from "@/lib/utils";

export function PresetManager({
  current,
  onApply,
}: {
  /** The configuration as it stands, captured by the deck from the stores that own each field. */
  current: PresetInput;
  /** Put a preset's configuration back into those stores. */
  onApply: (preset: UserPreset) => void;
}) {
  const presets = usePresetStore((s) => s.presets);
  const save = usePresetStore((s) => s.save);
  const remove = usePresetStore((s) => s.remove);
  const importText = usePresetStore((s) => s.importText);
  const exportText = usePresetStore((s) => s.exportText);
  const [name, setName] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const onSave = () => {
    // Z-844 (NW-3/S-4): whatever the save path throws, the panel says it - a handler that dies
    // uncaught leaves no note, no error and no storage write, which read as Save doing nothing
    try {
      const result = save(name, current);
      if (!result.ok) {
        setError(result.reason);
        setNote(null);
        return;
      }
      setError(null);
      setNote(`Saved "${result.preset.name}".`);
      setName("");
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "The preset could not be saved.");
      setNote(null);
    }
  };

  const onExport = () => {
    const text = exportText();
    const blob = new Blob([text], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = presetFileName(name || "all");
    link.click();
    URL.revokeObjectURL(url);
    setNote(`Exported ${presets.length} preset${presets.length === 1 ? "" : "s"}.`);
    setError(null);
  };

  const onImport = async (file: File | undefined) => {
    if (!file) return;
    try {
      const result = importText(await file.text());
      const parts = [`${result.added} added`];
      if (result.replaced > 0) parts.push(`${result.replaced} replaced`);
      if (result.rejected.length > 0) parts.push(`${result.rejected.length} refused`);
      setNote(`Imported: ${parts.join(", ")}.`);
      setError(result.rejected.length > 0 ? result.rejected.join("; ") : null);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "That file could not be read.");
      setNote(null);
    }
  };

  const rows = sortPresets(presets);

  return (
    <section className="deck-sec" aria-label="Presets">
      <div className="deck-label">
        <span>Saved setups</span>
        {/* what a preset holds, and what it leaves alone, is the one sentence this panel owes: behind the "?" it
            costs a line less than printing it */}
        <HelpTip label="What a saved setup holds">
          <p>
            A preset holds the frame, the length, the look, the negative and the sampling settings - not the
            prompt, so applying one never rewrites what you typed.
          </p>
        </HelpTip>
        <span className="spacer" />
        <span className="deck-meta">
          {rows.length === 0 ? "none saved" : `${rows.length} saved`}
        </span>
      </div>

      <div className="preset-save">
        <input
          type="text"
          value={name}
          placeholder="Name this setup"
          aria-label="Preset name"
          onChange={(e) => {
            setName(e.target.value);
            setError(null);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") onSave();
          }}
          className="preset-name"
        />
        <button
          type="button"
          className="tool sm"
          onClick={onSave}
          disabled={name.trim() === ""}
          title="Save the frame, length, look, negative and sampling settings under this name"
        >
          <Save className="size-3" aria-hidden="true" />
          Save
        </button>
      </div>

      {rows.length > 0 && (
        <ul className="preset-list" aria-label="Saved presets">
          {rows.map((preset) => (
            <li key={preset.id} className="preset-row" data-preset={preset.id}>
              <span className="preset-row-name" title={`Saved ${preset.savedAt}`}>
                {preset.name}
              </span>
              <button
                type="button"
                className={cn("tool sm")}
                onClick={() => {
                  onApply(preset);
                  setNote(`Applied "${preset.name}".`);
                  setError(null);
                }}
                title="Apply this preset's frame, length, look, negative and sampling settings"
                aria-label={`Apply ${preset.name}`}
              >
                <Wand2 className="size-3" aria-hidden="true" />
                Apply
              </button>
              <button
                type="button"
                className="tool sm"
                onClick={() => {
                  remove(preset.id);
                  setNote(`Deleted "${preset.name}".`);
                }}
                title="Delete this preset"
                aria-label={`Delete ${preset.name}`}
              >
                <Trash2 className="size-3" aria-hidden="true" />
              </button>
            </li>
          ))}
        </ul>
      )}

      <div className="preset-io">
        <button
          type="button"
          className="tool sm"
          onClick={onExport}
          disabled={rows.length === 0}
          title="Download every preset as a JSON file"
        >
          <Download className="size-3" aria-hidden="true" />
          Export
        </button>
        <button
          type="button"
          className="tool sm"
          onClick={() => fileInput.current?.click()}
          title="Read presets from a JSON file and add them to the list"
        >
          <Upload className="size-3" aria-hidden="true" />
          Import
        </button>
        <input
          ref={fileInput}
          type="file"
          accept="application/json,.json"
          aria-label="Import presets from a JSON file"
          className="preset-file"
          onChange={(e) => {
            void onImport(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>

      {error !== null && (
        <p className="deck-note preset-error" role="alert">
          {error}
        </p>
      )}
      {note !== null && error === null && <p className="deck-note">{note}</p>}
    </section>
  );
}
