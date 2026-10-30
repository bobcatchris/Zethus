// The user's saved presets (Z-166). A thin, persisted list; every rule about what a preset *is* lives in
// `@/lib/presets`, so this file only answers "which ones are there" and "keep them across a reload".
//
// Persistence is the composer store's own pattern (Z-032): the same store is loaded in Node by
// `probe_user_presets.mjs`, where `localStorage` does not exist, and without a stand-in the persist middleware
// warns on every write. `partialize` keeps only the list - the actions are functions and cannot be stored.
import { create } from "zustand";
import { createJSONStorage, persist, type StateStorage } from "zustand/middleware";
import {
  PRESET_VERSION,
  captureConfig,
  makePreset,
  mergePresets,
  parsePresets,
  presetName,
  serializePresets,
  sortPresets,
  type ImportResult,
  type PresetConfig,
  type PresetInput,
  type UserPreset,
} from "@/lib/presets";

// Decline HMR so store edits reload cleanly (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/** A context with no storage: Node, where the probes run. */
const noStorage: StateStorage = {
  getItem: () => null,
  setItem: () => undefined,
  removeItem: () => undefined,
};

/** The result of a save: the preset, or the reason it was refused (an empty name is the common one). */
export type SaveResult = { ok: true; preset: UserPreset } | { ok: false; reason: string };

interface PresetState {
  presets: UserPreset[];
  /** Save the current setup under a name. The name is the only thing that can be refused. */
  save: (name: string, config: PresetInput) => SaveResult;
  remove: (id: string) => void;
  /** Replace the whole list, newest first (used by an import and by a test). */
  replaceAll: (presets: UserPreset[]) => void;
  /** Fold a preset file in. Throws only when the file is not a preset file at all. */
  importText: (text: string) => ImportResult;
  /** The current list as the file the Export button downloads. */
  exportText: () => string;
  clear: () => void;
}

function newId(): string {
  const c = globalThis.crypto as Crypto | undefined;
  if (c && typeof c.randomUUID === "function") return c.randomUUID();
  return `preset-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`;
}

export const usePresetStore = create<PresetState>()(
  persist(
    (set, get) => ({
      presets: [],

      save: (name, config) => {
        let clean: string;
        try {
          clean = presetName(name);
        } catch (error) {
          return { ok: false, reason: error instanceof Error ? error.message : "That name cannot be used." };
        }
        const preset = makePreset(clean, captureConfig(config), newId(), new Date().toISOString());
        // Saving under a name that already exists updates that preset instead of stacking a twin: the second
        // save is the user saying "this is what that preset means now".
        // The stored name is kept on an update, not re-cased to what was just typed: the name is the key the
        // user matched, and a label that shifts case under them reads as a rename they did not ask for.
        const existing = get().presets.find((p) => p.name.toLowerCase() === clean.toLowerCase());
        const stored = existing ? { ...preset, id: existing.id, name: existing.name } : preset;
        const next = existing
          ? get().presets.map((p) => (p.id === existing.id ? stored : p))
          : [...get().presets, stored];
        set({ presets: sortPresets(next) });
        return { ok: true, preset: stored };
      },

      remove: (id) => set({ presets: get().presets.filter((p) => p.id !== id) }),

      replaceAll: (presets) => set({ presets: sortPresets(presets) }),

      importText: (text) => {
        const read = parsePresets(text);
        const merged = mergePresets(get().presets, read.presets);
        set({ presets: sortPresets(merged.presets) });
        return {
          presets: merged.presets,
          added: merged.added,
          replaced: merged.replaced,
          rejected: read.rejected,
        };
      },

      exportText: () => serializePresets(get().presets),

      clear: () => set({ presets: [] }),
    }),
    {
      name: "zethus-presets",
      version: PRESET_VERSION,
      storage: createJSONStorage(() =>
        typeof window === "undefined" ? noStorage : window.localStorage
      ),
      partialize: (state) => ({ presets: state.presets }),
      // A stored row this build cannot read is dropped rather than left to break the list on every load.
      merge: (persisted, current) => {
        const stored = (persisted ?? {}) as Partial<PresetState>;
        const rows = Array.isArray(stored.presets) ? stored.presets : [];
        const readable = rows.filter(
          (p): p is UserPreset =>
            typeof p === "object" && p !== null && typeof (p as UserPreset).id === "string" &&
            typeof (p as UserPreset).name === "string" && typeof (p as UserPreset).config === "object"
        );
        return { ...current, presets: sortPresets(readable.map((p) => ({ ...p, config: captureConfig(p.config) }))) };
      },
    }
  )
);
