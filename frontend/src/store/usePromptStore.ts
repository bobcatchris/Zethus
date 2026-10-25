// Saved Prompt Library — persisted in localStorage via Zustand.
// Bookmarked prompts survive reloads and can be exported/imported as JSON.
import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface SavedPrompt {
  id: string;
  title: string;
  prompt: string;
  negativePrompt?: string;
  tags: string[]; // e.g. ["Cinematic", "Portrait", "Cyberpunk"]
  aspectRatio?: string;
  createdAt: number;
}

export interface ImportResult {
  imported: number;
  skipped: number;
  error?: string;
}

interface PromptLibraryState {
  prompts: SavedPrompt[];
  savePrompt: (
    title: string,
    prompt: string,
    negative?: string,
    tags?: string[],
    aspect?: string,
  ) => SavedPrompt;
  deletePrompt: (id: string) => void;
  importPrompts: (json: string) => ImportResult;
  exportPrompts: () => string;
}

function makeId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `p_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

/** Coerce an untrusted parsed JSON entry into a SavedPrompt, or null. */
function coerceEntry(raw: unknown): SavedPrompt | null {
  if (typeof raw !== "object" || raw === null) return null;
  const r = raw as Record<string, unknown>;
  const prompt = typeof r.prompt === "string" ? r.prompt.trim() : "";
  const title =
    typeof r.title === "string" && r.title.trim() ? r.title.trim() : "Untitled";
  if (!prompt) return null;
  return {
    id: typeof r.id === "string" && r.id ? r.id : makeId(),
    title,
    prompt,
    negativePrompt:
      typeof r.negativePrompt === "string" && r.negativePrompt.trim()
        ? r.negativePrompt.trim()
        : undefined,
    tags: Array.isArray(r.tags)
      ? r.tags.filter((t): t is string => typeof t === "string").slice(0, 8)
      : [],
    aspectRatio: typeof r.aspectRatio === "string" ? r.aspectRatio : undefined,
    createdAt: typeof r.createdAt === "number" ? r.createdAt : Date.now(),
  };
}

export const usePromptStore = create<PromptLibraryState>()(
  persist(
    (set, get) => ({
      prompts: [],

      savePrompt: (title, prompt, negative, tags, aspect) => {
        const entry: SavedPrompt = {
          id: makeId(),
          title: title.trim() || "Untitled",
          prompt: prompt.trim(),
          negativePrompt:
            negative && negative.trim() ? negative.trim() : undefined,
          tags: tags ?? [],
          aspectRatio: aspect,
          createdAt: Date.now(),
        };
        set((state) => ({ prompts: [entry, ...state.prompts] }));
        return entry;
      },

      deletePrompt: (id) =>
        set((state) => ({ prompts: state.prompts.filter((p) => p.id !== id) })),

      importPrompts: (json) => {
        let parsed: unknown;
        try {
          parsed = JSON.parse(json);
        } catch {
          return { imported: 0, skipped: 0, error: "Not valid JSON" };
        }
        const list = Array.isArray(parsed)
          ? parsed
          : typeof parsed === "object" &&
              parsed !== null &&
              Array.isArray((parsed as { prompts?: unknown[] }).prompts)
            ? (parsed as { prompts: unknown[] }).prompts
            : null;
        if (!list) {
          return { imported: 0, skipped: 0, error: "Expected a JSON array of prompts" };
        }
        const existing = new Set(get().prompts.map((p) => p.id));
        const additions: SavedPrompt[] = [];
        let skipped = 0;
        for (const raw of list) {
          const entry = coerceEntry(raw);
          if (!entry || existing.has(entry.id)) {
            skipped += 1;
            continue;
          }
          existing.add(entry.id);
          additions.push(entry);
        }
        if (additions.length) {
          set((state) => ({ prompts: [...additions, ...state.prompts] }));
        }
        return { imported: additions.length, skipped };
      },

      exportPrompts: () =>
        JSON.stringify({ version: 1, exportedAt: Date.now(), prompts: get().prompts }, null, 2),
    }),
    { name: "zethus-prompt-library" },
  ),
);
