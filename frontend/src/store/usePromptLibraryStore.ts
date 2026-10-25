import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  AspectRatioPreset,
  CameraMotion,
  SavedPrompt,
} from "@/types/canvas";

// Store modules must never hot-swap in place (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Prompt Library — saved prompts with text search, tag filtering, and
 * bookmarks, persisted to localStorage. `loadPrompt` is the data half of
 * "Apply to Selection": the UI layer writes the returned prompt into the
 * selected canvas node via `useCanvasStore.updateNode`.
 */

export const LIBRARY_TAGS = [
  "Cinematic",
  "Portrait",
  "Landscape",
  "Sci-Fi",
  "Anime",
] as const;

export type LibraryTag = (typeof LIBRARY_TAGS)[number];

interface PromptLibraryStoreState {
  savedPrompts: SavedPrompt[];
  searchQuery: string;
  /** Active tag filter — "All" disables tag filtering. */
  activeTag: string;

  savePrompt: (
    title: string,
    prompt: string,
    negative?: string,
    aspect?: AspectRatioPreset,
    tags?: string[],
    cameraMotion?: CameraMotion
  ) => SavedPrompt;
  deletePrompt: (id: string) => void;
  toggleBookmark: (id: string) => void;
  /** Returns the prompt (and bumps it to the top of recency) or undefined. */
  loadPrompt: (id: string) => SavedPrompt | undefined;

  setSearchQuery: (query: string) => void;
  setActiveTag: (tag: string) => void;
}

function makeId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `sp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

const SEED_PROMPTS: SavedPrompt[] = [
  {
    id: "seed-neon-rooftop",
    title: "Neon Rain Rooftop",
    prompt:
      "cinematic noir rooftop in neon rain, lone figure in a long coat, reflections in puddles, anamorphic flare, moody teal and magenta grade",
    negativePrompt: "blurry, daylight, cartoon, watermark",
    tags: ["Cinematic", "Sci-Fi"],
    isBookmarked: true,
    aspectRatio: "16:9",
    cameraMotion: "zoom_in",
    createdAt: Date.now() - 86400000 * 6,
  },
  {
    id: "seed-studio-portrait",
    title: "Studio Portrait — Soft Light",
    prompt:
      "studio portrait, soft key light with gentle falloff, shallow depth of field, natural skin texture, neutral seamless backdrop",
    negativePrompt: "harsh flash, distorted hands, oversaturated",
    tags: ["Portrait"],
    isBookmarked: false,
    aspectRatio: "4:3",
    cameraMotion: "static",
    createdAt: Date.now() - 86400000 * 5,
  },
  {
    id: "seed-alpine-dawn",
    title: "Alpine Dawn Pan",
    prompt:
      "alpine valley at dawn, mist rolling between ridgelines, slow pan revealing a frozen lake, golden rim light, ultra wide",
    tags: ["Landscape"],
    isBookmarked: true,
    aspectRatio: "2.39:1",
    cameraMotion: "pan_right",
    createdAt: Date.now() - 86400000 * 4,
  },
  {
    id: "seed-orbital-dock",
    title: "Orbital Dock Sunrise",
    prompt:
      "orbital docking ring at sunrise, earth terminator line glowing below, slow orbit around the station, hard specular highlights, hard sci-fi realism",
    negativePrompt: "lens dirt, fantasy, painterly",
    tags: ["Sci-Fi", "Cinematic"],
    isBookmarked: false,
    aspectRatio: "2.39:1",
    cameraMotion: "orbit_left",
    createdAt: Date.now() - 86400000 * 3,
  },
  {
    id: "seed-anime-duel",
    title: "Rooftop Duel — Anime",
    prompt:
      "anime style rooftop duel at sunset, dramatic wind, speed lines, cel shaded, vivid oranges against deep indigo sky",
    tags: ["Anime"],
    isBookmarked: false,
    aspectRatio: "16:9",
    cameraMotion: "tilt_up",
    createdAt: Date.now() - 86400000 * 2,
  },
  {
    id: "seed-meadow-golden-hour",
    title: "Golden Hour Meadow",
    prompt:
      "meadow of tall grass at golden hour, backlit seed heads drifting, gentle dolly forward, warm honey grade, 35mm film grain",
    tags: ["Landscape", "Cinematic"],
    isBookmarked: false,
    aspectRatio: "16:9",
    cameraMotion: "zoom_in",
    createdAt: Date.now() - 86400000,
  },
];

export const usePromptLibraryStore = create<PromptLibraryStoreState>()(
  persist(
    (set, get) => ({
      savedPrompts: SEED_PROMPTS,
      searchQuery: "",
      activeTag: "All",

      savePrompt: (title, prompt, negative, aspect, tags, cameraMotion) => {
        const entry: SavedPrompt = {
          id: makeId(),
          title: title.trim() || "Untitled",
          prompt: prompt.trim(),
          negativePrompt:
            negative && negative.trim() ? negative.trim() : undefined,
          tags: tags ?? [],
          isBookmarked: false,
          aspectRatio: aspect ?? "16:9",
          cameraMotion,
          createdAt: Date.now(),
        };
        set((state) => ({ savedPrompts: [entry, ...state.savedPrompts] }));
        return entry;
      },

      deletePrompt: (id) =>
        set((state) => ({
          savedPrompts: state.savedPrompts.filter((p) => p.id !== id),
        })),

      toggleBookmark: (id) =>
        set((state) => ({
          savedPrompts: state.savedPrompts.map((p) =>
            p.id === id ? { ...p, isBookmarked: !p.isBookmarked } : p
          ),
        })),

      loadPrompt: (id) => {
        const found = get().savedPrompts.find((p) => p.id === id);
        return found;
      },

      setSearchQuery: (query) => set({ searchQuery: query }),
      setActiveTag: (tag) => set({ activeTag: tag }),
    }),
    {
      name: "zethus-prompt-library-v2",
      partialize: (state) => ({ savedPrompts: state.savedPrompts }),
      merge: (persisted, current) => {
        // Seeds only fill an empty library; once the user has saved or the
        // persisted list exists, their library wins.
        const saved =
          persisted && typeof persisted === "object"
            ? (persisted as { savedPrompts?: SavedPrompt[] }).savedPrompts
            : undefined;
        return {
          ...current,
          ...(saved && saved.length > 0 ? { savedPrompts: saved } : {}),
        };
      },
    }
  )
);

/** Title+description text match against the current search query. */
export function matchesSearch(prompt: SavedPrompt, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  return (
    prompt.title.toLowerCase().includes(q) ||
    prompt.prompt.toLowerCase().includes(q)
  );
}

/** Combined tag + text filter used by the library modal. */
export function selectFilteredPrompts(state: {
  savedPrompts: SavedPrompt[];
  searchQuery: string;
  activeTag: string;
}): SavedPrompt[] {
  const tag = state.activeTag;
  return state.savedPrompts.filter(
    (p) =>
      (tag === "All" || p.tags.includes(tag)) &&
      matchesSearch(p, state.searchQuery)
  );
}
