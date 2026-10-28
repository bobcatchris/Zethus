import { create } from "zustand";
import { createJSONStorage, persist, type StateStorage } from "zustand/middleware";
import {
  addLora,
  readLoraStack,
  removeLora,
  setLoraWeight,
  type LoraStackEntry,
} from "@/lib/lora";

// Decline HMR so store edits reload cleanly instead of leaving the React tree subscribed to a stale instance.
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * The LoRA stack (BOARD Z-031): which adapters the next run asks for, and how strongly. Persisted under
 * `zethus-lora` — a stack is a look the user is building, so it should survive a reload the way the model, the
 * styles and the camera move do.
 *
 * The store holds the stack and nothing else; every rule (the three-adapter limit, the -1 … 2 range, the 0.05
 * step) lives in `lib/lora.ts`, so the drawer, the readout and the request body cannot disagree.
 */
interface LoraStoreState {
  stack: LoraStackEntry[];
  /** Add an adapter at weight 1; false when it is already stacked or the stack is full. */
  add: (id: string, weight?: number) => boolean;
  remove: (id: string) => void;
  /** Set one adapter's weight; the value is clamped and snapped to the step. */
  setWeight: (id: string, weight: number) => void;
  clear: () => void;
}

/**
 * Storage for a context that has none: the probe loads this module in Node, where `localStorage` is absent and
 * the persist middleware would warn on every write.
 */
const noStorage: StateStorage = {
  getItem: () => null,
  setItem: () => undefined,
  removeItem: () => undefined,
};

export const useLoraStore = create<LoraStoreState>()(
  persist(
    (set, get) => ({
      stack: [],

      add: (id, weight) => {
        const before = get().stack;
        const next = addLora(before, id, weight ?? 1);
        if (next.length === before.length) return false;
        set({ stack: next });
        return true;
      },

      remove: (id) => set((state) => ({ stack: removeLora(state.stack, id) })),

      setWeight: (id, weight) => set((state) => ({ stack: setLoraWeight(state.stack, id, weight) })),

      clear: () => set({ stack: [] }),
    }),
    {
      name: "zethus-lora",
      version: 1,
      storage: createJSONStorage(() =>
        typeof window === "undefined" ? noStorage : window.localStorage
      ),
      partialize: (state) => ({ stack: state.stack }),
      merge: (persisted, current) => {
        const stored = (persisted ?? {}) as { stack?: unknown };
        return { ...current, stack: readLoraStack(stored.stack) };
      },
    }
  )
);
