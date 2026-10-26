import { create } from "zustand";
import { persist } from "zustand/middleware";

// Decline HMR so theme edits reload cleanly instead of leaving the React
// tree subscribed to a stale store instance (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Dual-theme engine for Zethus Studio.
 * - "dark"  -> Cinema Obsidian (default): obsidian console, neon telemetry.
 * - "light" -> Editorial Studio: crisp slate-zinc daylight workspace.
 * - "system"-> follows the OS `prefers-color-scheme` preference live.
 *
 * The resolved theme toggles the `dark` class on <html> (Tailwind class
 * strategy) and syncs `color-scheme` so native scrollbars/inputs match.
 * index.html repeats this resolution pre-paint to avoid a flash.
 */

export type ThemePreference = "light" | "dark" | "system";
export type ResolvedTheme = "light" | "dark";

export const THEME_STORAGE_KEY = "zethus-theme-storage";

interface ThemeState {
  /** User preference (persisted). */
  theme: ThemePreference;
  /** Concrete theme currently applied ("dark" for Cinema Obsidian, "light" for Editorial Studio). */
  resolvedTheme: ResolvedTheme;
  setTheme: (theme: ThemePreference) => void;
}

function systemPrefersDark(): boolean {
  return (
    typeof window !== "undefined" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
  );
}

function resolveTheme(theme: ThemePreference): ResolvedTheme {
  if (theme === "system") return systemPrefersDark() ? "dark" : "light";
  return theme;
}

function applyThemeToDocument(resolved: ResolvedTheme): void {
  if (typeof document === "undefined") return;
  document.documentElement.classList.toggle("dark", resolved === "dark");
  document.documentElement.style.colorScheme = resolved;
  // a phone's browser bar takes the page's ground colour (the same two values as --ground in index.css)
  document
    .querySelector('meta[name="theme-color"]')
    ?.setAttribute("content", resolved === "dark" ? "#0a0a0a" : "#f4f4f4");
}

export const useThemeStore = create<ThemeState>()(
  persist(
    (set) => ({
      theme: "dark",
      resolvedTheme: "dark",
      setTheme: (theme) => {
        const resolvedTheme = resolveTheme(theme);
        applyThemeToDocument(resolvedTheme);
        set({ theme, resolvedTheme });
      },
    }),
    {
      name: THEME_STORAGE_KEY,
      partialize: (state) => ({ theme: state.theme }),
    }
  )
);

if (typeof window !== "undefined") {
  // localStorage persist rehydrates synchronously on store creation, so
  // re-resolve once here to cover the first render after hydration.
  const initial = resolveTheme(useThemeStore.getState().theme);
  useThemeStore.setState({ resolvedTheme: initial });
  applyThemeToDocument(initial);

  // While following "system", react to OS theme changes instantly.
  window
    .matchMedia("(prefers-color-scheme: dark)")
    .addEventListener("change", () => {
      const { theme } = useThemeStore.getState();
      if (theme === "system") {
        const resolved = resolveTheme("system");
        applyThemeToDocument(resolved);
        useThemeStore.setState({ resolvedTheme: resolved });
      }
    });
}
