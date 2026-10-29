/**
 * Who owns the keyboard right now (Z-122, Lead-QA's second Z-059 nit).
 *
 * The shell's chords are window-level listeners: Ctrl+B folds the sidebar, Shift+Z steps into Cinema mode,
 * Escape leaves it. All three are wrong while an overlay is open - the mask editor, All Media, the prompt
 * library, the settings popover - because the overlay is what the user is looking at, and a keystroke meant
 * for it must not also rearrange the shell behind it.
 *
 * The rule is one function so both listeners cannot drift apart: `lib/useShell.ts` owns Ctrl+B and Escape and
 * re-exports this, and the Shift+Z listener in `store/useLayoutStore.ts` asks the same question. It lives in
 * its own leaf module rather than in `useShell.ts` because `useLayoutStore` is imported by `useShell`, and
 * importing back would make a cycle.
 *
 * An overlay counts as open when either
 *   - a `[role="dialog"]` or `[aria-modal="true"]` element is mounted, or
 *   - focus sits inside one (an overlay that renders its panel without a role still holds focus).
 *
 * Everything here is a no-op outside a browser, so the probes can import it in node.
 */

const OVERLAY_SELECTOR = '[role="dialog"], [aria-modal="true"]';

/** True while a modal or dialog is mounted or holds focus: window-level chords must stand down. */
export function modalOwnsKeyboard(): boolean {
  if (typeof document === "undefined") return false;
  if (document.querySelector(OVERLAY_SELECTOR) !== null) return true;
  const active = document.activeElement;
  if (active === null || active === undefined) return false;
  return typeof active.closest === "function" && active.closest(OVERLAY_SELECTOR) !== null;
}
