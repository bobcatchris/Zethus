/**
 * Reuse a prompt from an earlier shot (owner msg-35: "no way to copy old prompt from prior generations").
 *
 * A shot keeps the prompt it was rendered with, but the Studio gave no way to take it back out: the text could be read on the stage bar
 * and nowhere else. Two ways out, both on the stage bar of the selected shot: "Use prompt" puts it into the prompt box (so a new
 * render can start from it and change a word), and "Copy" puts it on the clipboard.
 *
 * Pure apart from `copyText`, so the probe drives these directly (`tools/ops/probe_reuse_prompt.mjs`).
 */

/** What "Use prompt" sets: the prompt, and the negative prompt only when the shot recorded one. Null when the shot has no prompt. */
export interface PromptToReuse {
  prompt: string;
  negativePrompt: string | null;
}

export function promptToReuse(item: { prompt?: string | null; negativePrompt?: string | null }): PromptToReuse | null {
  const prompt = typeof item.prompt === "string" ? item.prompt : "";
  if (prompt.trim() === "") return null;
  const negative = typeof item.negativePrompt === "string" ? item.negativePrompt : "";
  // A shot that recorded no negative prompt leaves the box as it is: wiping the owner's current negative to reuse a prompt would
  // be a loss nobody asked for.
  return { prompt, negativePrompt: negative.trim() === "" ? null : negative };
}

/** Put `text` on the clipboard. True when it got there. The async API needs a secure context (localhost counts); the fallback is
 *  the old select-and-copy for a page served any other way. */
export async function copyText(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* fall through to the select-and-copy */
    }
  }
  if (typeof document === "undefined") return false;
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  document.body.removeChild(area);
  return ok;
}
