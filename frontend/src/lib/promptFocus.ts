/**
 * `focusPrompt()`: put the text cursor in the prompt field. The field registers itself (`bindPromptField` is
 * its ref callback). The inspector that holds it may be folded away or a closed drawer; it registers how to
 * open it (`bindPromptOpener`), a request that finds the field out of reach opens it and tries again once it
 * is on screen, and one that finds no field at all waits and is served the moment one mounts.
 */
let field: HTMLTextAreaElement | null = null;
let waiting = false;
let opener: (() => void) | null = null;

/** Delays, in ms, at which a request the field could not serve is tried again after the opener ran: once the
 *  inspector has been drawn, and once its slide has ended. */
const RETRY_MS = [60, 450] as const;

/** Cursor to the end of the text. False when the field would not take focus (it is not on screen). */
function place(el: HTMLTextAreaElement): boolean {
  el.focus({ preventScroll: true });
  if (typeof document !== "undefined" && document.activeElement !== el) return false;
  const end = el.value.length;
  try {
    el.setSelectionRange(end, end);
  } catch {
    /* an input type without a caret */
  }
  return true;
}

/** Ref callback of the prompt textarea. */
export function bindPromptField(el: HTMLTextAreaElement | null): void {
  field = el;
  if (el !== null && waiting && place(el)) waiting = false;
}

/** Registers how to open the panel that holds the prompt (null when it is gone). */
export function bindPromptOpener(open: (() => void) | null): void {
  opener = open;
}

/** Whether a prompt field is mounted right now. */
export function hasPromptField(): boolean {
  return field !== null && field.isConnected;
}

function retry(): void {
  if (waiting && field !== null && field.isConnected && place(field)) waiting = false;
}

/**
 * Cursor into the prompt, at the end of whatever is written. Returns false when the field could not take it
 * right now (none mounted, or its panel is folded away): the request waits, the panel is asked to open, and the
 * cursor goes in as soon as the field can have it.
 */
export function focusPrompt(): boolean {
  if (field !== null && field.isConnected && place(field)) {
    waiting = false;
    return true;
  }
  waiting = true;
  if (opener !== null) {
    opener();
    for (const delay of RETRY_MS) setTimeout(retry, delay);
  }
  return false;
}
