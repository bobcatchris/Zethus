/**
 * `focusPrompt()`: put the text cursor in the prompt field. The field registers itself (`bindPromptField` is
 * its ref callback); a request that arrives while no field is on screen (the inspector is closed or a drawer
 * is shut) waits and is served the moment one mounts.
 */
let field: HTMLTextAreaElement | null = null;
let waiting = false;

function place(el: HTMLTextAreaElement): void {
  el.focus({ preventScroll: true });
  const end = el.value.length;
  try {
    el.setSelectionRange(end, end);
  } catch {
    /* an input type without a caret */
  }
}

/** Ref callback of the prompt textarea. */
export function bindPromptField(el: HTMLTextAreaElement | null): void {
  field = el;
  if (el !== null && waiting) {
    waiting = false;
    place(el);
  }
}

/** Whether a prompt field is mounted right now. */
export function hasPromptField(): boolean {
  return field !== null && field.isConnected;
}

/** Cursor into the prompt, at the end of whatever is written. Returns false when no field is mounted (the request waits). */
export function focusPrompt(): boolean {
  if (field !== null && field.isConnected) {
    place(field);
    return true;
  }
  waiting = true;
  return false;
}
