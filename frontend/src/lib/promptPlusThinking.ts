/**
 * Prompt+'s reasoning allowance as the Studio chooses it (handoff Section 5).
 *
 * "default" asks for nothing: the family's own allowances decide. "none" sends 0, which the core reads
 * as no thinking at all (the A/B and rollback control). "brief" sends 64 tokens. The choice is
 * presence-aware all the way to the core: "default" puts no field on the wire, so a job that chooses
 * it is the request it always was, while an explicit 0 survives every hop (a falsy `||` would turn it
 * back into "default").
 */
export const PROMPT_PLUS_THINKING = ["default", "none", "brief"] as const;
export type PromptPlusThinking = (typeof PROMPT_PLUS_THINKING)[number];

/** Brief thinking's allowance in tokens: the same number the core names (kBriefThinkingTokens). */
export const BRIEF_THINKING_TOKENS = 64;

export function isPromptPlusThinking(value: unknown): value is PromptPlusThinking {
  return typeof value === "string" && (PROMPT_PLUS_THINKING as readonly string[]).includes(value);
}

/** The allowance a choice puts on the wire: a number when it names one, `undefined` when it does not. */
export function promptPlusThinkingTokens(choice: PromptPlusThinking): number | undefined {
  if (choice === "none") return 0;
  if (choice === "brief") return BRIEF_THINKING_TOKENS;
  return undefined;
}
