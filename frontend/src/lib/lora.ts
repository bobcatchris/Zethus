/**
 * The LoRA stack: up to three adapters loaded together, each with its own weight (BOARD Z-031).
 *
 * A stack is conditioning, like the style chips: the adapters are already on disk, and what the studio decides is
 * which ones a run asks for and how strongly. The rules are here, pure, so the drawer's readout, the slider's
 * clamping and the request body all come from the same functions (`tools/ops/probe_lora_drawer.mjs`).
 *
 * Weights run -1.0 … 2.0: negative inverts the adapter's effect (useful for a style you want to push away from),
 * above 1.0 over-applies it. The engine's own convention is the same range, and the step is 0.05 so the slider
 * cannot produce a number the readout would have to round.
 */
import type { ModelInfo } from "@/types/zethus";

export const LORA_WEIGHT_MIN = -1;
export const LORA_WEIGHT_MAX = 2;
export const LORA_WEIGHT_STEP = 0.05;
/** Three at once is the engine's own limit for a stack that still renders at a sane speed. */
export const MAX_LORAS = 3;

/** One adapter in the stack. `id` is the catalogue's `model_id`, which is what the wire carries. */
export interface LoraStackEntry {
  id: string;
  weight: number;
}

const roundToStep = (value: number): number =>
  Math.round(value / LORA_WEIGHT_STEP) * LORA_WEIGHT_STEP;

/**
 * A weight brought into range and onto the step: clamped to -1 … 2, rounded to 0.05, and never NaN (a slider
 * dragged onto a non-number keeps its previous value rather than clearing the row).
 */
export function clampLoraWeight(weight: number, fallback = 1): number {
  // NaN is the only value with no answer (a slider dragged onto nothing): it keeps the row's previous weight.
  // ±Infinity does have one - the end of the range - so it is clamped like any other out-of-range number.
  if (Number.isNaN(weight)) return clampLoraWeight(fallback, 1);
  const clamped = Math.min(LORA_WEIGHT_MAX, Math.max(LORA_WEIGHT_MIN, weight));
  // toFixed kills the float noise that Math.round leaves behind (0.15000000000000002)
  return Number(roundToStep(clamped).toFixed(2));
}

/** The weight as the readout shows it: two decimals, a sign only when it is negative ("-0.35", "1.00"). */
export function formatLoraWeight(weight: number): string {
  const value = clampLoraWeight(weight, 0);
  return value.toFixed(2);
}

/** A catalogue entry that can be stacked: the gateway marks LoRA files with `role: "lora"`. */
export function isLoraModel(model: ModelInfo | null | undefined): boolean {
  return !!model && model.role === "lora";
}

/**
 * The LoRAs the dropdown offers: every catalogue entry the gateway calls a LoRA, A-Z by id. A gateway that has no
 * LoRA files sends none, and the drawer says so rather than offering something else (a scene-embedding adapter or
 * a checkpoint is not a stackable LoRA, and guessing by file name would put the wrong files in the list).
 */
export function loraCatalogue(models: readonly ModelInfo[]): ModelInfo[] {
  return models
    .filter(isLoraModel)
    .slice()
    .sort((a, b) => a.model_id.localeCompare(b.model_id));
}

/** The stack with `id` added at the end, or unchanged when it is already there or the stack is full. */
export function addLora(stack: readonly LoraStackEntry[], id: string, weight = 1): LoraStackEntry[] {
  const clean = (id ?? "").trim();
  if (clean.length === 0) return [...stack];
  if (stack.length >= MAX_LORAS) return [...stack];
  if (stack.some((entry) => entry.id === clean)) return [...stack];
  return [...stack, { id: clean, weight: clampLoraWeight(weight, 1) }];
}

/** The stack without that adapter. */
export function removeLora(stack: readonly LoraStackEntry[], id: string): LoraStackEntry[] {
  return stack.filter((entry) => entry.id !== id);
}

/** One adapter's weight changed (clamped); an id that is not in the stack changes nothing. */
export function setLoraWeight(
  stack: readonly LoraStackEntry[],
  id: string,
  weight: number
): LoraStackEntry[] {
  return stack.map((entry) =>
    entry.id === id ? { ...entry, weight: clampLoraWeight(weight, entry.weight) } : entry
  );
}

/** One adapter of the stack, or null. */
export function loraById(stack: readonly LoraStackEntry[], id: string): LoraStackEntry | null {
  return stack.find((entry) => entry.id === id) ?? null;
}

/** How many adapters are at full strength, and how many are muted (weight 0). */
export interface LoraStackSummary {
  count: number;
  muted: number;
  /** Mean weight of the adapters that are not muted, for the drawer's one-line summary. */
  meanWeight: number;
}

export function loraStackSummary(stack: readonly LoraStackEntry[]): LoraStackSummary {
  const active = stack.filter((entry) => entry.weight !== 0);
  const mean = active.length === 0 ? 0 : active.reduce((sum, entry) => sum + entry.weight, 0) / active.length;
  return { count: stack.length, muted: stack.length - active.length, meanWeight: Number(mean.toFixed(2)) };
}

/** "2 LoRAs · 1.05 avg" (or "No LoRAs"), for the drawer's header. */
export function describeLoraStack(stack: readonly LoraStackEntry[]): string {
  if (stack.length === 0) return "No LoRAs";
  const summary = loraStackSummary(stack);
  const label = summary.count === 1 ? "1 LoRA" : `${summary.count} LoRAs`;
  if (summary.muted === summary.count) return `${label} · all muted`;
  return `${label} · ${summary.meanWeight.toFixed(2)} avg`;
}

/** What `POST /api/v1/generate` receives: the id and the weight, in stack order. */
export function loraPayload(stack: readonly LoraStackEntry[]): { id: string; weight: number }[] {
  return stack.map((entry) => ({ id: entry.id, weight: clampLoraWeight(entry.weight, 1) }));
}

/**
 * The entries of a stored stack, as far as they can be read: an entry with no id is dropped, duplicates keep the
 * first, the list is cut to `MAX_LORAS`, and every weight is clamped again. Never throws.
 */
export function readLoraStack(value: unknown): LoraStackEntry[] {
  if (!Array.isArray(value)) return [];
  const stack: LoraStackEntry[] = [];
  const seen = new Set<string>();
  for (const raw of value) {
    if (stack.length >= MAX_LORAS) break;
    if (typeof raw !== "object" || raw === null) continue;
    const record = raw as { id?: unknown; weight?: unknown };
    const id = typeof record.id === "string" ? record.id.trim() : "";
    if (id.length === 0 || seen.has(id)) continue;
    seen.add(id);
    const weight = typeof record.weight === "number" ? record.weight : 1;
    stack.push({ id, weight: clampLoraWeight(weight, 1) });
  }
  return stack;
}
