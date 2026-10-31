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

/**
 * The store's own folder for an adapter: `loras/<folder>/<file>` -> `<folder>`.
 *
 * The gateway publishes a LoRA with `engine_family: null` (engine_bridge.py:696-698 - a LoRA is not a pipeline),
 * so the folder is the only family fact the catalogue actually carries. It is the store's own layout, not a guess
 * from a file name: `loras/krea2/...`, `loras/ltx2/...`, `loras/minimax_h3/...`. A file sitting directly in
 * `loras/` has no folder and is therefore never filtered out.
 */
export function loraFolder(model: ModelInfo | null | undefined): string | null {
  if (!isLoraModel(model)) return null;
  const parts = (model?.relative_path ?? "").split("/").filter((part) => part.length > 0);
  if (parts.length < 3) return null;
  const root = parts[0].toLowerCase();
  if (root !== "loras" && root !== "lora") return null;
  return parts[1].toLowerCase();
}

/**
 * Which engine families each store folder's adapters are made for.
 *
 * This table is the one place a folder name is turned into engine families, and it is deliberately explicit
 * rather than a prefix match: `ltx2` would prefix-match `ltx25_distilled` but `minimax_h3` shares no prefix with
 * `h3_fl2va`, and a rule that works for one and not the other is worse than six lines. A folder that is not
 * listed here is *unknown*, and unknown adapters are always shown - hiding an adapter this build has no opinion
 * about would be a worse failure than showing one that does not apply.
 */
export const LORA_FOLDERS: Readonly<Record<string, readonly string[]>> = {
  krea2: ["krea_noct"],
  ltx2: ["ltx23_distilled", "ltx23_uncensored", "ltx25_distilled", "ltx25_uncensored"],
  minimax_h3: ["h3_eros", "h3_fl2va", "h3_fasth3_omni"],
  qwen21: ["qwen21_base", "qwen21_turbo"],
  wan: ["wan22"],
  wan_i2v: ["wan22"],
};

/** How an adapter stands to the model on screen: made for it, unknown, or made for another family. */
export type LoraFit = "family" | "unknown" | "other";

export function loraFit(
  model: ModelInfo | null | undefined,
  family: string | null | undefined
): LoraFit {
  const folder = loraFolder(model);
  if (folder === null) return "unknown";
  if (family === null || family === undefined || family === "") return "unknown";
  const families = LORA_FOLDERS[folder];
  if (families === undefined) return "unknown";
  return families.includes(family) ? "family" : "other";
}

/**
 * True when the checkpoint's route cannot carry a LoRA stack at all.
 *
 * The core refuses any non-empty `loras` list on the routes it serves, in its own words twice: "conditioning
 * inputs (images, guides, mask, LoRAs) are not defined by this route" (`native/core/src/ipc_engine.cpp:447`) and
 * "conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route" (`:506`). A `legacy` job
 * is the Python worker, where `_profile_pipe` attaches the adapters at load time (`engine_bridge.py:1267-1282`).
 *
 * So a stack on a native or hybrid checkpoint is a job that fails at the core after the queue wait, and the
 * drawer has to say so *before* the run. `probe_lora_drawer.mjs` pins this to the core's own sentence: the day a
 * route accepts adapters, the probe fails and this warning has to go rather than quietly outlive its reason.
 *
 * A route the gateway did not publish (an older gateway) makes no claim either way.
 */
export function routeRefusesLoras(route: { mode?: string } | null | undefined): boolean {
  if (route === null || route === undefined) return false;
  return route.mode === "native" || route.mode === "hybrid";
}

/** What the drawer is asked to show. */
export interface LoraFilter {
  /** The selected checkpoint's engine family; null while the catalogue has not named one. */
  family?: string | null;
  /** Free text: every whitespace-separated term must appear in the id or the folder. */
  query?: string;
  /** "family" hides adapters made for another family; "all" shows everything the store holds. */
  scope?: "family" | "all";
}

/**
 * The adapters the drawer offers. The scope narrows to the active family (unknown adapters stay: see
 * `LORA_FOLDERS`), the query narrows further, and the result keeps the catalogue's A-Z order so a chip does not
 * move when a filter changes. Matching is case-insensitive and on the id *and* the folder, because "krea" is how
 * a person refers to the four adapters whose ids all start with `krea2_`.
 */
export function filterLoras(
  models: readonly ModelInfo[],
  filter: LoraFilter = {}
): ModelInfo[] {
  const scope = filter.scope ?? "all";
  const family = filter.family ?? null;
  // The scope only hides where the table has an opinion. A family no folder is made for (`sulphur` today: the
  // store has no folder for it) would otherwise show "0 of 88", which reads as "nothing works here" rather than
  // "this build has nothing to say about that family".
  const known = family !== null && Object.values(LORA_FOLDERS).some((list) => list.includes(family));
  const terms = (filter.query ?? "")
    .toLowerCase()
    .split(/\s+/)
    .filter((term) => term.length > 0);
  return loraCatalogue(models).filter((model) => {
    if (scope === "family" && known && loraFit(model, family) === "other") return false;
    if (terms.length === 0) return true;
    const haystack = `${model.model_id} ${loraFolder(model) ?? ""}`.toLowerCase();
    return terms.every((term) => haystack.includes(term));
  });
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
