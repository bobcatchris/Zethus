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
import type { CoreVerdict, ModelInfo } from "@/types/zethus";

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
  krea2: ["krea_noct", "krea2_turbo", "krea2_raw"],
  ltx2: ["ltx23_distilled", "ltx23_uncensored", "ltx25_distilled", "ltx25_uncensored"],
  minimax_h3: ["h3_eros", "h3_fl2va", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8"],
  qwen21: ["qwen21_base", "qwen21_turbo", "qwen21_noctq"],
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
 * How the core's door stands to one adapter on one family (Z-216).
 *
 * `fits` and `refused` are the core's answers, relayed by the gateway; `unasked` is the absence of an answer and
 * must never be read as a fit. The distinction matters because the folder table above is a guess about a *store
 * layout*, while this is the verdict of the code that will actually load the weights - and the two disagree:
 * measured on `ltx25_distilled`, 39 adapters sit in the folder made for it and the core refuses 2 of them.
 */
export type DoorFit = "fits" | "refused" | "unasked";

/**
 * The core's verdict for this adapter on this family, or null when it was never asked. A malformed entry (no
 * boolean `fit`) is treated as no answer rather than as a refusal, so a gateway bug cannot turn into an accusation
 * the core never made.
 */
export function coreVerdict(
  model: ModelInfo | null | undefined,
  family: string | null | undefined
): CoreVerdict | null {
  if (!isLoraModel(model)) return null;
  if (family === null || family === undefined || family === "") return null;
  const table = model?.core_verdicts;
  if (table === null || table === undefined || typeof table !== "object") return null;
  const entry = table[family];
  if (entry === null || entry === undefined || typeof entry.fit !== "boolean") return null;
  return { fit: entry.fit, reason: typeof entry.reason === "string" ? entry.reason : "" };
}

/**
 * How much of the store the core has actually answered for this family (Z-269).
 *
 * The gateway inspects at most `_CORE_VERDICT_BUDGET` (adapter, family) pairs per catalogue read and caches them
 * in memory, so a *fresh* gateway answers the first few adapters and calls the rest "unasked" until something
 * reads the catalogue again. The Studio reads it once on mount, so without a second read the door gate covers six
 * of eighty-eight adapters and the other eighty-two are silently unknown. This is the number that makes that
 * visible, and the drawer's "ask the core" action is what moves it.
 *
 * A family the gateway has not named (no checkpoint selected yet) has no question to ask: `total` is still the
 * store's size, but every adapter is "unanswered" for a reason that is not the budget's.
 */
export interface DoorCoverage {
  /** Adapters the core has a verdict for, for this family. */
  answered: number;
  /** Adapters in the store. */
  total: number;
  /** Adapters still without a verdict - what "ask the core" would go and get. */
  missing: number;
  /** Of `missing`, the ones the gateway says the core is inspecting right now (Z-297). */
  pending: number;
}

export function doorCoverage(
  models: readonly ModelInfo[],
  family: string | null | undefined
): DoorCoverage {
  const all = loraCatalogue(models);
  const answered = all.filter((model) => coreVerdict(model, family) !== null).length;
  const pending = all.filter(
    (model) => coreVerdict(model, family) === null && coreVerdictPending(model, family)
  ).length;
  return { answered, total: all.length, missing: all.length - answered, pending };
}

/**
 * True when the gateway says the core is *still inspecting* this adapter (Z-297).
 *
 * The catalogue now serves a row it has not finished inspecting as `core_verdicts[family].pending == true` with no
 * `fit` key - deliberately distinct from an **absent** block, which still means "no core is connected, nobody will
 * ask". Reading both as "unasked" tells the user the opposite thing in each case: one is "wait, it is being
 * computed", the other is "nothing is going to happen". `coreVerdict` keeps returning null for a pending row, so
 * every refusal path is unchanged; this is the accessor that lets a panel say which silence it is looking at.
 */
export function coreVerdictPending(
  model: ModelInfo | null | undefined,
  family: string | null | undefined
): boolean {
  if (!isLoraModel(model)) return false;
  if (family === null || family === undefined || family === "") return false;
  const table = model?.core_verdicts;
  if (table === null || table === undefined || typeof table !== "object") return false;
  const entry = table[family];
  if (entry === null || entry === undefined || typeof entry !== "object") return false;
  // a real verdict wins: `fit` present means the answer arrived, whatever else the row carries
  if (typeof (entry as { fit?: unknown }).fit === "boolean") return false;
  return (entry as { pending?: unknown }).pending === true;
}

/** The same answer as a three-way word, which is what the drawer's rows and notes branch on. */
export function doorFit(
  model: ModelInfo | null | undefined,
  family: string | null | undefined
): DoorFit {
  const verdict = coreVerdict(model, family);
  if (verdict === null) return "unasked";
  return verdict.fit ? "fits" : "refused";
}

/** What the whole stack is, as far as the core has said (Z-216). */
export interface LoraDoorState {
  /**
   * "applies": every member is the core's fit. "refused": at least one member the core refuses. "pending": no
   * member is refused, but at least one is being inspected right now (Z-297). "unasked": no member is refused and
   * none is in flight, but at least one was never asked - so nothing about the stack is established.
   */
  state: "applies" | "refused" | "pending" | "unasked";
  /** The members the core refuses, with its own reason, in stack order. */
  refused: { id: string; reason: string }[];
  /** The members the core was never asked about, in stack order. */
  unasked: string[];
  /** The members the core is inspecting right now, in stack order (Z-297). */
  pending: string[];
}

/**
 * The stack's standing with the core. An empty stack establishes nothing (`unasked`), and a single refused member
 * makes the whole stack `refused`: the core loads a stack as one set, so one adapter it will not bind is a job it
 * will not run.
 */
export function stackDoorState(
  stack: readonly LoraStackEntry[],
  models: readonly ModelInfo[],
  family: string | null | undefined
): LoraDoorState {
  const refused: { id: string; reason: string }[] = [];
  const unasked: string[] = [];
  const pending: string[] = [];
  for (const entry of stack) {
    const model = models.find((candidate) => candidate.model_id === entry.id) ?? null;
    const verdict = coreVerdict(model, family);
    if (verdict === null) {
      // the two silences are not the same sentence: one is in flight, the other is nobody's job (Z-297)
      if (coreVerdictPending(model, family)) pending.push(entry.id);
      else unasked.push(entry.id);
    } else if (!verdict.fit) refused.push({ id: entry.id, reason: verdict.reason });
  }
  // An empty stack establishes nothing: "every member fits" is vacuously true of no members, and printing that as
  // a promise would be the same class of claim this rule exists to remove.
  const state =
    refused.length > 0
      ? "refused"
      : stack.length === 0 || unasked.length > 0
        ? "unasked"
        : pending.length > 0
          ? "pending"
          : "applies";
  return { state, refused, unasked, pending };
}

/** The note the drawer owes for the stack it holds: one of the three states, or nothing at all. */
export type DoorNote = LoraDoorState["state"] | "none";

/**
 * Whether the drawer owes a door note at all (Z-234). `stackDoorState` answers what the core has said about the
 * members; an empty stack has none, so its `unasked` means "nothing was asked", not "the core is silent about
 * these adapters". The drawer printed the second reading - "the core has not said whether these 0 adapters fit"
 * over a stack of zero - because only the promise branch carried a length guard. No members, no note: the two
 * branches must not disagree about when there is anything to say.
 */
export function doorNote(state: LoraDoorState["state"], stackLength: number): DoorNote {
  return stackLength > 0 ? state : "none";
}


/**
 * True when the checkpoint's route cannot carry a LoRA stack at all - the predicate and the core's refusal
 * sentence live in `@/lib/routeLimits`, together with the camera move the same validators refuse (Z-177, Z-178),
 * so the two panels cannot drift apart on "what does the core take". Since Z-179 item 4 the answer also depends
 * on the family: `ltx25_distilled` is the one family whose core route applies the stack, so pass it.
 */
export { routeIsCore, routeRefusesLoras, LORA_REFUSAL } from "@/lib/routeLimits";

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
 * Whether the store-folder table has any opinion about this family. The scope only hides where it does: a family
 * no folder is made for (`sulphur` today: the store has no folder for it) would otherwise show "0 of 88", which
 * reads as "nothing works here" rather than "this build has nothing to say about that family".
 */
export function familyKnown(family: string | null | undefined): boolean {
  if (family === null || family === undefined || family === "") return false;
  return Object.values(LORA_FOLDERS).some((list) => list.includes(family));
}

/**
 * The folder scope and the search, with no door verdict applied - the narrowing the two lists below share, so the
 * offered set and the refused set can never disagree about what the scope and the query let through.
 */
function narrowLoras(models: readonly ModelInfo[], filter: LoraFilter): ModelInfo[] {
  const scope = filter.scope ?? "all";
  const family = filter.family ?? null;
  const known = familyKnown(family);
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

/**
 * The adapters the drawer offers. The scope narrows to the active family (unknown adapters stay: see
 * `LORA_FOLDERS`), the query narrows further, and the result keeps the catalogue's A-Z order so a chip does not
 * move when a filter changes. Matching is case-insensitive and on the id *and* the folder, because "krea" is how
 * a person refers to the four adapters whose ids all start with `krea2_`.
 *
 * Under "This model" the core's refusals are removed too (Z-216). That chip's whole promise is "works with this
 * checkpoint", and the core - the code that will actually load the weights - refuses two of the 39 adapters the
 * folder table calls a fit for `ltx25_distilled`. The filter belongs here rather than in the drawer for a plain
 * reason: this function is what `probe_lora_route_truth` calls to ask what the drawer offers, so a door filter
 * kept in the component would leave the measurement answering a different question from the screen. An adapter
 * the core was never asked about is *not* refused and stays exactly where it was - absence of an answer is not
 * an accusation. "All" applies no door filter: that chip shows the store, and the drawer's add-list still keeps
 * a refused adapter out of a stack.
 */
export function filterLoras(
  models: readonly ModelInfo[],
  filter: LoraFilter = {}
): ModelInfo[] {
  const family = filter.family ?? null;
  const hideRefused = (filter.scope ?? "all") === "family" && familyKnown(family);
  const narrowed = narrowLoras(models, filter);
  return hideRefused ? narrowed.filter((model) => doorFit(model, family) !== "refused") : narrowed;
}

/**
 * The adapters the door filter takes out of a family scope, in catalogue order: what the drawer's note counts and
 * names. Empty outside "This model", because no other scope applies the filter.
 */
export function doorRefusedLoras(
  models: readonly ModelInfo[],
  filter: LoraFilter = {}
): ModelInfo[] {
  const family = filter.family ?? null;
  if ((filter.scope ?? "all") !== "family" || !familyKnown(family)) return [];
  return narrowLoras(models, filter).filter((model) => doorFit(model, family) === "refused");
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
 * The stack as it stands for `family`: entries the folder table calls made for another family are
 * dropped; everything else (made for it, unknown folder, not in the catalogue at all) is kept.
 * The stack is persisted and model-agnostic, so without this a Qwen adapter rides into a Krea run
 * and the core rejects the whole job for a module it never had. Only a known "other" is pruned —
 * an unlisted folder is never hidden (see LORA_FOLDERS).
 */
export function pruneStackForFamily(
  stack: readonly LoraStackEntry[],
  models: readonly ModelInfo[],
  family: string | null | undefined
): LoraStackEntry[] {
  if (!family) return [...stack];
  const byId = new Map(models.map((m) => [m.model_id, m]));
  return stack.filter((entry) => loraFit(byId.get(entry.id) ?? null, family) !== "other");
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
