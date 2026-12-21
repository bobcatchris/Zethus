import { create } from "zustand";
import { createJSONStorage, persist, type StateStorage } from "zustand/middleware";
import {
  boundedFetch,
  CATALOGUE_TIMEOUT_MS,
  SMALL_READ_TIMEOUT_MS,
  timeoutSentence,
} from "@/lib/boundedFetch";
import { parseFamilyDefaults, type FamilyDefaults } from "@/lib/samplingChoice";
import type {
  FeatureState,
  ModelComponents,
  ModelFeature,
  ModelInfo,
  ModelRoute,
  ModelsResponse,
} from "@/types/zethus";

// Decline HMR so store edits reload cleanly instead of leaving the React tree
// subscribed to a stale store instance (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Dynamic model catalogue store.
 *
 * Fetches GET /api/v1/models (every .safetensors/.gguf under ckpts/, aux
 * assets excluded by the gateway) and owns the single source of truth for the
 * active checkpoint. Only checkpoints (`role`) can be active; the raw files
 * among them (encoders, vocoders, ...) are listed only behind `showAll`. Selecting a model here is what updates
 * GenerationParams.model_id app-wide — consumers subscribe to
 * `selectedModelId` instead of holding their own copy.
 *
 * The pick survives a reload (Z-042): `selectedModelId` is persisted under `zethus-model` and rehydrated
 * synchronously at store creation, so the studio reopens on the checkpoint the user last chose instead of the
 * catalogue default. A stored id is only a *candidate*: `fetchModels` keeps it when the catalogue still lists it
 * as a checkpoint and falls back to the default otherwise, so a checkpoint that was deleted or turned into a raw
 * file cannot leave the studio pointing at nothing. Only the id is stored — the catalogue itself is fetched
 * fresh on every load, because the files on disk are the truth.
 */

export type ModelFetchStatus = "idle" | "loading" | "ready" | "error";

/** Raw family key (first ckpts/ path segment) -> marketing family label. */
const FAMILY_LABELS: Record<string, string> = {
  wan_2_2: "Wan 2.2",
  wan_2_1: "Wan 2.1",
  minimax_h3: "MiniMax H3",
  qwen_2_1: "Qwen Image 2.1",
  krea: "Krea 2",
  sulphur: "Sulphur",
  ltx_video: "LTX-Video",
};

/**
 * Display order for known families; unknown families sort after, A-Z.
 *
 * Qwen Image 2.1 leads because this is a picture-and-clip studio, not a clip-only one: its Turbo
 * checkpoint answers a still from resident weights, while the 14B clip models spend minutes on one
 * shot. The first family here is also where a workspace with no stored pick starts (`preferredDefault`).
 */
export const FAMILY_ORDER = [
  "Qwen Image 2.1",
  "Krea 2",
  "Wan 2.2",
  "Wan 2.1",
  "MiniMax H3",
  "LTX-Video 2.5",
  "LTX-Video 2.3",
  "LTX-Video",
  "Sulphur",
];

/** Checkpoint folders holding still-image models, for gateways without the `kind` field. */
const IMAGE_FOLDERS = new Set(["qwen_2_1", "krea"]);

export type ModelKind = "image" | "video";

/** What a checkpoint renders: a still image or a video clip (unknown counts as video). */
export function kindOfModel(model: ModelInfo | null | undefined): ModelKind {
  if (!model) return "video";
  if (model.kind === "image" || model.kind === "video") return model.kind;
  return IMAGE_FOLDERS.has(model.family) ? "image" : "video";
}

/** Inspector capability of a checkpoint; "none" means the control stays hidden. */
export function featureOfModel(
  model: ModelInfo | null | undefined,
  feature: ModelFeature
): FeatureState {
  // Prompt+ rewrites text before any renderer and is offered for every render target; a model row
  // that predates the feature map still gets the control (the engine accepts it for all families).
  if (feature === "prompt_enhancer") return model?.features?.prompt_enhancer ?? "ready";
  return model?.features?.[feature] ?? "none";
}

/**
 * False only for a known render target (image or video model) that has no
 * pipeline yet. Files the engine does not classify (encoders, support
 * assets) carry no kind and are not flagged: they are not render targets.
 */
export function isRunnable(model: ModelInfo | null | undefined): boolean {
  if (!model) return true;
  return !(model.kind != null && model.runnable === false);
}

/**
 * True for a checkpoint the engine renders with; false for a raw file in the
 * weight store (text encoder, vocoder, segmenter, adapter, the second expert of
 * a pair, a model with no pipeline yet). Only checkpoints can be picked. A
 * gateway that sends no `role` lists nothing but checkpoints.
 */
export function isCheckpoint(model: ModelInfo | null | undefined): boolean {
  // A LoRA (Z-031) is a catalogue file the drawer stacks, not a checkpoint the studio renders with: listing one
  // as pickable would offer a run that cannot render.
  return model?.role !== "raw" && model?.role !== "lora";
}

/** A checkpoint a masked repaint can run on: one the engine renders with and whose inpaint path is wired. */
export function canInpaint(model: ModelInfo | null | undefined): boolean {
  return !!model && isCheckpoint(model) && isRunnable(model) && featureOfModel(model, "inpaint") === "ready";
}

// -----------------------------------------------------------------------------------------------------------
// Route and component readiness (Z-121)
//
// The gateway publishes, per checkpoint, where its jobs run (`route`) and what its pipeline is made of
// (`components`, Z-113). Both are optional: a gateway that publishes neither must not make the row claim
// anything, so every reader here returns null rather than a default, and the row shows no badge at all.
// -----------------------------------------------------------------------------------------------------------

/** The badge a checkpoint row carries. All three are six characters, so the badge is a fixed width. */
export type RouteBadge = "NATIVE" | "HYBRID" | "WORKER";

/**
 * The row's fixed-width furniture at the narrowest supported window (360 px), in px: the pick circle (14), the
 * four gaps (4 x 8), the row's own padding (2 x 8), the size column (48) and the tier badge's worst case (46).
 * The route badge is added on top. 168 + 44 + 120 = 332, so at 360 px the id still has 148 px and truncates
 * rather than pushing the badges off the row.
 */
export const MODEL_ROW_FIXED_PX = 168;

/** The route badge's width: six characters of 9 px mono plus 2 px of padding a side. */
export const ROUTE_BADGE_PX = 44;

/** The least room the checkpoint id keeps before it starts truncating. */
export const MIN_NAME_PX = 120;

const ROUTE_MODES: ReadonlyArray<ModelRoute["mode"]> = ["native", "hybrid", "legacy"];

/**
 * The checkpoint's route, or null when the gateway published none (or published a word this Studio does not
 * know - an unknown mode is not drawn as if it were one of the three).
 */
export function routeOfModel(model: ModelInfo | null | undefined): ModelRoute | null {
  const route = model?.route;
  if (typeof route !== "object" || route === null) return null;
  if (!ROUTE_MODES.includes(route.mode)) return null;
  return route;
}

/** The badge for a checkpoint's route: NATIVE, HYBRID, WORKER; null when there is no route to show.
 *  `WORKER` is the key for a `legacy` decision, which the gateway defines as not runnable (nothing renders it): the word drawn on the
 *  row comes from `ROUTE_BADGE_WORD`, not from the key. */
export function routeBadgeOf(model: ModelInfo | null | undefined): RouteBadge | null {
  const route = routeOfModel(model);
  if (route === null) return null;
  if (route.mode === "native") return "NATIVE";
  if (route.mode === "hybrid") return "HYBRID";
  return "WORKER";
}

/** What a checkpoint's pipeline declares and what is really on disk (Z-113), as far as the gateway said. */
export interface ComponentReadiness {
  /** Components the family's manifest declares; null when the gateway did not say. */
  declared: number | null;
  /** Components found on disk (or, failing that, real local files); null when the gateway did not say. */
  present: number | null;
  /** Components the catalogue could not find, by name. */
  missing: string[];
  /** "verified" when the manifest's digests match the files, otherwise the gateway's own word; null if silent. */
  manifest: string | null;
  /** Component name -> where it runs, when the gateway publishes the split (Z-113). */
  routes: Record<string, string> | null;
}

const countOf = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) && value >= 0 ? Math.round(value) : null;

/**
 * The component readiness a checkpoint publishes, or null when it publishes none. Every field is read
 * defensively: a partial object from a newer gateway must not make the row print "undefined of undefined".
 */
export function componentReadinessOf(model: ModelInfo | null | undefined): ComponentReadiness | null {
  const components: ModelComponents | undefined = model?.components;
  if (typeof components !== "object" || components === null) return null;
  const declared = countOf(components.declared);
  const present = countOf(components.present) ?? countOf(components.local);
  const missing = Array.isArray(components.missing)
    ? components.missing.filter((name): name is string => typeof name === "string" && name.trim() !== "")
    : [];
  const manifest =
    typeof components.manifest === "string" && components.manifest.trim() !== ""
      ? components.manifest.trim()
      : null;
  const routes =
    typeof components.routes === "object" && components.routes !== null
      ? Object.fromEntries(
          Object.entries(components.routes).filter(
            (entry): entry is [string, string] => typeof entry[1] === "string"
          )
        )
      : null;
  if (declared === null && present === null && missing.length === 0 && manifest === null && routes === null) {
    return null;
  }
  return { declared, present, missing, manifest, routes };
}

/** One line about the pipeline's parts, for the row's tooltip. Empty when the gateway said nothing. */
export function componentSummaryOf(model: ModelInfo | null | undefined): string {
  const readiness = componentReadinessOf(model);
  if (readiness === null) return "";
  const parts: string[] = [];
  if (readiness.declared !== null && readiness.present !== null) {
    parts.push(`${readiness.present} of ${readiness.declared} components on disk`);
  } else if (readiness.declared !== null) {
    parts.push(`${readiness.declared} components declared`);
  } else if (readiness.present !== null) {
    parts.push(`${readiness.present} components on disk`);
  }
  if (readiness.missing.length > 0) {
    parts.push(`missing: ${readiness.missing.join(", ")}`);
  }
  if (readiness.manifest !== null) parts.push(`manifest ${readiness.manifest}`);
  return parts.join(" · ");
}

const ROUTE_HEADLINE: Record<RouteBadge, string> = {
  NATIVE: "Native: the core renders this checkpoint",
  HYBRID: "Hybrid: the core takes every stage (the label is historical; a stage the core lacks ends the job by name)",
  WORKER: "No route: nothing renders this checkpoint (no core route takes it, and the Python worker is gone)",
};

/** The word each route badge draws. At most six characters, the width `ROUTE_BADGE_PX` is sized for. */
export const ROUTE_BADGE_WORD: Record<RouteBadge, string> = {
  NATIVE: "NATIVE",
  HYBRID: "HYBRID",
  WORKER: "NONE",
};

/**
 * The row's tooltip: the route in one line, the gateway's reason for it, the qualification it was granted
 * under, whether an override forced it, and the pipeline's parts. Empty when the gateway published no route.
 */
export function routeTooltipOf(model: ModelInfo | null | undefined): string {
  const badge = routeBadgeOf(model);
  const route = routeOfModel(model);
  if (badge === null || route === null) return "";
  const lines = [ROUTE_HEADLINE[badge]];
  if (route.reason.trim() !== "") lines.push(route.reason);
  if (typeof route.qualification === "string" && route.qualification.trim() !== "") {
    lines.push(`Qualification: ${route.qualification}`);
  }
  if (route.forced === true) {
    lines.push("Forced by an environment override, not the route manifest.");
  }
  const components = componentSummaryOf(model);
  if (components !== "") lines.push(components);
  return lines.join("\n");
}

/** Which checkpoint a repaint runs on, or why there is none. */
export interface InpaintChoice {
  /** The first candidate that can repaint; null when none of them can. */
  model: ModelInfo | null;
  /** In plain words, why `model` is null (null while one is picked). */
  blocker: string | null;
  /** Another installed checkpoint that can repaint, offered when the candidates cannot. */
  alternative: ModelInfo | null;
}

/**
 * The checkpoint a repaint runs on: the first of `candidates` (model ids, best first) that can repaint.
 * Without one it says why, naming the first candidate the catalogue knows, and offers any installed
 * checkpoint that can. The gateway refuses the same requests (422 / 501); this keeps the editor from sending one.
 */
export function chooseInpaintModel(
  models: readonly ModelInfo[],
  candidates: ReadonlyArray<string | null | undefined>
): InpaintChoice {
  if (models.length === 0) {
    return { model: null, alternative: null, blocker: "The model list has not loaded yet." };
  }
  for (const id of candidates) {
    const hit = models.find((m) => m.model_id === id);
    if (hit && canInpaint(hit)) return { model: hit, blocker: null, alternative: null };
  }
  const alternative = models.find(canInpaint) ?? null;
  const subject = candidates.map((id) => models.find((m) => m.model_id === id)).find((m) => m !== undefined);
  const cannot = !subject
    ? "No model is selected"
    : featureOfModel(subject, "inpaint") === "pending"
      ? `${subject.model_id} cannot repaint yet`
      : `${subject.model_id} cannot repaint a picture`;
  return {
    model: null,
    alternative,
    blocker: alternative ? `${cannot}.` : `${cannot}, and no installed model can.`,
  };
}

/** Does a filter text match one catalogue entry (id, file, folder, tier or path)? */
function matchesQuery(model: ModelInfo, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  return [model.model_id, model.file, model.family, model.quant, model.relative_path]
    .join(" ")
    .toLowerCase()
    .includes(q);
}

/** What the model list shows for a filter text and the "Show all" switch. */
export interface ModelListView {
  /** Entries the list shows: checkpoints, plus raw files when "Show all" is on. */
  shown: ModelInfo[];
  /** Raw files in the whole catalogue, whatever the filter says. */
  rawTotal: number;
  /** Raw files the filter text matches that "Show all" would add (0 once it is on). */
  rawHidden: number;
}

/**
 * The checkpoints a filter text leaves, and with `showAll` the raw files too.
 * The default list is the runnable checkpoints only: no encoders, vocoders or
 * segmenters next to the models you can actually render with.
 */
export function listModels(
  models: ModelInfo[],
  query: string,
  showAll: boolean
): ModelListView {
  const matching = models.filter((m) => matchesQuery(m, query));
  const shown = showAll ? matching : matching.filter(isCheckpoint);
  return {
    shown,
    rawTotal: models.filter((m) => !isCheckpoint(m)).length,
    rawHidden: showAll ? 0 : matching.length - shown.length,
  };
}

/**
 * Checkpoints the studio opens on, best first: a still model that answers in seconds from resident
 * weights. A workspace that has no pick of its own (first load, cleared storage) lands here rather than
 * on whatever the catalogue happens to list first, which used to be the 14B clip model.
 */
export const PREFERRED_DEFAULT_IDS = ["qwen-image-2.1-turbo-int8-convrot"] as const;

/**
 * Default checkpoint when the user has not picked one: the first of `PREFERRED_DEFAULT_IDS` the
 * catalogue actually carries, else the first model of the first known generative family. Raw files are
 * never a default, and neither are checkpoints without a runnable pipeline unless nothing else exists.
 */
function preferredDefault(models: ModelInfo[]): string | null {
  const checkpoints = models.filter(isCheckpoint);
  const runnable = checkpoints.filter(isRunnable);
  const pool = runnable.length > 0 ? runnable : checkpoints;
  for (const id of PREFERRED_DEFAULT_IDS) {
    const hit = pool.find((m) => m.model_id.toLowerCase() === id.toLowerCase());
    if (hit) return hit.model_id;
  }
  const generative = groupModels(pool).find((g) => FAMILY_ORDER.includes(g.label));
  return generative?.models[0]?.model_id ?? pool[0]?.model_id ?? null;
}

/** LTX ships one folder per version ("ltx_2_5") — fold it into the label. */
function ltxVersionOf(model: ModelInfo): string | null {
  const segment = model.relative_path.split("/").find((s) => /^ltx[_-]?2[_-]?\d/i.test(s));
  if (!segment) return null;
  const match = segment.match(/2[_-]?(\d)/i);
  if (!match) return null;
  const minor = match[1];
  return `2.${minor}`;
}

/** Human family label ("wan_2_2/ltx_video/ltx_2_5/..." -> "Wan 2.2" / "LTX-Video 2.5"). */
export function familyLabelOf(model: ModelInfo): string {
  const base = FAMILY_LABELS[model.family];
  if (base === undefined) {
    return model.family
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (c) => c.toUpperCase());
  }
  if (base === "LTX-Video") {
    const version = ltxVersionOf(model);
    if (version) return `LTX-Video ${version}`;
  }
  return base;
}

/** Quantization tag for chips: the precision the file really runs in (Z-035), else the raw tag. */
export function quantLabelOf(model: ModelInfo): string {
  const q = model.quant.toLowerCase();
  if (q === "bf16") return "BF16";
  if (q.startsWith("fp8")) return "FP8";
  if (q.startsWith("int8")) return "INT8";
  if (q.startsWith("w4a8")) return "W4A8";
  if (q.startsWith("nvfp4")) return "NVFP4-HQ";
  return model.quant;
}

export interface ModelGroup {
  label: string;
  models: ModelInfo[];
}

/**
 * Group a model list by display family, known families first. Inside a family
 * the checkpoints come first, then the raw files, each A-Z.
 */
export function groupModels(models: ModelInfo[]): ModelGroup[] {
  const groups = new Map<string, ModelInfo[]>();
  for (const model of models) {
    const label = familyLabelOf(model);
    const bucket = groups.get(label);
    if (bucket) bucket.push(model);
    else groups.set(label, [model]);
  }
  return [...groups.entries()]
    .map(([label, list]) => ({
      label,
      models: [...list].sort(
        (a, b) =>
          Number(!isCheckpoint(a)) - Number(!isCheckpoint(b)) ||
          a.model_id.localeCompare(b.model_id)
      ),
    }))
    .sort((a, b) => {
      const ia = FAMILY_ORDER.indexOf(a.label);
      const ib = FAMILY_ORDER.indexOf(b.label);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.label.localeCompare(b.label);
    });
}

interface ModelState {
  models: ModelInfo[];
  status: ModelFetchStatus;
  error: string | null;
  /** Absolute ckpts path from the gateway, shown in the empty state. */
  ckptsDir: string | null;
  selectedModelId: string | null;
  /** List the raw files of the weight store too (the advanced "Show all" switch). */
  showAll: boolean;
  setShowAll: (on: boolean) => void;
  /**
   * The recipe each family's own run applies, from `GET /api/v1/families` (`family_catalog` publishes a
   * `defaults` block beside `steps`: cfg, solver, shift, attention). Read-only display data for the Studio's
   * "auto" sampling controls (Z-184): an empty map means the catalogue has not answered, and the controls say
   * "auto" without a number rather than inventing one.
   */
  familyDefaults: Record<string, FamilyDefaults>;
  fetchFamilyDefaults: () => Promise<void>;
  fetchModels: () => Promise<void>;
  selectModel: (modelId: string) => void;
  /**
   * Make sure a video checkpoint is selected (Animate to Video needs one):
   * keeps the current pick when it already is a video model, otherwise
   * switches to the preferred runnable one. Returns the id now selected.
   */
  selectVideoModel: () => string | null;
}

/**
 * Storage for a context that has none: this module is also loaded in Node by the model-list probe, where
 * `localStorage` does not exist. Without a stand-in the persist middleware warns on every write; with one the
 * probe sees the same behaviour as a browser that has never stored a pick.
 */
const noStorage: StateStorage = {
  getItem: () => null,
  setItem: () => undefined,
  removeItem: () => undefined,
};

/**
 * Which catalogue read is the current one. A rescan started while an earlier read is still open supersedes
 * it: the earlier answer must not overwrite the list the later one already set, whichever settles first.
 */
let catalogueSeq = 0;

export const useModelStore = create<ModelState>()(
  persist(
    (set, get) => ({
      models: [],
      status: "idle",
      error: null,
      ckptsDir: null,
      selectedModelId: null,
      showAll: false,

      setShowAll: (on) => set({ showAll: on }),

      familyDefaults: {},

      // Display-only: a gateway that does not answer leaves the map empty and the controls say "auto". It never
      // throws, because a Studio that cannot list families can still render (and the run is still correct - the
      // engine applies the same recipe whether or not the UI knows the number).
      fetchFamilyDefaults: async () => {
        // Bounded (Z-300): the caller does not wait on this one, but an unbounded read leaves a request open on a
        // dead socket for the life of the tab, and the controls then sit on "auto" with nothing ever settling.
        try {
          const read = await boundedFetch("/api/v1/families", {}, SMALL_READ_TIMEOUT_MS);
          if (read.kind !== "ok" || !read.res.ok) return;
          const data = (await read.res.json()) as { families?: unknown };
          const rows = Array.isArray(data.families) ? data.families : [];
          const map: Record<string, FamilyDefaults> = {};
          for (const row of rows) {
            const entry = row as { family?: unknown };
            if (typeof entry.family !== "string") continue;
            const parsed = parseFamilyDefaults(row);
            if (parsed) map[entry.family] = parsed;
          }
          set({ familyDefaults: map });
        } catch {
          // unreachable gateway: the readouts stay on "auto"
        }
      },

      fetchModels: async () => {
        // A read that never settles used to leave this at "loading" for good: the panel spins, its own rescan
        // is disabled while loading, and the RETRY button lives in the error branch a hang never reaches. So a
        // hung gateway is reported as the failure it is, with the wait named (Z-292 criterion 6).
        const seq = ++catalogueSeq;
        set({ status: "loading", error: null });
        const read = await boundedFetch("/api/v1/models", {}, CATALOGUE_TIMEOUT_MS);
        if (seq !== catalogueSeq) return; // a later rescan owns the panel now
        if (read.kind !== "ok") {
          set({
            status: "error",
            error:
              read.kind === "timeout"
                ? timeoutSentence("The catalogue", read.afterMs)
                : `Gateway unreachable — ${read.reason}`,
          });
          return;
        }
        const res = read.res;
        try {
          if (!res.ok) throw new Error(`the gateway answered ${res.status}`);
          const data = (await res.json()) as ModelsResponse;
          const models = Array.isArray(data.models) ? data.models : [];
          // The current pick is the persisted one on a cold load. It survives the scan only while the
          // catalogue still lists it as a checkpoint — the same gate `selectModel` applies, so a rescan can
          // never drop a pick the user was allowed to make, and a stale id costs nothing.
          const current = get().selectedModelId;
          const selectedModelId =
            current && models.some((m) => m.model_id === current && isCheckpoint(m))
              ? current
              : preferredDefault(models);
          if (seq !== catalogueSeq) return;
          set({
            models,
            status: "ready",
            error: null,
            ckptsDir: typeof data.ckpts_dir === "string" ? data.ckpts_dir : null,
            selectedModelId,
          });
        } catch (err) {
          if (seq !== catalogueSeq) return;
          set({
            status: "error",
            error: err instanceof Error ? err.message : "failed to reach the gateway",
          });
        }
      },

      selectModel: (modelId) => {
        // a raw file (encoder, vocoder, ...) cannot render, so it is never the active model
        if (get().models.some((m) => m.model_id === modelId && isCheckpoint(m))) {
          set({ selectedModelId: modelId });
        }
      },

      selectVideoModel: () => {
        const { models, selectedModelId } = get();
        const current = models.find((m) => m.model_id === selectedModelId);
        if (current && kindOfModel(current) === "video") return selectedModelId;
        const id = preferredDefault(models.filter((m) => kindOfModel(m) === "video"));
        if (id !== null) set({ selectedModelId: id });
        return id ?? selectedModelId;
      },
    }),
    {
      name: "zethus-model",
      version: 1,
      storage: createJSONStorage(() =>
        typeof window === "undefined" ? noStorage : window.localStorage
      ),
      // the pick, and nothing else: the catalogue is fetched fresh every load
      partialize: (state) => ({ selectedModelId: state.selectedModelId }),
    }
  )
);
