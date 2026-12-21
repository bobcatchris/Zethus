/**
 * What actually ran one shot, and where each part of it ran (Z-119).
 *
 * The gateway announces its routing decision before a job starts (`route_selected`, whose payload is
 * `{ mode, reason, forced, family?, cell?, qualification? }` from `backend/app/engine/ipc/routing.py`) and the
 * core reports what it did when the job ends (`job_completed` carrying `execution_mode`, `component_routes` and
 * `kernel_ids`). Until now the Studio drew none of it: a shot's receipt said what the picture was, never which
 * engine made it, so a hybrid run - the text encoder on the Python compatibility path, everything downstream
 * native - was indistinguishable from a fully native one.
 *
 * This module is the reading and the wording alone (no store, no React), so the rules can be probed without a
 * browser. Two rules it keeps:
 *
 *   - it never invents a mode. A gateway that names no `execution_mode` and no route leaves the shot without
 *     provenance, and the stage shows no pill rather than a guess;
 *   - a component's route is reported in the gateway's own word. `python_compatibility` is the plan's term for
 *     "this component still runs on the Python worker while the rest is native", and it is shown as such.
 */
import {
  readAttentionNote,
  readAttentionResolved,
  readShotTiming,
  type AttentionNote,
  type ShotTiming,
} from "@/lib/shotTiming";

/** How a job ran: on the native core, split between the two engines, or entirely on the Python worker. */
export type ExecutionMode = "native" | "hybrid" | "legacy";

/**
 * One shot's execution provenance, kept on the `StudioItem` (the fields are spread onto it, so this interface
 * is also the shape the stage reads).
 */
export interface ShotProvenance {
  executionMode?: ExecutionMode;
  /** The gateway's own words for why this route was chosen (`route_selected`'s `reason`). */
  routeReason?: string;
  /** Component name -> where it ran ("native", "python_compatibility", ...), as the core reported it. */
  componentRoutes?: Record<string, string>;
  /** Kernel identifiers the core used, when it reported any. */
  kernelIds?: string[];
  /** What the run cost, per phase and per step (Z-134), when the job reported it. */
  timing?: ShotTiming;
  /**
   * The attention backend the family really used (`attention_resolved`, Z-132, or the core's `attention.ran`).
   * A fact about the run rather than the panel's setting; absent on a gateway that predates the field.
   */
  attentionResolved?: string;
  /**
   * Why `auto` chose what it chose (Z-126, then the 2026-10-29 ruling): on a family that has a dense mode the
   * native core declines the sparse path at every length until a visual-quality gate approves it and runs dense
   * Flash instead, and says so; on a family whose manifest declares no dense mode (`h3_fasth3_omni`, a0aa46a) it
   * runs the family's sparse path and the reason says that instead. Kept so a receipt can explain a badge that
   * disagrees with the panel.
   */
  attentionNote?: AttentionNote;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null;
}

/**
 * The wire's mode word -> the Studio's. "legacy" is the plan's name for the supervised Python worker, so the
 * worker's own spellings land there; anything else is left out rather than guessed at.
 */
export function normalizeExecutionMode(value: unknown): ExecutionMode | null {
  if (typeof value !== "string") return null;
  const word = value.trim().toLowerCase();
  if (word === "native") return "native";
  if (word === "hybrid") return "hybrid";
  if (word === "legacy" || word === "python" || word === "python_worker" || word === "worker") return "legacy";
  return null;
}

function stringRecord(value: unknown): Record<string, string> | null {
  const record = asRecord(value);
  if (record === null) return null;
  const out: Record<string, string> = {};
  for (const [key, raw] of Object.entries(record)) {
    if (typeof raw === "string" && raw.trim() !== "") out[key] = raw;
  }
  return Object.keys(out).length > 0 ? out : null;
}

function stringList(value: unknown): string[] | null {
  if (!Array.isArray(value)) return null;
  const out = value.filter((item): item is string => typeof item === "string" && item.trim() !== "");
  return out.length > 0 ? out : null;
}

/**
 * Read the provenance out of one wire object: a `route_selected` payload (`{ route: {...} }`), a terminal job
 * event (`{ execution_mode, component_routes, kernel_ids }`, sometimes nested under `result`), or a job record
 * from `GET /api/v1/jobs/<id>`. Null when the object carries none of it.
 */
export function readProvenance(source: unknown): ShotProvenance | null {
  const wire = asRecord(source);
  if (wire === null) return null;
  const result = asRecord(wire.result);
  const route = asRecord(wire.route);

  const executionMode =
    normalizeExecutionMode(wire.execution_mode) ??
    normalizeExecutionMode(result?.execution_mode) ??
    normalizeExecutionMode(route?.mode);

  const reasonRaw = route?.reason ?? wire.route_reason ?? result?.route_reason;
  const routeReason = typeof reasonRaw === "string" && reasonRaw.trim() !== "" ? reasonRaw.trim() : undefined;

  const componentRoutes =
    stringRecord(wire.component_routes) ??
    stringRecord(result?.component_routes) ??
    stringRecord(route?.component_routes) ??
    undefined;

  const kernelIds = stringList(wire.kernel_ids) ?? stringList(result?.kernel_ids) ?? undefined;

  // the run's cost and the backend it resolved to (Z-134). Both are read from the terminal event's own report
  // and from a job record alike, and both are left out rather than defaulted when the job said nothing.
  const timing = readShotTiming(wire) ?? undefined;
  const attentionResolved = readAttentionResolved(wire) ?? undefined;
  const attentionNote = readAttentionNote(wire) ?? undefined;

  if (
    executionMode === null &&
    routeReason === undefined &&
    componentRoutes === undefined &&
    kernelIds === undefined &&
    timing === undefined &&
    attentionResolved === undefined &&
    attentionNote === undefined
  ) {
    return null;
  }
  return {
    ...(executionMode !== null ? { executionMode } : {}),
    ...(routeReason !== undefined ? { routeReason } : {}),
    ...(componentRoutes !== undefined ? { componentRoutes } : {}),
    ...(kernelIds !== undefined ? { kernelIds } : {}),
    ...(timing !== undefined ? { timing } : {}),
    ...(attentionResolved !== undefined ? { attentionResolved } : {}),
    ...(attentionNote !== undefined ? { attentionNote } : {}),
  };
}

/**
 * What the shot keeps: the later report wins field by field. A `job_completed` that names the mode but no
 * components must not erase the components the route announcement already described, and vice versa.
 */
export function mergeProvenance(
  base: ShotProvenance | null | undefined,
  next: ShotProvenance | null | undefined
): ShotProvenance | null {
  if (!base && !next) return null;
  const merged: ShotProvenance = { ...(base ?? {}) };
  if (next?.executionMode !== undefined) merged.executionMode = next.executionMode;
  if (next?.routeReason !== undefined) merged.routeReason = next.routeReason;
  if (next?.componentRoutes !== undefined) merged.componentRoutes = next.componentRoutes;
  if (next?.kernelIds !== undefined) merged.kernelIds = next.kernelIds;
  if (next?.timing !== undefined) merged.timing = next.timing;
  if (next?.attentionResolved !== undefined) merged.attentionResolved = next.attentionResolved;
  if (next?.attentionNote !== undefined) merged.attentionNote = next.attentionNote;
  return merged;
}

/**
 * The provenance a `StudioItem` already carries (its own camelCase fields), or null when the gateway never said
 * how it ran. The item is the store's shape, not the wire's, so this reads the fields rather than the event.
 */
export function provenanceOf(item: ShotProvenance | null | undefined): ShotProvenance | null {
  if (!item) return null;
  const out: ShotProvenance = {};
  if (item.executionMode !== undefined) out.executionMode = item.executionMode;
  if (item.routeReason !== undefined) out.routeReason = item.routeReason;
  if (item.componentRoutes !== undefined) out.componentRoutes = item.componentRoutes;
  if (item.kernelIds !== undefined) out.kernelIds = item.kernelIds;
  if (item.timing !== undefined) out.timing = item.timing;
  if (item.attentionResolved !== undefined) out.attentionResolved = item.attentionResolved;
  if (item.attentionNote !== undefined) out.attentionNote = item.attentionNote;
  return Object.keys(out).length > 0 ? out : null;
}

/** The stage pill's word; null when there is nothing to claim. */
export function provenanceLabel(provenance: ShotProvenance | null | undefined): string | null {
  switch (provenance?.executionMode) {
    case "native":
      return "Native";
    case "hybrid":
      return "Hybrid";
    case "legacy":
      return "Worker";
    default:
      return null;
  }
}

/** How a component's route reads on screen. The plan's own term for the compatibility path is kept. */
export function routePlaceLabel(route: string | undefined): string {
  const word = (route ?? "").trim().toLowerCase();
  if (word === "native") return "Native";
  if (word === "python_compatibility" || word === "python") return "Python compatibility";
  if (word === "hybrid") return "Hybrid";
  return route && route.trim() !== "" ? route : "Not reported";
}

export interface ReceiptRow {
  component: string;
  /** The gateway's raw route word ("native", "python_compatibility", ...). */
  route: string;
  /** The same word for reading. */
  where: string;
  /** True for the components that still run on the Python compatibility path. */
  compatibility: boolean;
}

/** Components that ran natively. */
export function nativeComponentCount(provenance: ShotProvenance | null | undefined): number {
  const routes = provenance?.componentRoutes;
  if (!routes) return 0;
  return Object.values(routes).filter((route) => route.trim().toLowerCase() === "native").length;
}

/** Components that ran on the Python compatibility path. */
export function compatibilityComponentCount(provenance: ShotProvenance | null | undefined): number {
  const routes = provenance?.componentRoutes;
  if (!routes) return 0;
  return Object.values(routes).filter((route) => {
    const word = route.trim().toLowerCase();
    return word === "python_compatibility" || word === "python";
  }).length;
}

/**
 * The receipt's rows: native components first, then the compatibility path, then anything the core named with a
 * word of its own; alphabetical inside each group so a receipt is stable between runs.
 */
export function receiptRows(provenance: ShotProvenance | null | undefined): ReceiptRow[] {
  const routes = provenance?.componentRoutes;
  if (!routes) return [];
  const rank = (route: string): number => {
    const word = route.trim().toLowerCase();
    if (word === "native") return 0;
    if (word === "python_compatibility" || word === "python") return 1;
    return 2;
  };
  return Object.entries(routes)
    .map(([component, route]) => ({
      component,
      route,
      where: routePlaceLabel(route),
      compatibility: rank(route) === 1,
    }))
    .sort((a, b) => rank(a.route) - rank(b.route) || a.component.localeCompare(b.component));
}

/**
 * One line for the pill's tooltip: the mode, then how the components split. Without component routes it says
 * only what the gateway did report, so the line never claims a split nobody measured.
 */
export function provenanceDetail(provenance: ShotProvenance | null | undefined): string {
  const label = provenanceLabel(provenance);
  if (label === null) return "The gateway did not report how this shot ran.";
  const parts: string[] = [];
  const native = nativeComponentCount(provenance);
  const compat = compatibilityComponentCount(provenance);
  if (provenance?.executionMode === "native") parts.push("Every component ran on the native core.");
  else if (provenance?.executionMode === "legacy") parts.push("The Python worker rendered this shot.");
  else if (native > 0 && compat === 0) {
    // A receipt under the hybrid word whose every recorded component is the core's is an all-core shot: the video lanes
    // still label them hybrid. Only a receipt that names a component on the compatibility path says the two engines
    // shared it (an older shot), and a receipt with no component routes keeps the word's own claim.
    parts.push("Every recorded component ran on the native core (the hybrid word is the route's historical label).");
  } else parts.push("The native core and the Python worker shared this shot.");
  if (native + compat > 0) {
    parts.push(
      `${native} component${native === 1 ? "" : "s"} native, ${compat} on the Python compatibility path.`
    );
  }
  if (provenance?.kernelIds && provenance.kernelIds.length > 0) {
    parts.push(`${provenance.kernelIds.length} kernel id${provenance.kernelIds.length === 1 ? "" : "s"}.`);
  }
  if (provenance?.routeReason) parts.push(`Route: ${provenance.routeReason}`);
  return parts.join(" ");
}
