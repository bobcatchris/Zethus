// Which process is actually running the models behind the gateway (Z-055, extended by Z-119).
//
// `docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md` replaces the Python inference worker with a C++20 `zethus-core`
// process behind the same FastAPI gateway, one capability cell at a time, and every job receipt is supposed to
// name the execution mode. `/api/v1/system/health` now publishes enough to say which engines are there:
//
//   engine_kind    "python_worker" (the gateway's default) | "native_core" | "hybrid"
//   native_core    { connected, protocol, control_endpoint, ... } - the core's own connection state (Z-102)
//   native_routes  { routes, core_connected, core_families, ... } - the dispatch wiring as the gateway sees it
//
// This module decides the pill's word in one place, from what the gateway actually publishes:
//
//   1. a declared engine, when the gateway names one - `engine_kind`, `execution_mode`, `engine` or `runtime`
//      (at the top level or under `worker`), holding "hybrid", "native" / "zethus-core" or "python" / "legacy";
//   2. a native core the gateway reports **connected** (`native_core.connected`, else `native_routes.core_connected`):
//      alongside a gateway that declares the Python worker that is the hybrid case - the gateway's default word
//      (`python_worker`) beside a core means the core is there under the hybrid word - and alongside a gateway that
//      declares nothing it is the honest reading of a connection the gateway published;
//   3. otherwise an inference from the worker process's own fields (`worker_pid`, `torch`);
//   4. otherwise "unknown", which is what an unreachable or older gateway deserves rather than a guess.
//
// One engine renders since the Python engine left (2026-12-20): the core. The wire words did not change
// (`python_worker` is still the gateway's default, and `hybrid` still labels rows and video receipts), so the
// kinds below keep their names; only what the pill says of them changed. `python` is "no core is connected",
// and the pill reads "No Core": the worker process that reports a pid and a torch build tokenises, stages and
// reads the card, it renders nothing.
//
// Two honesty rules this file keeps. A declared native engine is **not** honoured when the gateway also reports
// the core disconnected: the pill falls back to what the worker's own fields say, because "Native Core" over a
// core nobody can reach is exactly the false claim the pill exists to prevent. And a connection is not a claim
// that *this* job ran natively - which stages a shot ran where only the shot's own receipt
// (`lib/engineProvenance.ts`) can say.

export type EngineKind = "python" | "native" | "hybrid" | "unknown";

export interface EngineResolution {
  kind: EngineKind;
  /** True when the gateway named the engine; false when the kind was inferred from other fields. */
  declared: boolean;
  /** The health field the answer came from ("engine_kind", "native_routes.core_connected", ...), for the tooltip. */
  field: string | null;
  /** True/false when the gateway reports a native core's connection; absent when it says nothing about one. */
  coreConnected?: boolean;
  /** How many families the route manifest qualifies for the core (`native_routes.core_families`). */
  nativeFamilies?: number;
  /**
   * True when the two connection fields disagree. `native_core.connected` is a constant `false` in today's
   * gateway (`native_execution_report` never wires it - found by ZCode-2 in Z-100), while
   * `native_routes.core_connected` is a real TTL-cached probe, so the pill follows the route summary and the
   * tooltip says the two disagree rather than silently preferring one.
   */
  coreConflict?: boolean;
}

export interface EngineIdentity extends EngineResolution {
  /** What the pill reads. */
  label: string;
  /** One line of where that came from, for the title/aria. */
  detail: string;
}

/** Health keys a gateway may use to name its execution engine, most specific first. */
const DECLARED_KEYS = ["engine_kind", "execution_mode", "engine", "runtime"] as const;

const HYBRID_TOKENS = /hybrid/i;
const NATIVE_TOKENS = /native|zethus[\s_-]?core|c\+\+/i;
const PYTHON_TOKENS = /python|torch|legacy|compat/i;

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null;
}

/** The engine a published word names, or null for a word that names none of them. */
function kindOfWord(value: string): EngineKind | null {
  if (HYBRID_TOKENS.test(value)) return "hybrid";
  if (NATIVE_TOKENS.test(value)) return "native";
  if (PYTHON_TOKENS.test(value)) return "python";
  return null;
}

/** The first declared engine word the gateway published, with the field it came from. */
function declaredKind(health: Record<string, unknown>): { kind: EngineKind; field: string } | null {
  const scopes: Array<[string, Record<string, unknown>]> = [["", health]];
  const worker = asRecord(health.worker);
  if (worker !== null) scopes.push(["worker.", worker]);
  for (const [prefix, scope] of scopes) {
    for (const key of DECLARED_KEYS) {
      const value = scope[key];
      if (typeof value !== "string" || value.trim() === "") continue;
      const kind = kindOfWord(value);
      if (kind !== null) return { kind, field: `${prefix}${key}` };
    }
  }
  return null;
}

/** What the health says about a native core: connected or not, what it calls itself, and how many families it has. */
interface CoreState {
  connected: boolean | null;
  kind: EngineKind | null;
  field: string | null;
  families: number | null;
  /** The two connection fields disagree (Z-100: `native_core.connected` is not wired in today's gateway). */
  conflict: boolean;
}

function readCore(health: Record<string, unknown>): CoreState {
  const core = asRecord(health.native_core);
  const routes = asRecord(health.native_routes);
  const familiesRaw = routes?.core_families;
  const families = Array.isArray(familiesRaw)
    ? familiesRaw.filter((entry) => typeof entry === "string").length
    : null;

  const fromCore = core !== null && typeof core.connected === "boolean" ? core.connected : null;
  const fromRoutes = routes !== null && typeof routes.core_connected === "boolean" ? routes.core_connected : null;

  // The route summary is the measured one: `native_routes.core_connected` comes from the TTL-cached probe the
  // dispatcher itself uses, while `native_core.connected` is a constant `false` in the gateway as it stands
  // (ZCode-2, Z-100 - both states were observed on the live probe). So when the two are both published, the
  // probe wins and a disagreement is reported rather than hidden.
  let connected: boolean | null = null;
  let field: string | null = null;
  if (fromRoutes !== null) {
    connected = fromRoutes;
    field = "native_routes.core_connected";
  } else if (fromCore !== null) {
    connected = fromCore;
    field = "native_core.connected";
  }
  const conflict = fromCore !== null && fromRoutes !== null && fromCore !== fromRoutes;

  let kind: EngineKind | null = null;
  // the core's own word for what it is; only meaningful while it is connected
  if (core !== null && typeof core.engine_kind === "string") kind = kindOfWord(core.engine_kind);

  return { connected, kind, field, families, conflict };
}

/** The worker process's own evidence (a pid, a torch build), when the gateway published no engine word. */
function inferWorkerField(health: Record<string, unknown>): string | null {
  if (typeof health.worker_pid === "number") return "worker_pid";
  if (typeof health.torch === "string" && health.torch.length > 0) return "torch";
  return null;
}

/**
 * What the gateway says is running. `health` is the parsed body of `GET /api/v1/system/health`; null or an
 * empty object means the gateway did not answer.
 */
export function resolveEngineKind(health: Record<string, unknown> | null | undefined): EngineResolution {
  if (!health) return { kind: "unknown", declared: false, field: null };
  const core = readCore(health);
  const declared = declaredKind(health);
  const facts: Pick<EngineResolution, "coreConnected" | "nativeFamilies" | "coreConflict"> = {
    ...(core.connected !== null ? { coreConnected: core.connected } : {}),
    ...(core.families !== null ? { nativeFamilies: core.families } : {}),
    ...(core.conflict ? { coreConflict: true } : {}),
  };

  // 1. the gateway's own word for a split run, or the core naming itself hybrid
  if (declared?.kind === "hybrid") {
    return { kind: "hybrid", declared: true, field: declared.field, ...facts };
  }
  if (core.connected === true && core.kind === "hybrid") {
    return { kind: "hybrid", declared: true, field: "native_core.engine_kind", ...facts };
  }

  // 2. a native core the gateway reports connected
  if (core.connected === true) {
    if (declared?.kind === "native") {
      return { kind: "native", declared: true, field: declared.field, ...facts };
    }
    // The gateway's default word (its name for a gateway with no core of its own), or nothing declared, with a
    // core beside it: the core is behind this gateway under the hybrid word. The connection is the decisive
    // fact, so it is the field the identity names.
    return {
      kind: "hybrid",
      declared: true,
      field: core.field ?? "native_core.connected",
      ...facts,
    };
  }

  // 3. a declared native engine the gateway also reports disconnected: the claim cannot stand
  if (declared?.kind === "native" && core.connected === false) {
    const inferred = inferWorkerField(health);
    return {
      kind: inferred !== null ? "python" : "unknown",
      declared: false,
      field: inferred ?? core.field ?? "native_core.connected",
      ...facts,
    };
  }

  // 4. a declared word, honoured as given
  if (declared !== null) {
    return { kind: declared.kind, declared: true, field: declared.field, ...facts };
  }

  // 5. the worker process's own fields (it reports a pid and a torch build; a native core reports neither): a
  //    gateway that got this far has no core connected, which is what `python` means here
  const inferred = inferWorkerField(health);
  if (inferred !== null) return { kind: "python", declared: false, field: inferred, ...facts };

  return { kind: "unknown", declared: false, field: null, ...facts };
}

const LABELS: Record<EngineKind, string> = {
  python: "No Core",
  native: "Native Core",
  hybrid: "Hybrid Core",
  unknown: "Engine Unknown",
};

const DECLARED_DETAIL: Record<EngineKind, string> = {
  python: "The gateway is up with no native core connected: no model can run until a core answers.",
  native: "The gateway reports the native zethus-core process.",
  hybrid: "The gateway reports a native core under the hybrid word (a historical label; every stage runs on the core).",
  unknown: "The gateway answered but named no engine.",
};

/** The pill's word for a resolution, plus the line that says where the word came from. */
export function engineIdentity(resolution: EngineResolution): EngineIdentity {
  const parts: string[] = [];
  if (resolution.declared) {
    parts.push(DECLARED_DETAIL[resolution.kind]);
    if (resolution.field !== null) parts.push(`Declared as \`${resolution.field}\`.`);
  } else if (resolution.field !== null) {
    parts.push(`Inferred from \`${resolution.field}\`: the gateway publishes no engine_kind yet.`);
  } else {
    parts.push("The gateway has not reported which engine is running.");
  }
  if (resolution.kind === "hybrid") {
    parts.push("Which engine runs a given job is the route manifest's decision; the shot's receipt says what it did.");
    // when the hybrid came from the declared word rather than from the connection, name the connection too
    if (
      resolution.coreConnected === true &&
      resolution.field !== null &&
      !resolution.field.startsWith("native_")
    ) {
      parts.push("A native core reports connected.");
    }
  }
  if (resolution.kind === "unknown" && resolution.coreConnected === false) {
    parts.push("It names a native engine but reports the core disconnected.");
  }
  if (resolution.coreConflict === true) {
    parts.push(
      "Its two connection fields disagree: `native_routes.core_connected` is the measured one and is followed here."
    );
  }
  if (typeof resolution.nativeFamilies === "number" && resolution.nativeFamilies > 0) {
    const n = resolution.nativeFamilies;
    parts.push(`${n} famil${n === 1 ? "y" : "ies"} qualified for the native core.`);
  }
  return { ...resolution, label: LABELS[resolution.kind], detail: parts.join(" ") };
}

/** The identity before the first health answer: no claim about the engine. */
export const UNKNOWN_ENGINE: EngineIdentity = engineIdentity({
  kind: "unknown",
  declared: false,
  field: null,
});
