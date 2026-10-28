// Which process is actually running the models behind the gateway (Z-055).
//
// `docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md` replaces the Python inference worker with a C++20 `zethus-core`
// process behind the same FastAPI gateway, one capability cell at a time, and every job receipt is supposed to
// name the execution mode. Nothing in that plan reaches the Studio yet: today `/api/v1/system/health` reports
// a Python worker and says nothing about which engine answered. So this module decides the pill's word in one
// place, from what the gateway actually publishes:
//
//   1. a declared engine, when the gateway names one - `engine_kind`, `execution_mode`, `engine` or `runtime`
//      (at the top level or under `worker`), holding "native" / "zethus-core" or "python" / "legacy" / "compat";
//   2. otherwise an inference from the Python worker's own fields (`worker_pid`, `torch`);
//   3. otherwise "unknown", which is what an unreachable or older gateway deserves rather than a guess.
//
// A native core that wants the pill to say "Native Core" has to publish `engine_kind: "native"` on
// `/api/v1/system/health`. Anything else is reported as inferred, and the tooltip says so.

export type EngineKind = "python" | "native" | "unknown";

export interface EngineResolution {
  kind: EngineKind;
  /** True when the gateway named the engine; false when the kind was inferred from other fields. */
  declared: boolean;
  /** The health field the answer came from ("engine_kind", "worker_pid", ...), for the tooltip. */
  field: string | null;
}

export interface EngineIdentity extends EngineResolution {
  /** What the pill reads. */
  label: string;
  /** One line of where that came from, for the title/aria. */
  detail: string;
}

/** Health keys a gateway may use to name its execution engine, most specific first. */
const DECLARED_KEYS = ["engine_kind", "execution_mode", "engine", "runtime"] as const;

const NATIVE_TOKENS = /native|zethus[\s_-]?core|c\+\+/i;
const PYTHON_TOKENS = /python|torch|legacy|compat/i;

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null;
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
      if (NATIVE_TOKENS.test(value)) return { kind: "native", field: `${prefix}${key}` };
      if (PYTHON_TOKENS.test(value)) return { kind: "python", field: `${prefix}${key}` };
    }
  }
  return null;
}

/**
 * What the gateway says is running. `health` is the parsed body of `GET /api/v1/system/health`; null or an
 * empty object means the gateway did not answer.
 */
export function resolveEngineKind(health: Record<string, unknown> | null | undefined): EngineResolution {
  if (!health) return { kind: "unknown", declared: false, field: null };
  const declared = declaredKind(health);
  if (declared !== null) return { kind: declared.kind, declared: true, field: declared.field };
  // The Python worker reports a pid, a torch build and a device name; a native core reports none of them.
  if (typeof health.worker_pid === "number") return { kind: "python", declared: false, field: "worker_pid" };
  if (typeof health.torch === "string" && health.torch.length > 0) {
    return { kind: "python", declared: false, field: "torch" };
  }
  return { kind: "unknown", declared: false, field: null };
}

const LABELS: Record<EngineKind, string> = {
  python: "Python Worker",
  native: "Native Core",
  unknown: "Engine Unknown",
};

const DECLARED_DETAIL: Record<EngineKind, string> = {
  python: "The gateway reports the Python inference worker.",
  native: "The gateway reports the native zethus-core process.",
  unknown: "The gateway answered but named no engine.",
};

/** The pill's word for a resolution, plus the line that says where the word came from. */
export function engineIdentity(resolution: EngineResolution): EngineIdentity {
  const detail = resolution.declared
    ? `${DECLARED_DETAIL[resolution.kind]} Declared as \`${resolution.field}\`.`
    : resolution.field !== null
      ? `Inferred from \`${resolution.field}\`: the gateway publishes no engine_kind yet.`
      : "The gateway has not reported which engine is running.";
  return { ...resolution, label: LABELS[resolution.kind], detail };
}

/** The identity before the first health answer: no claim about the engine. */
export const UNKNOWN_ENGINE: EngineIdentity = engineIdentity({
  kind: "unknown",
  declared: false,
  field: null,
});
