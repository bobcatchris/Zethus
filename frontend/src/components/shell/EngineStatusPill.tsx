// Which engine is running the models, as a pill in the top bar (Z-055, hybrid added by Z-119).
//
// The native backend plan replaces the Python inference worker with `zethus-core` one capability cell at a
// time, and while that migration is in flight two different processes can be behind the same gateway. The
// pill is the Studio's answer to "what am I actually talking to": `Native Core` when the gateway declares a
// native engine, `Hybrid Core` when a core reports connected alongside the Python worker (amber: both are
// there, the route manifest decides per job), `Python Worker` when it declares or demonstrably runs the Python
// worker, and a hollow `Engine Unknown` when the gateway said nothing at all. `lib/engineKind.ts` holds the
// rule and the exact field the native core has to publish; this file only draws it.
import { useEngineStore } from "@/store/useEngineStore";
import { cn } from "@/lib/utils";

const TONE: Record<string, { pill: string; dot: string }> = {
  python: {
    pill: "border-border bg-secondary/60 text-muted-foreground",
    dot: "bg-telemetry-emerald",
  },
  native: {
    pill: "border-telemetry-cyan/45 bg-telemetry-cyan/10 text-telemetry-cyan",
    dot: "bg-telemetry-cyan",
  },
  hybrid: {
    pill: "border-telemetry-amber/45 bg-telemetry-amber/10 text-telemetry-amber",
    dot: "bg-telemetry-amber",
  },
  unknown: {
    pill: "border-dashed border-border bg-transparent text-muted-foreground/70",
    dot: "bg-muted-foreground/40",
  },
};

export function EngineStatusPill({ className }: { className?: string }) {
  const engine = useEngineStore((s) => s.engine);
  const tone = TONE[engine.kind] ?? TONE.unknown;

  return (
    <span
      data-engine-pill
      data-kind={engine.kind}
      data-declared={engine.declared ? "true" : "false"}
      role="status"
      aria-label={`Engine: ${engine.label}`}
      title={`${engine.label} - ${engine.detail}`}
      className={cn(
        "flex h-6 shrink-0 items-center gap-1.5 rounded-full border px-2 font-mono text-[10px] font-semibold tracking-wider transition-colors",
        tone.pill,
        className
      )}
    >
      <span className={cn("size-1.5 shrink-0 rounded-full", tone.dot)} aria-hidden="true" />
      {/* a phone has no room for the word: the dot and the title carry it there */}
      <span className="max-[720px]:hidden">{engine.label}</span>
    </span>
  );
}

export default EngineStatusPill;
