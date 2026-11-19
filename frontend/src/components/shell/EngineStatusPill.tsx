// The card's own state as a pill in the top bar: "5070 Ti - 14.1 GB free" (owner msg-61, in place of "Hybrid Core").
//
// The pill used to name the engine behind the gateway (Z-055, hybrid added by Z-119: `Native Core`, `Hybrid Core`, `Python Worker`).
// Both engines will be one native engine once every model is native (M1-057), and the Model block of the inspector carries the
// engine tag until then, so the top bar says the thing a person looks at it for: how much of the card is free right now. The
// number is the gateway's own reading of the card (`lib/cardFree.ts`, the same one a job's start uses). The engine's name and what
// it holds of the card are in the hover. Amber only when something is wrong: a run could take less than 2 GB, or nothing answered.
import { pillView } from "@/lib/cardFree";
import { useEngineStore } from "@/store/useEngineStore";
import { cn } from "@/lib/utils";

const TONE: Record<string, { pill: string; dot: string }> = {
  ok: {
    pill: "border-border bg-secondary/60 text-muted-foreground",
    dot: "bg-telemetry-emerald",
  },
  low: {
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
  const hardware = useEngineStore((s) => s.hardware);
  const card = useEngineStore((s) => s.card);
  const view = pillView(engine, hardware, card);
  const tone = TONE[view.tone] ?? TONE.unknown;

  return (
    <span
      data-engine-pill
      data-kind={engine.kind}
      data-declared={engine.declared ? "true" : "false"}
      data-card-free={card ? String(Math.round(card.freeMb)) : ""}
      role="status"
      aria-label={view.label}
      title={view.title}
      className={cn(
        "flex h-6 shrink-0 items-center gap-1.5 rounded-full border px-2 font-mono text-[10px] font-semibold tracking-wider transition-colors",
        tone.pill,
        className
      )}
    >
      <span className={cn("size-1.5 shrink-0 rounded-full", tone.dot)} aria-hidden="true" />
      {/* a phone has no room for the words: the dot and the title carry them there */}
      <span className="max-[720px]:hidden">{view.label}</span>
    </span>
  );
}

export default EngineStatusPill;
