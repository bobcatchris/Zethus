// What the card has free, as the top bar says it (owner msg-61: "5070 Ti - 14.1 GB free", in place of the engine's name).
//
// The gateway reads the card with the same reading a job's start and a limits answer use (`card_memory`: nvidia-smi, or amdgpu's
// sysfs), and hands it over on the health read when the page asks for it (`GET /api/v1/system/health?card=1`). This module only turns
// that block into the words and the tone of the pill, so the arithmetic has no React in it and a probe can run it directly.
import type { EngineIdentity } from "@/lib/engineKind";
import type { HardwareInfo } from "@/lib/engineSettings";
import { cardShortName } from "@/lib/engineSettings";

/** The card at the minute the gateway read it, in MB. */
export interface CardLive {
  totalMb: number;
  usedMb: number;
  freeMb: number;
  /** What this engine's own core holds of `usedMb`: it gives it back to the next run. */
  engineMb: number;
  /** What everything else holds: the desktop, the browser, another program. */
  othersMb: number;
  /** What one run can have: the free memory, plus what the core already holds, less the headroom. */
  budgetMb: number;
  source: string;
}

function mb(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
}

/** The health's `card` block, or null when the gateway sent none (an older gateway, Windows, no tool, two cards of one name). */
export function parseCard(value: unknown): CardLive | null {
  if (!value || typeof value !== "object") return null;
  const raw = value as Record<string, unknown>;
  const total = mb(raw.total_mb);
  const free = mb(raw.free_mb);
  if (total === null || free === null || total <= 0) return null;
  const used = mb(raw.used_mb) ?? Math.max(0, total - free);
  const engine = mb(raw.engine_mb) ?? 0;
  const others = mb(raw.others_mb) ?? Math.max(0, used - engine);
  const budget = mb(raw.budget_mb) ?? free + engine;
  return {
    totalMb: total,
    usedMb: used,
    freeMb: free,
    engineMb: engine,
    othersMb: others,
    budgetMb: budget,
    source: typeof raw.source === "string" ? raw.source : "",
  };
}

/** "14.1": a figure in GB with one decimal. */
export function gb(megabytes: number): string {
  return (megabytes / 1024).toFixed(1);
}

/** "5070 Ti", "9070 XT": the card's name without the vendor, the family word or the series prefix - the top bar has room for the model only. */
export function topCardName(hardware: HardwareInfo | null): string {
  const device = (hardware?.device ?? "").trim();
  if (device === "") return "";
  return cardShortName(hardware).replace(/^(RTX|GTX|RX)\s+/i, "").trim();
}

/** A run can take less than this and the pill turns amber: not a fault, a warning that the next job may not fit. */
export const LOW_BUDGET_MB = 2048;

export type PillTone = "ok" | "low" | "unknown";

export interface PillView {
  label: string;
  title: string;
  tone: PillTone;
}

/**
 * What the pill says. The card's free memory when it is read ("5070 Ti - 14.1 GB free"); the card's name alone when it is not (a gateway
 * that predates the field, Windows, no tool); "Engine unknown" when nothing has answered. Amber only when something is wrong: a run could
 * take less than 2 GB. The engine's own name is no longer the label - it moved to the Model's tag and to the hover.
 */
export function pillView(engine: EngineIdentity, hardware: HardwareInfo | null, card: CardLive | null): PillView {
  const engineLine = `Engine: ${engine.label} - ${engine.detail}`;
  const name = topCardName(hardware);
  if (engine.kind === "unknown" && name === "") {
    return { label: "Engine unknown", title: engineLine, tone: "unknown" };
  }
  if (card === null) {
    return {
      label: name !== "" ? name : engine.label,
      title: [name !== "" ? `${cardShortName(hardware)}: free memory is not read on this machine` : "", engineLine]
        .filter((line) => line !== "")
        .join("\n"),
      tone: engine.kind === "unknown" ? "unknown" : "ok",
    };
  }
  const lines = [
    `${cardShortName(hardware)}: ${gb(card.freeMb)} GB free of ${gb(card.totalMb)} GB`,
    `This engine holds ${gb(card.engineMb)} GB; everything else (the desktop, other programs) holds ${gb(card.othersMb)} GB`,
    `A run can take up to ${gb(card.budgetMb)} GB`,
    engineLine,
  ];
  return {
    label: `${name !== "" ? name : cardShortName(hardware)} - ${gb(card.freeMb)} GB free`,
    title: lines.join("\n"),
    tone: card.budgetMb < LOW_BUDGET_MB ? "low" : "ok",
  };
}
