/**
 * The precision badges of the inspector (BF16, FP8, INT8, NVFP4-HQ): which precisions the family of the picked
 * checkpoint ships in, which one is picked, and which checkpoint a badge switches to. Pure, so the rules can be
 * probed on their own (tools/ops/probe_shell.mjs).
 */
import { familyLabelOf, isCheckpoint, isRunnable, kindOfModel } from "@/store/useModelStore";
import type { ModelInfo } from "@/types/zethus";

/** The precisions the inspector names, in the order it shows them. */
export const PRECISIONS = ["BF16", "FP8", "INT8", "NVFP4-HQ"] as const;
export type Precision = (typeof PRECISIONS)[number];

/** The badge a catalogue `quant` value stands for, or null for a format the badges do not name (a GGUF Qx). */
export function precisionOf(quant: string | null | undefined): Precision | null {
  const q = (quant ?? "").trim().toLowerCase();
  if (q === "bf16") return "BF16";
  if (q.startsWith("fp8")) return "FP8";
  if (q.startsWith("int8")) return "INT8";
  if (q.startsWith("nvfp4")) return "NVFP4-HQ";
  return null;
}

/**
 * A colour per precision, so a badge can be sorted at a glance without reading it (Z-035). The text tone is for a
 * pill that already has a surface (the inspector's chips); the pill tone carries its own border and fill (the
 * model list's rows). BF16 is indigo rather than one of the telemetry hues so it cannot be mistaken for a
 * throughput reading, and because violet is already NVFP4-HQ's.
 */
export const PRECISION_TEXT_TONE: Record<Precision, string> = {
  BF16: "text-indigo-600 dark:text-indigo-300",
  FP8: "text-telemetry-amber",
  INT8: "text-telemetry-emerald",
  "NVFP4-HQ": "text-telemetry-violet",
};

export const PRECISION_PILL_TONE: Record<Precision, string> = {
  BF16: "border-indigo-400/40 bg-indigo-400/10 text-indigo-600 dark:text-indigo-300",
  FP8: "border-telemetry-amber/40 bg-telemetry-amber/10 text-telemetry-amber",
  INT8: "border-telemetry-emerald/40 bg-telemetry-emerald/10 text-telemetry-emerald",
  "NVFP4-HQ": "border-telemetry-violet/40 bg-telemetry-violet/10 text-telemetry-violet",
};

/**
 * `active`: the picked checkpoint is in this precision. `available`: another checkpoint of the same family and
 * kind is, and `model` is the one the badge switches to. `absent`: the family has none installed.
 */
export type PrecisionState = "active" | "available" | "absent";

export interface PrecisionBadge {
  precision: Precision;
  state: PrecisionState;
  /** The checkpoint this badge stands for (the picked one when active); null when absent. */
  model: ModelInfo | null;
}

export interface PrecisionBadges {
  badges: PrecisionBadge[];
  /** The picked checkpoint's own format when it is not one of the four (a GGUF Q6_K), else null. */
  other: string | null;
}

/** Badges for the picked checkpoint, from the catalogue's runnable checkpoints of the same family and kind. */
export function precisionBadges(models: readonly ModelInfo[], selected: ModelInfo | null): PrecisionBadges {
  const own = selected ? precisionOf(selected.quant) : null;
  const siblings = selected
    ? models.filter(
        (m) =>
          isCheckpoint(m) &&
          isRunnable(m) &&
          familyLabelOf(m) === familyLabelOf(selected) &&
          kindOfModel(m) === kindOfModel(selected)
      )
    : [];
  const badges = PRECISIONS.map((precision): PrecisionBadge => {
    if (selected && precision === own) return { precision, state: "active", model: selected };
    const model = siblings.find((m) => precisionOf(m.quant) === precision) ?? null;
    return { precision, state: model ? "available" : "absent", model };
  });
  return { badges, other: selected && own === null ? selected.quant : null };
}
