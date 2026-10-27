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
