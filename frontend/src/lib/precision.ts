/**
 * The precision badges of the inspector (BF16, FP8, INT8, W4A8, NVFP4-HQ): which precisions the model line of the picked
 * checkpoint ships in, which one is picked, and which checkpoint a badge switches to. Pure, so the rules can be
 * probed on their own (tools/ops/probe_shell.mjs).
 *
 * A precision is how the checkpoint's WEIGHTS are stored, nothing else: it is not the attention cache and it is not the
 * sampler's maths. A smaller format leaves more of the card's memory for the clip itself (the working memory grows with the
 * clip's length and size), which is why the 4-bit checkpoints reach longer clips than the 8-bit ones on the same card.
 */
import { familyLabelOf, isCheckpoint, isRunnable, kindOfModel } from "@/store/useModelStore";
import type { ModelInfo } from "@/types/zethus";

/** The precisions the inspector names, in the order it shows them (largest weights first). */
export const PRECISIONS = ["BF16", "FP8", "INT8", "W4A8", "NVFP4-HQ"] as const;
export type Precision = (typeof PRECISIONS)[number];

/** The badge a catalogue `quant` value stands for, or null for a format the badges do not name (a GGUF Qx). */
export function precisionOf(quant: string | null | undefined): Precision | null {
  const q = (quant ?? "").trim().toLowerCase();
  if (q === "bf16") return "BF16";
  if (q.startsWith("fp8")) return "FP8";
  if (q.startsWith("int8")) return "INT8";
  if (q.startsWith("w4a8")) return "W4A8";
  if (q.startsWith("nvfp4")) return "NVFP4-HQ";
  return null;
}

/** What each badge says about the weights, in words: the tooltip of the chip and of the row. */
export const PRECISION_MEANING: Record<Precision, string> = {
  BF16: "16-bit weights: the largest format",
  FP8: "8-bit floating-point weights",
  INT8: "8-bit integer weights",
  W4A8: "4-bit weights with 8-bit maths: about a quarter of the 16-bit size",
  "NVFP4-HQ": "4-bit floating-point weights (NVFP4): about a quarter of the 16-bit size",
};

/** The line under the badges: what the row is for, and what it costs or saves in memory. */
export const PRECISION_NOTE =
  "Precision is how this model's weights are stored (it is not the attention cache). A smaller format leaves more of the card's memory for longer or larger clips.";

/**
 * A colour per precision, so a badge can be sorted at a glance without reading it (Z-035). The text tone is for a
 * pill that already has a surface (the inspector's chips); the pill tone carries its own border and fill (the
 * model list's rows). BF16 is indigo rather than one of the telemetry hues so it cannot be mistaken for a
 * throughput reading, and because violet is already NVFP4-HQ's; W4A8 is cyan, the one hue left that is not a warning.
 */
export const PRECISION_TEXT_TONE: Record<Precision, string> = {
  BF16: "text-indigo-600 dark:text-indigo-300",
  FP8: "text-telemetry-amber",
  INT8: "text-telemetry-emerald",
  W4A8: "text-telemetry-cyan",
  "NVFP4-HQ": "text-telemetry-violet",
};

export const PRECISION_PILL_TONE: Record<Precision, string> = {
  BF16: "border-indigo-400/40 bg-indigo-400/10 text-indigo-600 dark:text-indigo-300",
  FP8: "border-telemetry-amber/40 bg-telemetry-amber/10 text-telemetry-amber",
  INT8: "border-telemetry-emerald/40 bg-telemetry-emerald/10 text-telemetry-emerald",
  W4A8: "border-telemetry-cyan/40 bg-telemetry-cyan/10 text-telemetry-cyan",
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
  /** The picked checkpoint's own format when it is not one of the five (a GGUF Q6_K), else null. */
  other: string | null;
}

/**
 * Eros is FL2VA's architecture in its NVFP4-HQ checkpoint, so it sits on FL2VA's line: the badges of FL2VA's two other exports
 * (8-bit, W4A8) and Eros are one model in three formats.
 */
const LINE_ALIASES: Readonly<Record<string, string>> = { h3_eros: "h3_fl2va" };

/**
 * The line a checkpoint belongs to: the precisions of one line are the same model stored in different formats, and a badge only ever
 * switches inside it. The engine family names the line once its precision suffix is dropped ("h3_fl2va_w4a8" is FL2VA's 4-bit export,
 * "h3_fasth3_omni" is a different model from FL2VA although both are MiniMax H3). A checkpoint the engine has no family for falls back to
 * its display family, as before.
 */
export function precisionLineOf(model: ModelInfo): string {
  const engine = model.engine_family;
  if (typeof engine === "string" && engine.length > 0) {
    const line = engine.replace(/_w4a8$/, "");
    return `engine:${LINE_ALIASES[line] ?? line}`;
  }
  return `family:${familyLabelOf(model)}`;
}

/** Badges for the picked checkpoint, from the catalogue's runnable checkpoints of the same line and kind. */
export function precisionBadges(models: readonly ModelInfo[], selected: ModelInfo | null): PrecisionBadges {
  const own = selected ? precisionOf(selected.quant) : null;
  const line = selected ? precisionLineOf(selected) : null;
  const siblings = selected
    ? models.filter(
        (m) =>
          isCheckpoint(m) &&
          isRunnable(m) &&
          precisionLineOf(m) === line &&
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
