// Automatic Camera Point-of-View adaptation — pure logic module.
//
// When a control/reference image is loaded, the user picks a camera
// perspective that matches the image geometry. That selection is mirrored
// into the active prompt as a weighted descriptor token — e.g.
// `(low-angle shot, looking upward:1.2)` — so the diffusion model does not
// fight the control image framing. All functions are pure: the component
// owns when to call them, this module owns how the text is transformed.
import type { LucideIcon } from "lucide-react";
import {
  ArrowDownRight,
  ArrowUpRight,
  Eye,
  Maximize2,
  RotateCw,
  User,
  View,
  ZoomIn,
} from "lucide-react";
import { ASPECT_RATIOS } from "./PromptLab";

export type CameraPovId =
  | "eye-level"
  | "low-angle"
  | "high-angle"
  | "close-up"
  | "wide-establishing"
  | "dutch-angle"
  | "over-shoulder"
  | "first-person";

export interface CameraPovPreset {
  id: CameraPovId;
  label: string;
  icon: LucideIcon;
  /** Canonical prompt descriptor injected when this perspective is active. */
  descriptor: string;
}

export const CAMERA_POV_PRESETS: CameraPovPreset[] = [
  { id: "eye-level", label: "Eye Level", icon: Eye, descriptor: "(eye-level shot:1.2)" },
  { id: "low-angle", label: "Low Angle", icon: ArrowUpRight, descriptor: "(low-angle shot, looking upward:1.2)" },
  { id: "high-angle", label: "High Angle", icon: ArrowDownRight, descriptor: "(high-angle shot, looking downward:1.2)" },
  { id: "close-up", label: "Close-Up", icon: ZoomIn, descriptor: "(close-up shot, tight framing:1.2)" },
  { id: "wide-establishing", label: "Wide Establishing", icon: Maximize2, descriptor: "(wide establishing shot:1.2)" },
  { id: "dutch-angle", label: "Dutch Angle", icon: RotateCw, descriptor: "(dutch angle, tilted horizon:1.2)" },
  { id: "over-shoulder", label: "Over-the-Shoulder", icon: User, descriptor: "(over-the-shoulder shot:1.2)" },
  { id: "first-person", label: "First-Person POV", icon: View, descriptor: "(first-person pov shot:1.2)" },
];

export function getCameraPov(id: CameraPovId): CameraPovPreset {
  return CAMERA_POV_PRESETS.find((p) => p.id === id) ?? CAMERA_POV_PRESETS[0];
}

function escapeRegex(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * One regex per preset matching that preset's descriptor at ANY weight —
 * `(low-angle shot, looking upward:1.2)`, `:1`, `:0.9`, extra spaces — so a
 * re-selection replaces the previous camera token instead of stacking them.
 */
const CAMERA_TOKEN_RES: RegExp[] = CAMERA_POV_PRESETS.map((preset) => {
  const core = preset.descriptor.replace(/^\(|\)$/g, "").split(":")[0];
  return new RegExp(
    `\\(${escapeRegex(core)}(?:\\s*,[^():]*)?:\\s*\\d+(?:\\.\\d+)?\\)`,
    "g",
  );
});

function tidy(text: string): string {
  return text
    .replace(/\s+/g, " ")
    .replace(/\s+,/g, ",")
    .replace(/,(?:\s*,)+/g, ",")
    .replace(/^[,\s]+|[,\s]+$/g, "");
}

/** Remove every known camera descriptor token from the prompt. */
export function stripCameraTokens(prompt: string): string {
  let out = prompt;
  for (const re of CAMERA_TOKEN_RES) out = out.replace(re, "");
  return tidy(out);
}

/** Replace any existing camera descriptor with this preset's, appended last. */
export function applyCameraTokens(
  prompt: string,
  id: CameraPovId,
): string {
  const base = stripCameraTokens(prompt);
  const descriptor = getCameraPov(id).descriptor;
  return base ? `${base}, ${descriptor}` : descriptor;
}

/**
 * Map natural image dimensions onto the nearest PromptLab aspect option.
 * Compared in log space so portrait/landscape deviations are symmetric.
 */
export function detectAspectId(
  naturalWidth: number,
  naturalHeight: number,
): string {
  if (naturalWidth <= 0 || naturalHeight <= 0) return ASPECT_RATIOS[0].id;
  const logRatio = Math.log(naturalWidth / naturalHeight);
  let best = ASPECT_RATIOS[0];
  let bestDist = Infinity;
  for (const aspect of ASPECT_RATIOS) {
    const dist = Math.abs(Math.log(aspect.width / aspect.height) - logRatio);
    if (dist < bestDist) {
      bestDist = dist;
      best = aspect;
    }
  }
  return best.id;
}
